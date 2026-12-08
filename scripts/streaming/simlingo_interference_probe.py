"""Fixed-module interference diagnosis and exact LoRA epilogue fusion experiment.

Native references are collected by the fixed-module runner before patching.
Only this process is modified; checkpoints and upstream sources stay unchanged.
"""
import argparse
import ctypes
import functools
from pathlib import Path
import random
import sys
import types

import simlingo_fixed_modules as fixed
import torch
import triton
import triton.language as tl
from experiment_utils import compare, save, sha256


@triton.jit
def epilogue(BASE, DELTA, OUT, N: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = tl.load(BASE+i, i<N, other=0).to(tl.float32)
    delta = tl.load(DELTA+i, i<N, other=0)
    scaled = delta * SCALE
    value = base + scaled
    tl.store(OUT+i, value, i<N)


def fused_add(base, delta, scale):
    assert base.is_contiguous() and delta.is_contiguous() and base.shape == delta.shape
    assert base.dtype == torch.bfloat16 and delta.dtype == torch.float32
    out = torch.empty_like(base)
    epilogue[(triton.cdiv(base.numel(), 256),)](base, delta, out, base.numel(), scale, 256, enable_fp_fusion=False)
    return out


def check_epilogue(out):
    checks = []
    for n in (1, 257, 543*896):
        for scale in (0.5, 1., 2., 0.3):
            base = torch.randn(n, device='cuda', dtype=torch.bfloat16)
            delta = torch.randn(n, device='cuda', dtype=torch.float32)
            ref = (base + delta * scale).to(base.dtype)
            actual = fused_add(base, delta, scale)
            check = compare(ref, actual)
            assert check['exact'] and check['finite'], check
            checks.append(dict(n=n, scale=scale, check=check))
    save(out/'epilogue_checks.json', checks)


def install_lora(model):
    from peft.tuners.lora.layer import Linear
    inventory, originals = [], []
    for name, layer in model.language_model.named_modules():
        if not isinstance(layer, Linear):
            continue
        assert not layer.training and not layer.disable_adapters and not layer.merged
        assert len(layer.active_adapters) == 1
        adapter = layer.active_adapters[0]
        assert not layer.use_dora[adapter]
        assert layer.base_layer.weight.dtype == torch.bfloat16
        assert layer.lora_A[adapter].weight.dtype == torch.float32
        assert layer.lora_B[adapter].weight.dtype == torch.float32
        def forward(self, x, *args, _adapter=adapter, **kwargs):
            assert not args and not kwargs
            result = self.base_layer(x)
            lora_a = self.lora_A[_adapter]
            lora_b = self.lora_B[_adapter]
            x = self.lora_dropout[_adapter](x.to(lora_a.weight.dtype))
            delta = lora_b(lora_a(x))
            return fused_add(result, delta, self.scaling[_adapter])
        originals.append((layer, layer.forward))
        layer.forward = types.MethodType(forward, layer)
        inventory.append(dict(name=name, rank=layer.r[adapter], scale=layer.scaling[adapter],
                              base_shape=list(layer.base_layer.weight.shape)))
    assert inventory
    return inventory, originals


def install_position(model):
    emb = model.vision_model.image_encoder.model.vision_model.embeddings
    original = emb._get_pos_embed
    cache = {}
    def cached(self, pos_embed, h, w):
        key = (h, w, pos_embed.dtype, pos_embed.device)
        if key not in cache:
            cache[key] = original(pos_embed, h, w)
        return cache[key]
    emb._get_pos_embed = types.MethodType(cached, emb)
    return cache


def stage_probe(bank, vision, encoder, out, repeats):
    sa, sb = bank.stream, vision.stream
    a = sorted(bank.packs.values(), key=lambda p: p['x'].shape[1])[0]
    stages = [(p['name'], p) for p in vision.parts if p['name'] in
              ('embedding', 'block0.attention', 'block0.mlp', 'block12.attention', 'block12.mlp', 'projection')]
    stages.append(('full_vision', vision.full))
    for index in (0, 12):
        layer = encoder.vision_model.encoder.layers[index]
        part = next(p for p in vision.parts if p['name'] == 'block%d.mlp' % index)
        inputs = {}
        hooks = [getattr(layer.mlp, name).register_forward_pre_hook(
            lambda module, args, name=name: inputs.update({name: args[0].clone()})) for name in ('fc1', 'fc2')]
        layer.mlp(layer.norm2(part['inp']).to(part['inp'].dtype))
        torch.cuda.synchronize()
        for h in hooks:
            h.remove()
        for name in ('fc1', 'fc2'):
            fn = functools.partial(getattr(layer.mlp, name), inputs[name])
            reference = fn().clone()
            torch.cuda.synchronize()
            pack = fixed.capture(fn, sb)
            pack['input_owner'] = inputs[name]
            with torch.cuda.stream(sb):
                pack['graph'].replay()
            sb.synchronize()
            assert compare(reference, pack['output'])['exact']
            stages.append(('block%d.%s' % (index, name), pack))
    # Language graphs share an allocation pool. Materialize this graph before
    # copying its reference; the last warmed shape may have reused its storage.
    with torch.cuda.stream(sa):
        assert a['x'].shape == bank.probe_first_input.shape
        a['x'].copy_(bank.probe_first_input)
        a['graph'].replay()
    sa.synchronize()
    reference_a = fixed.clone(a['output'])
    references_b = {name: fixed.clone(pack['output']) for name, pack in stages}
    torch.cuda.synchronize()
    def run(name, b, mode):
        start, ae, bs, be, end = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        torch.cuda.synchronize()
        with torch.cuda.stream(sa):
            start.record()
            a['graph'].replay()
            ae.record()
        with torch.cuda.stream(sb):
            sb.wait_event(ae if mode == 'serial' else start)
            bs.record()
            b['graph'].replay()
            be.record()
        with torch.cuda.stream(sa):
            sa.wait_event(be)
            end.record()
        end.synchronize()
        return dict(stage=name, mode=mode, a_ms=start.elapsed_time(ae), b_ms=bs.elapsed_time(be),
                    b_start_ms=start.elapsed_time(bs), total_ms=start.elapsed_time(end))
    rows = []
    for repeat in range(-3, repeats):
        order = list(stages)
        random.shuffle(order)
        for name, pack in order:
            triple = {key: run(name, pack, mode) for key, mode in
                      [('before', 'serial'), ('candidate', 'concurrent'), ('after', 'serial')]}
            if repeat >= 0:
                rows.append(dict(repeat=repeat, stage=name, **triple))
        if repeat % 10 == 0:
            print('STAGE ROUND', repeat, flush=True)
    checks = {'a': compare(reference_a, a['output']),
              'b': {name: compare(references_b[name], p['output']) for name, p in stages}}
    save(out/'stage_probe.json', dict(rows=rows, checks=checks, a_shape=list(a['x'].shape),
         a_input='First native input first language forward; B is the second native input vision.',
         scope='One ready B graph and one real full-prefix A forward; excludes B predecessors. Event costs shared by serial/concurrent.'))
    assert checks['a']['exact'] and all(c['exact'] for c in checks['b'].values()), checks


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--variant', choices=['native', 'fused_lora', 'cached_position', 'both'], default='native')
    parser.add_argument('--probe-stages', action='store_true')
    parser.add_argument('--probe-only', action='store_true')
    parser.add_argument('--probe-repeats', type=int, default=41)
    parser.add_argument('--cross-variants', action='store_true')
    parser.add_argument('--end-gate', action='store_true')
    opts, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    out = Path(rest[rest.index('--out')+1])
    original_bank, original_vision = fixed.LanguageGraphs, fixed.VisionGraphs
    holder = {}
    class Bank(original_bank):
        def __init__(self, model, stream):
            inventory = []
            if opts.variant in ('fused_lora', 'both'):
                check_epilogue(out)
                inventory, holder['originals'] = install_lora(model)
            if opts.variant in ('cached_position', 'both'):
                holder['position_cache'] = install_position(model)
            save(out/'intervention.json', dict(options=vars(opts), lora=inventory,
                 source_sha=sha256(Path(__file__)), source=str(Path(__file__).resolve()),
                 reference='Original frozen native model evaluated before interventions.'))
            (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
            super().__init__(model, stream)
            self.boundary = torch.cuda.Event() if opts.end_gate else None
            self.probe_first_input = None
            holder['bank'] = self
        def __call__(self, *args, **kwargs):
            if opts.probe_stages and self.probe_first_input is None:
                embeddings = args[0] if args else kwargs['embeddings']
                self.probe_first_input = embeddings.clone()
            if self.boundary is None:
                return super().__call__(*args, **kwargs)
            callback = self.callback
            def at_end(marks):
                self.boundary.record(self.stream)
                marks = dict(marks)
                marks[24] = types.SimpleNamespace(event=ctypes.c_void_p(self.boundary.cuda_event))
                if callback is not None:
                    callback(marks)
            self.callback = at_end
            try:
                return super().__call__(*args, **kwargs)
            finally:
                self.callback = callback
    class Vision(original_vision):
        def __init__(self, encoder, pixels, stream):
            super().__init__(encoder, pixels, stream)
            if opts.probe_stages:
                stage_probe(holder['bank'], self, encoder, out, opts.probe_repeats)
            if opts.probe_only:
                print('PROBE COMPLETE', flush=True)
                raise SystemExit(0)
    fixed.LanguageGraphs, fixed.VisionGraphs = Bank, Vision
    if opts.cross_variants:
        assert opts.variant == 'fused_lora' and not opts.probe_only and not opts.end_gate
        original_trial = fixed.stream_trial
        cross_rows = []
        def cross_trial(model, examples, records, encoder, extract, bank, vision,
                        a_pixels, a_vision, policy, gate, period_ms, repeat):
            if 'native_bank' not in holder:
                for layer, original in holder['originals']:
                    layer.forward = original
                model.language_model.forward = bank.native
                native_bank = original_bank(model, bank.stream)
                with torch.cuda.stream(bank.stream):
                    for key, pack in bank.packs.items():
                        native_bank(pack['x'].clone(), None, key[3], None)
                bank.stream.synchronize()
                native_bank.allow_build = False
                holder['native_bank'] = native_bank
                save(out/'native_bank_checks.json', native_bank.checks)
            order = ['native', 'fused']
            random.shuffle(order)
            pair = dict(order=order, policy=policy, period_ms=period_ms, repeat=repeat)
            for variant in order:
                current_bank = bank if variant == 'fused' else holder['native_bank']
                model.language_model.forward = current_bank
                pair[variant] = original_trial(model, examples, records, encoder, extract,
                    current_bank, vision, a_pixels, a_vision, policy, gate, period_ms, repeat)
            model.language_model.forward = bank
            if repeat >= 0:
                cross_rows.append(pair)
                save(out/'cross_variant.json', cross_rows)
            return pair['fused']
        fixed.stream_trial = cross_trial
    fixed.main()


if __name__ == '__main__':
    main()
