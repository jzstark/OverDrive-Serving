"""Fixed real SimLingo stages: same-frame branches and exclusive-SM diagnosis."""
import argparse
import ctypes
import gc
import inspect
import json
from pathlib import Path
import random
import statistics
import textwrap
import types

import simlingo_fixed_modules as fixed
from simlingo_interference_probe import install_lora, install_position, fused_add
from experiment_utils import clone, compare, save, sha256
from protection_probe import NativeChild, Marker
import torch
import triton
import triton.language as tl


@triton.jit
def sm_ids(Y):
    sm = tl.inline_asm_elementwise('mov.u32 $0, %smid;', constraints='=r', args=[], dtype=tl.int32, is_pure=False, pack=1)
    tl.store(Y + tl.program_id(0), sm)


@triton.jit
def traffic(X, Y, N: tl.constexpr, R: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    for r in range(R):
        for offset in range(p * BLOCK, N, W * BLOCK):
            i = offset + tl.arange(0, BLOCK)
            v = tl.load(X + i, i < N, other=0, volatile=True)
            tl.store(Y + i, v + 1., i < N)


@triton.jit
def resident(Y, CYCLES: tl.constexpr):
    start = tl.inline_asm_elementwise('mov.u64 $0, %clock64;', constraints='=l', args=[], dtype=tl.int64, is_pure=False, pack=1)
    now = start
    while now - start < CYCLES:
        tl.inline_asm_elementwise('nanosleep.u32 1000; mov.u32 $0, 0;', constraints='=r', args=[], dtype=tl.int32, is_pure=False, pack=1)
        now = tl.inline_asm_elementwise('mov.u64 $0, %clock64;', constraints='=l', args=[], dtype=tl.int64, is_pure=False, pack=1)
    tl.store(Y + tl.program_id(0), now - start)


def parent(a, b, sa, sb, mode):
    marks = {k: Marker() for k in ('as', 'ae', 'bs', 'be')}
    ev = [torch.cuda.Event() for _ in range(3)]
    def fn():
        values = {}
        ev[0].record(sa)
        sb.wait_event(ev[0])
        if mode != 'b_only':
            marks['as'].record(sa)
            values['a'] = a()
            marks['ae'].record(sa)
        if mode == 'serial':
            ev[1].record(sa)
            sb.wait_event(ev[1])
        with torch.cuda.stream(sb):
            if mode != 'a_only':
                marks['bs'].record(sb)
                values['b'] = b()
                marks['be'].record(sb)
            ev[2].record(sb)
        sa.wait_event(ev[2])
        return values
    # Marker insertion requires capture; children have already been warmed.
    owner = torch.cuda.CUDAGraph()
    owner.enable_debug_mode()
    with torch.cuda.graph(owner, stream=sa):
        values = fn()
        raw = fixed.capture_handle()
    return dict(graph=fixed.DeterministicGraph(owner, raw), output=values,
                marks=marks, events=ev, children=(a, b), mode=mode)


def measure(pack, stream):
    s, e = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    with torch.cuda.stream(stream):
        s.record()
        pack['graph'].replay()
        e.record()
    e.synchronize()
    row = dict(total_ms=s.elapsed_time(e))
    for k, m in pack.get('marks', {}).items():
        if k[0] in pack['output']:
            row[k + '_ms'] = m.elapsed_from(s)
    return row


def branch_patch(model, variant, side):
    originals = []
    if variant == 'lora':
        from peft.tuners.lora.layer import Linear
        for layer in model.language_model.modules():
            if not isinstance(layer, Linear):
                continue
            adapter = layer.active_adapters[0]
            def forward(self, x, _adapter=adapter):
                main = torch.cuda.current_stream()
                side.wait_stream(main)
                result = self.base_layer(x)
                with torch.cuda.stream(side):
                    z = self.lora_dropout[_adapter](x.to(self.lora_A[_adapter].weight.dtype))
                    delta = self.lora_B[_adapter](self.lora_A[_adapter](z))
                main.wait_stream(side)
                return fused_add(result, delta, self.scaling[_adapter])
            originals.append((layer, layer.forward))
            layer.forward = types.MethodType(forward, layer)
    elif variant == 'mlp':
        for layer in model.language_model.model.base_model.model.model.layers:
            mlp = layer.mlp
            def forward(self, x):
                main = torch.cuda.current_stream()
                side.wait_stream(main)
                gate = self.act_fn(self.gate_proj(x))
                with torch.cuda.stream(side):
                    up = self.up_proj(x)
                main.wait_stream(side)
                return self.down_proj(gate * up)
            originals.append((mlp, mlp.forward))
            mlp.forward = types.MethodType(forward, mlp)
    return originals


def load(args):
    import extract_features as native
    import transformers.dynamic_module_utils as dynamic
    native.ROOT = args.out
    dynamic.HF_MODULES_CACHE = str(args.out / 'hf_modules')
    model, proc = native.load_model()
    tokenizer = proc.tokenizer if hasattr(proc, 'tokenizer') else proc
    path = fixed.ROOT / 'research/feature_urgency/artifacts/pilot/town01_route_00_avoid/frames.json'
    rows = json.loads(path.read_text())[:args.frames]
    src = textwrap.dedent(inspect.getsource(native.driving_input))
    ns = dict(native.driving_input.__globals__)
    exec(compile(src.replace('What should the ego do next?', 'Predict the waypoints.'), '<direct>', 'exec'), ns)
    examples = [ns['driving_input'](r, path.parent, tokenizer) for r in rows]
    refs = [clone(model(x)) for x in examples]
    inventory, _ = install_lora(model)
    position_owner = install_position(model)
    head = model.language_model.model.base_model.model.lm_head
    head.forward = types.MethodType(lambda self, x: x.new_empty((*x.shape[:-1], 0)), head)
    # Collect all actual forward inputs, before specialization or graph capture.
    forward = model.language_model.forward
    inputs = []
    def collect(embeddings, attention_mask=None, return_dict=True, position_ids=None):
        assert position_ids is None and (attention_mask is None or bool(torch.all(attention_mask == 1)))
        inputs.append(embeddings.clone())
        return forward(embeddings, attention_mask, return_dict, position_ids)
    model.language_model.forward = collect
    checks, lengths = [], []
    for x, ref in zip(examples, refs):
        n = len(inputs)
        check = compare(ref, model(x))
        assert check['exact'] and check['finite'], check
        checks.append(check)
        lengths.append([v.shape[1] for v in inputs[n:]])
    model.language_model.forward = forward
    from transformers.models.qwen2 import modeling_qwen2 as qwen
    original_flash = qwen._flash_attention_forward
    def flash(*a, **kw):
        kw['position_ids'] = None
        return original_flash(*a, **kw)
    qwen._flash_attention_forward = flash
    encoder = model.vision_model.image_encoder.model
    pixels = examples[1].camera_images.reshape(-1, 3, 448, 448)
    # Capture inputs of representative small operations from the first real forward.
    layer = model.language_model.model.base_model.model.model.layers[0]
    taps = {}
    handles = []
    for name, module in [('norm', layer.input_layernorm), ('up', layer.mlp.up_proj),
                         ('delta', layer.mlp.up_proj.lora_A['default'])]:
        handles.append(module.register_forward_pre_hook(lambda m, a, name=name: taps.update({name: a[0].clone()})))
    forward(inputs[0], None)
    for h in handles:
        h.remove()
    torch.cuda.synchronize()
    save(args.out / 'inputs.json', dict(rows=rows, hashes=[sha256(path.parent/r['image']) for r in rows],
         checkpoint=sha256(native.CHECKPOINT), checks=checks, lengths=lengths, lora=inventory,
         references=[r[2] for r in refs]))
    cases = {
        'language': lambda: forward(inputs[0], None)[0],
        'vision': lambda: encoder.extract_feature(pixels),
        'norm': lambda: layer.input_layernorm(taps['norm']),
        'base': lambda: layer.mlp.up_proj.base_layer(taps['up']),
        'delta': lambda: layer.mlp.up_proj.lora_B['default'](layer.mlp.up_proj.lora_A['default'](taps['delta'])),
    }
    return model, examples, refs, inputs, cases, position_owner


def partition(args, cases):
    lib = ctypes.CDLL(str(fixed.LEGACY / 'artifacts/green_context_bridge.so'))
    lib.overlap_create.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64)]
    pairs = [('language', 'vision')]
    owners = []
    if args.mode == 'stress':
        pairs = []
        for workers in (32, 128, 2048):
            y = torch.zeros(workers, device='cuda', dtype=torch.int64)
            fn = lambda y=y, w=workers: resident[(w,)](y, 240000, num_warps=4)
            fn(); torch.cuda.synchronize()
            assert bool((y >= 240000).all())
            name = 'resident%d' % workers
            cases[name] = lambda fn=fn, y=y: (fn(), y)[1]
            owners.append(y)
            pairs.extend((a, name) for a in ('norm', 'base', 'delta', 'language'))
        for mb in (4, 128):
            n = mb * 1024 * 1024 // 4
            x = torch.full((n,), .25, device='cuda'); y = torch.empty_like(x)
            fn = lambda x=x, y=y, n=n: traffic[(128,)](x, y, n, 4, 128, 1024)
            fn(); torch.cuda.synchronize()
            assert torch.equal(y, x + 1)
            name = 'traffic%dMB' % mb
            cases[name] = lambda fn=fn, y=y: (fn(), y)[1]
            owners.extend([x, y])
            pairs.extend((a, name) for a in ('norm', 'base', 'delta', 'language'))
    rows, checks, partitions = [], [], []
    defaults = (torch.cuda.Stream(), torch.cuda.Stream())
    for an, bn in pairs:
        if args.only and [an, bn] != args.only:
            continue
        ref = dict(a=clone(cases[an]()), b=clone(cases[bn]()))
        # Resident clock output is intentionally variable; finite/min-duration check instead.
        for split in args.splits:
            torch.cuda.synchronize()
            handles = (ctypes.c_uint64 * 4)()
            if split:
                status = lib.overlap_create(split, handles)
                assert status == 0, (split, status)
                sa, sb = [torch.cuda.ExternalStream(handles[i]) for i in (0, 1)]
            else:
                sa, sb = defaults
            observed = []
            for stream in (sa, sb):
                ids = torch.empty(4096, device='cuda', dtype=torch.int32)
                probe = NativeChild(lambda ids=ids: (sm_ids[(4096,)](ids), ids)[1], stream)
                with torch.cuda.stream(stream):
                    probe()
                stream.synchronize()
                observed.append(sorted(set(ids.tolist())))
                owners.append((ids, probe))
            if split:
                assert not set(observed[0]).intersection(observed[1]), observed
                assert all(len(observed[i]) <= handles[i+2] for i in (0, 1))
            partitions.append(dict(pair=[an, bn], split=split, sm=list(handles)[2:] if split else [128, 128], observed=observed))
            save(args.out / 'partitions.json', partitions)
            a, b = NativeChild(cases[an], sa), NativeChild(cases[bn], sb)
            packs = {mode: parent(a, b, sa, sb, mode) for mode in ('a_only', 'b_only', 'serial', 'parallel')}
            for mode, pack in packs.items():
                for _ in range(3):
                    measure(pack, sa)
                ck = {k: compare(ref[k], v) for k, v in pack['output'].items() if not (k == 'b' and bn.startswith('resident'))}
                assert all(c['exact'] and c['finite'] for c in ck.values()), ck
                checks.append(dict(pair=[an, bn], split=split, mode=mode, checks=ck))
            if args.trace:
                torch.cuda.cudart().cudaProfilerStart()
            for repeat in range(args.repeats):
                modes = list(packs)
                random.shuffle(modes)
                for mode in modes:
                    with torch.cuda.nvtx.range('%s|%s|%d|%s|%d' % (an, bn, split, mode, repeat)):
                        sample = measure(packs[mode], sa)
                    rows.append(dict(a=an, b=bn, split=split, sm=list(handles)[2:] if split else [128, 128],
                                     mode=mode, repeat=repeat, **sample))
            if args.trace:
                torch.cuda.cudart().cudaProfilerStop()
            save(args.out / 'timing.json', rows)
            save(args.out / 'checks.json', checks)
            print('PAIR', an, bn, split, 'samples', len(rows), flush=True)
            # Retain contexts until process exit: graphs and CUDA allocator pools can retain stream references.
            owners.append((packs, a, b, sa, sb))
    save(args.out / 'scope.json', dict(scope='Ready modules; no complete-frame claim; parent graph includes all dependencies and tails.',
         traffic='FP32 read input/write input+1, four passes; 4 or 128 MiB per array, 128 workers.',
         resident='128 threads/block, nanosleep loop for >=240000 clock cycles; not a zero-resource or exact-duration kernel.'))


def branches(args, model, examples, refs, inputs, cases):
    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    original_forward = model.language_model.forward
    rows, checks, packs, owners, memory = [], [], {}, [], []
    unique = {}
    for x in inputs:
        unique.setdefault(x.shape[1], x)
    if args.patterns:
        from branch_patterns import inventory, patch
        save(args.out / 'patterns.json', inventory(model))
    else:
        patch = branch_patch
    for variant in args.variants:
        originals = (patch(model, variant, side, retain_buffers=args.retain_buffers)
                     if args.patterns else patch(model, variant, side))
        with torch.cuda.stream(main):
            for ex, ref in zip(examples, refs):
                actual = model(ex)
                main.synchronize()
                ck = compare(ref, actual)
                assert ck['exact'] and ck['finite'], (variant, ck)
                checks.append(dict(variant=variant, check=ck))
        for length, x in unique.items():
            pack = fixed.capture(lambda x=x: original_forward(x, None)[0], main)
            if args.native_replay:
                pack['graph'] = pack['graph'].owner
            measure(pack, main)
            if variant == 'serial':
                pack['reference'] = clone(pack['output'])
            else:
                ck = compare(packs[('serial', length)]['reference'], pack['output'])
                assert ck['exact'] and ck['finite'], (variant, length, ck)
                checks.append(dict(variant=variant, length=length, check=ck))
            packs[(variant, length)] = pack
        for layer, fn in originals:
            layer.forward = fn
        owners.append(originals)
        memory.append(dict(variant=variant,allocated_bytes=torch.cuda.memory_allocated(),
             reserved_bytes=torch.cuda.memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             scope='Cumulative search-process graph/input/model residency, not a deployed single-plan peak.'))
        save(args.out / 'memory.json', memory)
        print('BRANCH CAPTURE', variant, list(unique), flush=True)
    if args.trace:
        torch.cuda.cudart().cudaProfilerStart()
    save(args.out / 'checks.json', checks)
    for repeat in range(args.repeats):
        order = [key for key in packs if not args.trace or key[1] == min(unique)]
        random.shuffle(order)
        for variant, length in order:
            if repeat == 0:
                print('FIRST REPLAY', variant, length, flush=True)
            with torch.cuda.nvtx.range('branch|%s|%d|%d' % (variant, length, repeat)):
                sample = measure(packs[(variant, length)], main)
            rows.append(dict(variant=variant, length=length, repeat=repeat, **sample))
        if repeat % 10 == 0:
            print('BRANCH ROUND', repeat, flush=True)
    if args.trace:
        torch.cuda.cudart().cudaProfilerStop()
    replay_checks=[]
    for (variant,length),pack in packs.items():
        measure(pack,main)
        ck=compare(packs[('serial',length)]['reference'],pack['output'])
        assert ck['exact'] and ck['finite'],(variant,length,ck)
        replay_checks.append(dict(variant=variant,length=length,check=ck))
    save(args.out / 'replay_checks.json', replay_checks)
    save(args.out / 'timing.json', rows)
    save(args.out / 'checks.json', checks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=['branches', 'partition', 'stress'], required=True)
    p.add_argument('--frames', type=int, default=2)
    p.add_argument('--repeats', type=int, default=31)
    p.add_argument('--splits', type=int, nargs='+', default=[0, 112, 96, 80, 64])
    p.add_argument('--trace', action='store_true')
    p.add_argument('--only', nargs=2)
    p.add_argument('--patterns', action='store_true')
    p.add_argument('--native-replay', action='store_true')
    p.add_argument('--retain-buffers', action='store_true')
    p.add_argument('--variants', nargs='+', default=['serial', 'mlp', 'lora'])
    args = p.parse_args()
    assert args.variants[0] == 'serial' and len(set(args.variants)) == len(args.variants)
    if args.patterns:
        from branch_patterns import VARIANTS
        assert set(args.variants) <= set(VARIANTS)
    else:
        assert set(args.variants) <= {'serial', 'mlp', 'lora'}
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(17)
    random.seed(17)
    paths = [Path(__file__), Path(fixed.__file__), Path(__file__).with_name('simlingo_interference_probe.py'),
             Path(__file__).with_name('graph_signal.py'), fixed.LEGACY/'protection_probe.py',
             fixed.LEGACY/'green_context_bridge.cpp', fixed.LEGACY/'artifacts/green_context_bridge.so',
             fixed.LEGACY/'experiment_utils.py', fixed.ROOT/'research/feature_urgency/extract_features.py']
    if args.patterns:
        paths.append(Path(__file__).with_name('branch_patterns.py'))
        from transformers.models.qwen2.modeling_qwen2 import Qwen2FlashAttention2
        from peft.tuners.lora.layer import Linear
        paths.extend([Path(inspect.getfile(Qwen2FlashAttention2)),Path(inspect.getfile(Linear))])
    for path in paths:
        (args.out / path.name).write_bytes(path.read_bytes())
    save(args.out / 'environment.json', dict(args={**vars(args), 'out': str(args.out)},
         sources={str(p): sha256(p) for p in paths}, torch=torch.__version__, cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(), sms=torch.cuda.get_device_properties(0).multi_processor_count))
    with torch.inference_mode():
        model, examples, refs, inputs, cases, position = load(args)
        if args.mode == 'branches':
            branches(args, model, examples, refs, inputs, cases)
        else:
            partition(args, cases)
    print('COMPLETE', args.mode, flush=True)


if __name__ == '__main__':
    main()
