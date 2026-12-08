"""Native SimLingo generation with next-frame vision, fixed dependency chains."""
import argparse
import inspect
import json
import os
from pathlib import Path
import random
import statistics
import sys
import textwrap
import time

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / 'research/feature_urgency/inference_overlap'
sys.path.insert(0, str(LEGACY))
sys.path.insert(0, str(ROOT / 'research/feature_urgency'))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import torch
from experiment_utils import clone, compare, save, sha256
from graph_signal import DeterministicGraph, capture_handle
from protection_probe import Marker
from progress_chain import wait


def capture(fn, stream, pool=None, markers=None, layers=None):
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    stream.synchronize()
    hooks = []
    if markers is not None:
        for index in (0, 12, 23):
            def hook(module, args, index=index):
                markers[index].record(stream)
            hooks.append(layers[index].register_forward_pre_hook(hook))
    owner = torch.cuda.CUDAGraph()
    owner.enable_debug_mode()
    try:
        with torch.cuda.graph(owner, stream=stream, pool=pool):
            output = fn()
            raw = capture_handle()
    finally:
        for hook in hooks:
            hook.remove()
    graph = DeterministicGraph(owner, raw)
    return dict(graph=graph, output=output)


class LanguageGraphs:
    def __init__(self, model, stream):
        self.native = model.language_model.forward
        self.layers = model.language_model.model.base_model.model.model.layers
        self.stream = stream
        self.pool = torch.cuda.graph_pool_handle()
        self.packs = {}
        self.callback = None
        self.allow_build = True
        self.calls = []
        self.checks = {}
        self.measure_steps = False
        self.step_events = []

    def __call__(self, embeddings, attention_mask=None, return_dict=True, position_ids=None):
        key = (tuple(embeddings.shape), str(embeddings.dtype),
               None if position_ids is None else tuple(position_ids.shape), return_dict)
        if self.allow_build:
            assert attention_mask is None or bool(torch.all(attention_mask == 1))
        if key not in self.packs:
            assert self.allow_build, ('unwarmed forward shape', key)
            # Native batch=1 inputs have no padding. Native FlashAttention also
            # drops this all-one mask; do the value check outside graph capture.
            assert attention_mask is None or bool(torch.all(attention_mask == 1))
            x = embeddings.clone()
            pos = clone(position_ids)
            reference = self.native(embeddings, attention_mask, return_dict, position_ids)
            marks = {i: Marker() for i in (0, 12, 23)}
            # Fixed batch=1, un-packed input: positions are the native arange.
            # The installed HF helper otherwise performs a CPU boolean check
            # on GPU position_ids on every layer, which cannot be captured.
            # RoPE still receives the original positions; only the helper's
            # packed-sequence branch detection is specialized away.
            assert position_ids is None
            from transformers.models.qwen2 import modeling_qwen2 as qwen
            original_flash = qwen._flash_attention_forward
            def fixed_flash(*args, **kwargs):
                kwargs['position_ids'] = None
                return original_flash(*args, **kwargs)
            qwen._flash_attention_forward = fixed_flash
            try:
                pack = capture(lambda: self.native(x, None, return_dict, pos), self.stream,
                               self.pool, marks, self.layers)
            finally:
                qwen._flash_attention_forward = original_flash
            pack.update(x=x, pos=pos, marks=marks)
            with torch.cuda.stream(self.stream):
                pack['graph'].replay()
            self.stream.synchronize()
            check = compare(reference, pack['output'])
            assert check['exact'] and check['finite'], check
            self.checks[str(key)] = check
            self.packs[key] = pack
            print('GRAPH', embeddings.shape[1], 'allocated_MB', round(torch.cuda.memory_allocated()/1e6), flush=True)
        pack = self.packs[key]
        if self.measure_steps:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
        pack['x'].copy_(embeddings)
        if pack['pos'] is not None:
            pack['pos'].copy_(position_ids)
        with torch.cuda.nvtx.range('LLM_forward|' + str(embeddings.shape[1])):
            pack['graph'].replay()
        if self.measure_steps:
            end.record()
            self.step_events.append((start, end))
        self.calls.append(embeddings.shape[1])
        if self.callback is not None:
            self.callback(pack['marks'])
        return pack['output']


class VisionGraphs:
    """50 sequential chunks: embedding, 24 attention/MLP halves, projection."""
    def __init__(self, encoder, pixels, stream):
        self.stream = stream
        self.input = pixels.clone()
        self.full = capture(lambda: encoder.extract_feature(self.input), stream)
        vision = encoder.vision_model
        assert encoder.select_layer == -1
        self.parts = []
        h = self.input
        functions = [('embedding', vision.embeddings)]
        for i, layer in enumerate(vision.encoder.layers):
            def attn(x, layer=layer):
                n = layer.norm1(x).to(x.dtype)
                return x + layer.drop_path1(layer.attn(n) * layer.ls1)
            def mlp(x, layer=layer):
                n = layer.norm2(x).to(x.dtype)
                return x + layer.drop_path2(layer.mlp(n) * layer.ls2)
            functions.extend([(f'block{i}.attention', attn), (f'block{i}.mlp', mlp)])
        def projection(x):
            x = x[:, 1:]
            size = int(x.shape[1] ** .5)
            x = x.reshape(x.shape[0], size, size, -1)
            x = encoder.pixel_shuffle(x, scale_factor=encoder.downsample_ratio)
            return encoder.mlp1(x.reshape(x.shape[0], -1, x.shape[-1]))
        functions.append(('projection', projection))
        for name, fn in functions:
            inp = h
            pack = capture(lambda fn=fn, inp=inp: fn(inp), stream)
            pack.update(name=name, inp=inp)
            h = pack['output']
            self.parts.append(pack)
        with torch.cuda.stream(stream):
            self.full['graph'].replay()
            for pack in self.parts:
                pack['graph'].replay()
        stream.synchronize()
        check = compare(self.full['output'], h)
        assert check['exact'] and check['finite'], check
        self.check = check

    def start(self, pixels, policy, gate, dependency=None):
        # Called only after the previous complete two-frame trial has drained.
        self.policy, self.gate, self.done = policy, gate, 0
        self.offered, self.skipped = 0, 0
        self.pending = torch.cuda.Event()
        self.pending.record(self.stream)
        self.ready = dependency if dependency is not None else torch.cuda.Event()
        if dependency is None:
            self.ready.record()
        self.stream.wait_event(self.ready)
        with torch.cuda.stream(self.stream):
            self.input.copy_(pixels)
        self.end = torch.cuda.Event(enable_timing=True)
        self.first = torch.cuda.Event(enable_timing=True)
        self.started = False

    def offer(self, marks):
        if self.policy == 'serial' or self.done == len(self.parts):
            return
        if self.policy == 'prefix' and self.done:
            return
        if not self.pending.query():
            self.skipped += 1
            return
        self.offered += 1
        wait(self.stream, marks[self.gate])
        with torch.cuda.stream(self.stream):
            if not self.started:
                self.first.record()
                self.started = True
            if self.policy == 'full':
                with torch.cuda.nvtx.range('B_vision|full'):
                    self.full['graph'].replay()
                self.done = len(self.parts)
            else:
                quota = 1 if self.policy == 'prefix' else int(self.policy[len('rolling'):])
                for _ in range(min(quota, len(self.parts)-self.done)):
                    part = self.parts[self.done]
                    with torch.cuda.nvtx.range('B_vision|' + part['name']):
                        part['graph'].replay()
                    self.done += 1
            self.pending.record()
            if self.done == len(self.parts):
                self.end.record()

    def finish(self, a_end):
        self.advanced = self.done
        self.stream.wait_event(a_end)
        with torch.cuda.stream(self.stream):
            if not self.started:
                self.first.record()
                self.started = True
            if self.policy == 'serial':
                self.full['graph'].replay()
                self.done = len(self.parts)
                self.end.record()
            elif self.done < len(self.parts):
                for part in self.parts[self.done:]:
                    with torch.cuda.nvtx.range('B_tail|' + part['name']):
                        part['graph'].replay()
                self.done = len(self.parts)
                self.end.record()
        torch.cuda.current_stream().wait_event(self.end)
        return self.full['output'] if self.policy in ('serial', 'full') else self.parts[-1]['output']


def synthetic(out):
    stream = torch.cuda.Stream(priority=-1)
    side = torch.cuda.Stream()
    x = torch.arange(256, device='cuda', dtype=torch.float32)
    marks = {i: Marker() for i in (0, 12, 23)}
    owner = torch.cuda.CUDAGraph()
    owner.enable_debug_mode()
    with torch.cuda.graph(owner, stream=stream):
        marks[0].record(stream)
        a = x * 2
        marks[12].record(stream)
        a = a + 1
        marks[23].record(stream)
        raw = capture_handle()
    graph = DeterministicGraph(owner, raw)
    results = []
    for gate in (0, 12, 23):
        for _ in range(20):
            with torch.cuda.stream(stream):
                graph.replay()
                end = torch.cuda.Event()
                end.record()
            wait(side, marks[gate])
            with torch.cuda.stream(side):
                b = x + 3
                side.wait_event(end)
                b = b * 2
            torch.cuda.synchronize()
            assert torch.equal(a, x*2+1) and torch.equal(b, (x+3)*2)
        results.append(dict(gate=gate, repeats=20, exact=True))
    save(out/'synthetic.json', results)
    print('SYNTHETIC PASS 60 cross-stream dependency trials', flush=True)


def profile_modules(bank, vision, out):
    rows = []
    cases = [('vision_full', vision.stream, [vision.full])]
    cases += [('vision_segmented', vision.stream, vision.parts)]
    cases += [(p['name'], vision.stream, [p]) for p in vision.parts]
    cases += [('language_' + str(k[0][1]), bank.stream, [v]) for k, v in bank.packs.items()]
    for name, stream, packs in cases:
        samples = []
        for repeat in range(11):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            with torch.cuda.stream(stream):
                start.record()
                for pack in packs:
                    pack['graph'].replay()
                end.record()
            end.synchronize()
            row = dict(ms=start.elapsed_time(end))
            if name.startswith('language_'):
                row['layer_gates_ms'] = {i: m.elapsed_from(start) for i, m in packs[0]['marks'].items()}
            if repeat >= 2:
                samples.append(row)
        rows.append(dict(name=name, samples=samples, median_ms=statistics.median(r['ms'] for r in samples)))
    save(out/'module_profile.json', rows)


def stream_trial(model, examples, records, encoder, extract, bank, vision,
                 a_pixels, a_vision, policy, gate, period_ms, repeat):
    """Finite FIFO stream of unique existing frames, no drops or future work."""
    torch.cuda.synchronize()
    start_wall = time.perf_counter()
    rows = []
    current = None
    with torch.cuda.stream(bank.stream):
        for i, (example, record) in enumerate(zip(examples, records)):
            release = period_ms*i
            remaining = release/1000 - (time.perf_counter()-start_wall)
            if remaining > 0:
                time.sleep(remaining)
            started = 1000*(time.perf_counter()-start_wall)
            if current is None:
                a_pixels.copy_(record['pixels'])
                a_vision['graph'].replay()
                current = a_vision['output']
            # B's next iteration reuses its buffers. Consume this frame's
            # visual result before permitting any overwrite, including serial.
            current = current.clone()
            consumed = torch.cuda.Event()
            consumed.record()
            encoder.extract_feature = lambda x: current
            has_next = i+1 < len(examples)
            launched = False
            arrival_at_launch = None
            bank.calls = []
            bank.step_events = []
            bank.measure_steps = True
            def offer(marks):
                nonlocal launched, arrival_at_launch
                if not has_next or policy == 'serial':
                    return
                now = 1000*(time.perf_counter()-start_wall)
                if now < period_ms*(i+1):
                    return
                if not launched:
                    vision.start(records[i+1]['pixels'], policy, gate, consumed)
                    launched = True
                    arrival_at_launch = now
                vision.offer(marks)
            bank.callback = offer
            output = model(example)
            bank.callback = None
            bank.measure_steps = False
            a_end = torch.cuda.Event()
            a_end.record()
            a_end.synchronize()
            finished = 1000*(time.perf_counter()-start_wall)
            # Checks run after the entire timed stream, not between frames.
            rows.append(dict(index=i, release_ms=release, dispatch_ms=started,
                             completion_ms=finished, latency_ms=finished-release,
                             next_vision_dispatch_ms=arrival_at_launch,
                             forward_lengths=list(bank.calls), output=output,
                             language_step_ms=[start.elapsed_time(end) for start, end in bank.step_events]))
            if has_next:
                remaining = period_ms*(i+1)/1000 - (time.perf_counter()-start_wall)
                if remaining > 0:
                    time.sleep(remaining)
                if not launched:
                    vision.start(records[i+1]['pixels'], 'serial', gate, consumed)
                current = vision.finish(a_end)
                rows[-1]['b_issued_before_a_end'] = vision.advanced
            else:
                current = None
        total_ms = 1000*(time.perf_counter()-start_wall)
        encoder.extract_feature = extract
        for record, row in zip(records, rows):
            row['check'] = compare(record['ref'], row.pop('output'))
            assert row['check']['exact'] and row['check']['finite']
            if row['next_vision_dispatch_ms'] is not None:
                assert row['next_vision_dispatch_ms'] >= period_ms*(row['index']+1)
    return dict(policy=policy, gate=gate, period_ms=period_ms, repeat=repeat,
                total_ms=total_ms, frames=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=11)
    p.add_argument('--pairs', type=int, default=2)
    p.add_argument('--prompt', choices=['descriptive', 'direct'], default='descriptive')
    p.add_argument('--policies', nargs='+', default=['serial', 'full', 'prefix', 'rolling1', 'rolling2', 'rolling4'])
    p.add_argument('--gates', nargs='+', type=int, default=[0, 12, 23])
    p.add_argument('--trace', action='store_true')
    p.add_argument('--stream-frames', type=int, default=0)
    p.add_argument('--stream-repeats', type=int, default=7)
    p.add_argument('--stream-policies', nargs='+', default=['serial:0', 'full:0', 'prefix:0', 'rolling4:23'])
    p.add_argument('--stream-bracketed', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__), Path(__file__).with_name('graph_signal.py'),
             LEGACY/'experiment_utils.py', LEGACY/'protection_probe.py', LEGACY/'progress_chain.py',
             ROOT/'research/feature_urgency/extract_features.py']
    for path in files:
        (args.out/path.name).write_bytes(path.read_bytes())
    save(args.out/'environment.json', dict(args={**vars(args), 'out': str(args.out)},
         torch=torch.__version__, cuda=torch.version.cuda,
         sources={str(path): sha256(path) for path in files},
         scope='GPU-ready full native generation, all-one mask specialized, no KV reuse, no forced tokens'))
    torch.set_num_threads(2)
    torch.manual_seed(0)
    random.seed(0)
    import extract_features as native
    import transformers.dynamic_module_utils as dynamic
    native.ROOT = args.out
    dynamic.HF_MODULES_CACHE = str(args.out/'hf_modules')
    with torch.inference_mode():
        synthetic(args.out)
        model, processor = native.load_model()
        tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
        frames = ROOT/'research/feature_urgency/artifacts/pilot/town01_route_00_avoid/frames.json'
        rows = json.loads(frames.read_text())[:max(args.pairs+1, args.stream_frames)]
        build_input = native.driving_input
        if args.prompt == 'direct':
            source = textwrap.dedent(inspect.getsource(build_input))
            assert source.count('What should the ego do next?') == 1
            ns = dict(build_input.__globals__)
            exec(compile(source.replace('What should the ego do next?', 'Predict the waypoints.'), '<direct_prompt>', 'exec'), ns)
            build_input = ns['driving_input']
        examples = [build_input(row, frames.parent, tokenizer) for row in rows]
        sa, sb = torch.cuda.Stream(priority=-1), torch.cuda.Stream(priority=0)
        encoder = model.vision_model.image_encoder.model
        extract = encoder.extract_feature
        records = []
        torch.cuda.synchronize()
        with torch.cuda.stream(sa):
            for ex in examples:
                slot = {}
                def observed(x):
                    slot['pixels'] = x.clone()
                    result = extract(x)
                    slot['vision'] = result.clone()
                    return result
                encoder.extract_feature = observed
                try:
                    slot['ref'] = clone(model(ex))
                finally:
                    encoder.extract_feature = extract
                records.append(slot)
            sa.synchronize()
            print('NATIVE REFERENCES', [r['ref'][2] for r in records], flush=True)
            bank = LanguageGraphs(model, sa)
            model.language_model.forward = bank
            for ex, rec in zip(examples, records):
                actual = model(ex)
                check = compare(rec['ref'], actual)
                assert check['exact'] and check['finite'], check
                rec['graph_check'] = check
            bank.allow_build = False
        save(args.out/'provenance.json', dict(checkpoint=sha256(native.CHECKPOINT),
             inputs=[dict(row=row, image_sha=sha256(frames.parent/row['image']),
                          language=rec['ref'][2], graph_check=rec['graph_check']) for row, rec in zip(rows, records)],
             language_graph_checks=bank.checks))
        print('BUILD VISION', flush=True)
        vision = VisionGraphs(encoder, records[1]['pixels'], sb)
        # A's own visual encoding also has a compact graph and dynamic input copy.
        a_pixels = records[0]['pixels'].clone()
        a_vision = capture(lambda: extract(a_pixels), sa)
        save(args.out/'vision.json', dict(check=vision.check, stages=[r['name'] for r in vision.parts]))
        profile_modules(bank, vision, args.out)
        configs = [('serial', 0)] + [(policy, gate) for policy in args.policies if policy != 'serial' for gate in args.gates]
        results = []

        def run(pair, policy, gate, repeat):
            r0, r1 = records[pair:pair+2]
            torch.cuda.synchronize()
            begin = time.perf_counter()
            start, a_end, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            with torch.cuda.stream(sa):
                start.record()
                torch.cuda.nvtx.range_push('frame0')
                a_pixels.copy_(r0['pixels'])
                a_vision['graph'].replay()
                encoder.extract_feature = lambda x: a_vision['output']
                vision.start(r1['pixels'], policy, gate)
                bank.calls = []
                bank.callback = vision.offer
                y0 = model(examples[pair])
                bank.callback = None
                a_end.record()
                a_end.synchronize()
                torch.cuda.nvtx.range_pop()
                first_wall = 1000*(time.perf_counter()-begin)
                first_calls = list(bank.calls)
                next_features = vision.finish(a_end)
                encoder.extract_feature = lambda x: next_features
                torch.cuda.nvtx.range_push('frame1')
                y1 = model(examples[pair+1])
                end.record()
                end.synchronize()
                torch.cuda.nvtx.range_pop()
                wall = 1000*(time.perf_counter()-begin)
                encoder.extract_feature = extract
                checks = [compare(r0['ref'], y0), compare(r1['ref'], y1)]
                assert all(c['exact'] and c['finite'] for c in checks), checks
            return dict(pair=pair, policy=policy, gate=gate, repeat=repeat,
                        first_ms=start.elapsed_time(a_end), total_ms=start.elapsed_time(end),
                        first_wall_ms=first_wall, wall_ms=wall,
                        b_start_ms=start.elapsed_time(vision.first), b_end_ms=start.elapsed_time(vision.end),
                        b_issued_before_a_end=vision.advanced, offers=vision.offered, skipped=vision.skipped,
                        a_forward_lengths=first_calls, b_forward_lengths=bank.calls[len(first_calls):], checks=checks)

        for pair in range(args.pairs):
            for policy, gate in configs:
                row = run(pair, policy, gate, -1)
                print('WARM', pair, policy, gate, round(row['first_ms'], 2), round(row['total_ms'], 2), flush=True)
            if args.trace:
                torch.cuda.cudart().cudaProfilerStart()
            for repeat in range(args.repeats):
                order = list(configs)
                random.shuffle(order)
                for policy, gate in order:
                    with torch.cuda.nvtx.range(f'fixed|{pair}|{policy}|{gate}|{repeat}'):
                        row = run(pair, policy, gate, repeat)
                    results.append(row)
                save(args.out/'timing.json', results)
                print('ROUND', pair, repeat, 'rows', len(results), flush=True)
            if args.trace:
                torch.cuda.cudart().cudaProfilerStop()
        save(args.out/'summary.json', dict(rows=len(results), all_exact=True,
             memory_allocated=torch.cuda.memory_allocated(), memory_reserved=torch.cuda.memory_reserved(),
             graph_count=len(bank.packs)))
        if args.stream_frames and args.stream_bracketed:
            bracketed = []
            configs = [(p.split(':')[0], int(p.split(':')[1]), period)
                       for p in args.stream_policies if not p.startswith('serial:') for period in (0, 50)]
            for repeat in range(-1, args.stream_repeats):
                order = list(configs)
                random.shuffle(order)
                for policy, gate, period in order:
                    triple = {}
                    for name, mode in [('before', 'serial'), ('candidate', policy), ('after', 'serial')]:
                        triple[name] = stream_trial(model, examples[:args.stream_frames], records[:args.stream_frames],
                                                   encoder, extract, bank, vision, a_pixels, a_vision,
                                                   mode, gate, period, repeat)
                    if repeat >= 0:
                        bracketed.append(triple)
                    print('BRACKET', repeat, policy, period,
                          [round(triple[k]['total_ms'], 2) for k in ('before', 'candidate', 'after')], flush=True)
                save(args.out/'stream_bracketed.json', bracketed)
        elif args.stream_frames:
            stream_rows = []
            configs = [(p.split(':')[0], int(p.split(':')[1]), period)
                       for p in args.stream_policies for period in (0, 50)]
            for repeat in range(-1, args.stream_repeats):
                order = list(configs)
                random.shuffle(order)
                for policy, gate, period in order:
                    row = stream_trial(model, examples[:args.stream_frames], records[:args.stream_frames],
                                       encoder, extract, bank, vision, a_pixels, a_vision,
                                       policy, gate, period, repeat)
                    if repeat >= 0:
                        stream_rows.append(row)
                    print('STREAM', repeat, policy, gate, period, round(row['total_ms'], 2), flush=True)
                save(args.out/'stream_timing.json', stream_rows)
        print('COMPLETE', len(results), flush=True)


if __name__ == '__main__':
    main()
