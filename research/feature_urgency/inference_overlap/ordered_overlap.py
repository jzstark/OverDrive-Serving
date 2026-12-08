"""Dependency-preserving two-input SimLingo Qwen replay, not a full agent benchmark."""
import argparse
import ctypes
import faulthandler
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch

from experiment_utils import clone, compare, describe, save, sha256

HERE = Path(__file__).resolve().parent


class GraphMarker:
    """Public Driver API event node; older PyTorch lacks external capture events."""
    def __init__(self):
        self.driver = ctypes.CDLL('libcuda.so.1')
        self.event = ctypes.c_void_p()
        assert self.driver.cuEventCreate(ctypes.byref(self.event), 0) == 0

    def record(self, stream):
        status, ident, graph, deps, count = (ctypes.c_int(), ctypes.c_uint64(), ctypes.c_void_p(),
                                            ctypes.POINTER(ctypes.c_void_p)(), ctypes.c_size_t())
        ret = self.driver.cuStreamGetCaptureInfo_v2(ctypes.c_void_p(stream.cuda_stream),
            ctypes.byref(status), ctypes.byref(ident), ctypes.byref(graph),
            ctypes.byref(deps), ctypes.byref(count))
        assert ret == 0 and status.value == 1, (ret, status.value)
        node = ctypes.c_void_p()
        assert self.driver.cuGraphAddEventRecordNode(ctypes.byref(node), graph, deps, count, self.event) == 0

    def elapsed_from(self, start):
        ms = ctypes.c_float()
        ret = self.driver.cuEventElapsedTime(ctypes.byref(ms), ctypes.c_void_p(start.cuda_event), self.event)
        assert ret == 0, ret
        return ms.value

    def __del__(self):
        self.driver.cuEventDestroy_v2(self.event)


def capture_inputs(out):
    root = Path('/repo/research/feature_urgency')
    sys.path.insert(0, str(root))
    import extract_features as native
    import transformers.dynamic_module_utils as dynamic
    native.ROOT = out
    dynamic.HF_MODULES_CACHE = str(out / 'hf_modules')
    os.environ['HF_MODULES_CACHE'] = str(out / 'hf_modules')
    model, processor = native.load_model()
    tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    layers = next(m for n, m in model.language_model.model.named_modules()
                  if n.endswith('layers') and isinstance(m, torch.nn.ModuleList))
    frames = root / 'artifacts/pilot/town01_route_00_avoid/frames.json'
    rows = json.loads(frames.read_text())
    inputs, provenance = [], []
    for row in rows[:2]:
        record = {'outputs': {}}
        def before(module, args, kwargs):
            if 'args' not in record:
                record.update(args=clone(args), kwargs=clone(kwargs))
        handles = [layers[0].register_forward_pre_hook(before, with_kwargs=True)]
        for i, layer in enumerate(layers):
            def after(module, args, output, i=i):
                if i not in record['outputs']:
                    record['outputs'][i] = clone(output[0])
            handles.append(layer.register_forward_hook(after))
        try:
            result = model(native.driving_input(row, frames.parent, tokenizer))
        finally:
            for handle in handles:
                handle.remove()
        inputs.append(record)
        provenance.append(dict(frame=row, image_sha=sha256(frames.parent / row['image']),
                               input=describe(record['args']), kwargs=describe(record['kwargs']),
                               language=result[2]))
    save(out / 'provenance.json', dict(checkpoint_sha=sha256(native.CHECKPOINT), frames=provenance))
    return model, layers, inputs


class Chain:
    def __init__(self, label, stream, segmented=True):
        self.label, self.stream, self.segmented = label, stream, segmented
        self.nodes = []
        self.retained = []

    def op(self, layer, kind, fn, *args):
        if not self.segmented:
            value = fn(*args)
            if torch.cuda.is_current_stream_capturing():
                self.retained.append(value)
            return value
        with torch.cuda.stream(self.stream):
            value = fn(*args)
        self.stream.synchronize()
        self.nodes.append(dict(layer=layer, kind=kind, output=value, fn=fn, args=args))
        return value


def execute(chain, layers, record, count):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv
    from transformers.modeling_flash_attention_utils import flash_attn_func
    x = record['args'][0] if record['args'] else record['kwargs']['hidden_states']
    kw = record['kwargs']
    cache = kw.get('past_key_value')
    assert (cache is None or cache.get_seq_length() == 0) and kw.get('attention_mask') is None
    pos = kw['position_ids']
    position_embeddings = kw.get('position_embeddings')
    for i, layer in enumerate(layers[:count]):
        attn, mlp = layer.self_attn, layer.mlp
        assert type(attn).__name__ == 'Qwen2FlashAttention2'
        assert not attn.training and not attn.config.use_sliding_window
        b, length, _ = x.shape
        residual = x
        h = chain.op(i, 'norm', layer.input_layernorm, x)
        q = chain.op(i, 'q', attn.q_proj, h)
        k = chain.op(i, 'k', attn.k_proj, h)
        v = chain.op(i, 'v', attn.v_proj, h)
        def pack(q, k, v, attn=attn, b=b, length=length):
            q = q.view(b, length, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = k.view(b, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            v = v.view(b, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            cos, sin = position_embeddings if position_embeddings is not None else attn.rotary_emb(v, pos)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = repeat_kv(k, attn.num_key_value_groups)
            v = repeat_kv(v, attn.num_key_value_groups)
            assert q.dtype != torch.float32
            return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k, v = chain.op(i, 'rope_pack', pack, q, k, v)
        causal = attn.is_causal and (not attn._flash_attn_uses_top_left_mask or length != 1)
        def attention(q, k, v, causal=causal, b=b, length=length, attn=attn):
            y = flash_attn_func(q, k, v, 0.0, softmax_scale=None, causal=causal,
                               deterministic=os.environ.get('FLASH_ATTENTION_DETERMINISTIC', '0') == '1')
            return y.reshape(b, length, attn.hidden_size).contiguous()
        h = chain.op(i, 'attention', attention, q, k, v)
        h = chain.op(i, 'o', attn.o_proj, h)
        x = chain.op(i, 'attn_residual', torch.add, residual, h)
        residual = x
        h = chain.op(i, 'post_norm', layer.post_attention_layernorm, x)
        gate = chain.op(i, 'gate', mlp.gate_proj, h)
        gate = chain.op(i, 'silu', mlp.act_fn, gate)
        up = chain.op(i, 'up', mlp.up_proj, h)
        h = chain.op(i, 'multiply', torch.mul, gate, up)
        h = chain.op(i, 'down', mlp.down_proj, h)
        x = chain.op(i, 'ffn_residual', torch.add, residual, h)
    return x


def time_graph(graph, repeats=9, unroll=1):
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(unroll):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / unroll)
    return samples


def composed(nodes, stream):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for node in nodes:
            node['fn'](*node['args'])
    return graph


def pair_graph(na, nb, sa, sb, serial=False, unroll=1):
    graph = torch.cuda.CUDAGraph()
    events = [torch.cuda.Event() for _ in range(3)]
    with torch.cuda.graph(graph, stream=sa):
        for _ in range(unroll):
            events[0].record(sa)
            sb.wait_event(events[0])
            na['fn'](*na['args'])
            events[1].record(sa)
            if serial:
                sb.wait_event(events[1])
            with torch.cuda.stream(sb):
                nb['fn'](*nb['args'])
                events[2].record(sb)
            sa.wait_event(events[2])
    return graph, events


def calibrate(a, b, out):
    # Same native shapes, first-layer weights only; later layers are held out from pair calibration.
    aa = [n for n in a.nodes if n['layer'] == 0]
    bb = [n for n in b.nodes if n['layer'] == 0]
    solo = {}
    for label, nodes, stream in [('a', aa, a.stream), ('b', bb, b.stream)]:
        for node in nodes:
            graph = composed([node] * 20, stream)
            solo[label, node['kind']] = statistics.median(time_graph(graph, 7)) / 20
    rows = []
    for na in aa:
        for nb in bb:
            # Pair graphs serialize 20 independent repetitions to amortize host submission.
            bulk, events = pair_graph(na, nb, a.stream, b.stream, unroll=20)
            samples = [v / 20 for v in time_graph(bulk, 7)]
            rows.append(dict(a=na['kind'], b=nb['kind'], a_ms=solo['a', na['kind']],
                             b_ms=solo['b', nb['kind']], parallel_ms=statistics.median(samples),
                             samples=samples))
        save(out / 'calibration.json', rows)
        print('CALIBRATED', na['kind'], flush=True)
    return {(r['a'], r['b']): r for r in rows}


def schedule(a, b, lookup, tolerance):
    slots, j = [], 0
    for i, na in enumerate(a.nodes):
        take = False
        if j < len(b.nodes):
            r = lookup[na['kind'], b.nodes[j]['kind']]
            take = r['parallel_ms'] <= r['a_ms'] * (1 + tolerance)
        slots.append((i, j if take else None))
        j += int(take)
    slots.extend((None, k) for k in range(j, len(b.nodes)))
    assert [i for i, _ in slots if i is not None] == list(range(len(a.nodes)))
    assert [j for _, j in slots if j is not None] == list(range(len(b.nodes)))
    return slots


def scheduled_graph(a, b, slots):
    graph, events = torch.cuda.CUDAGraph(), []
    a_end, b_end = GraphMarker(), GraphMarker()
    maps, outputs = [{}, {}], [None, None]
    def call(node, index):
        def remap(value):
            if torch.is_tensor(value):
                return maps[index].get(id(value), value)
            if isinstance(value, tuple):
                return tuple(remap(v) for v in value)
            return value
        value = node['fn'](*remap(node['args']))
        def remember(old, new):
            if torch.is_tensor(old):
                maps[index][id(old)] = new
            elif isinstance(old, tuple):
                for x, y in zip(old, new):
                    remember(x, y)
        remember(node['output'], value)
        outputs[index] = value
    with torch.cuda.graph(graph, stream=a.stream):
        for slot_index, (i, j) in enumerate(slots):
            if i is None:
                # Once A is done, drain B without an unnecessary cross-stream join per operator.
                begin, end = torch.cuda.Event(), torch.cuda.Event()
                events.extend([begin, end])
                begin.record(a.stream)
                b.stream.wait_event(begin)
                with torch.cuda.stream(b.stream):
                    for ai, bj in slots[slot_index:]:
                        assert ai is None
                        call(b.nodes[bj], 1)
                    b_end.record(b.stream)
                    end.record(b.stream)
                a.stream.wait_event(end)
                break
            if j is not None:
                begin, end = torch.cuda.Event(), torch.cuda.Event()
                events.extend([begin, end])
                begin.record(a.stream)
                b.stream.wait_event(begin)
            if i is not None:
                call(a.nodes[i], 0)
                if i == len(a.nodes) - 1:
                    a_end.record(a.stream)
            if j is not None:
                with torch.cuda.stream(b.stream):
                    call(b.nodes[j], 1)
                    if j == len(b.nodes) - 1:
                        b_end.record(b.stream)
                    end.record(b.stream)
                a.stream.wait_event(end)
    return graph, a_end, b_end, (events, outputs, maps)


def measure_modes(modes, outputs, refs, repeats, out):
    rows = []
    for name, (graph, *_) in modes.items():
        print('WARM_MODE', name, 'allocated_MB', torch.cuda.memory_allocated()/1e6, flush=True)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    torch.cuda.synchronize()
    for repeat in range(repeats):
        keys = list(modes)
        if repeat % 2:
            keys.reverse()
        for key in keys:
            graph, ae, be, _ = modes[key]
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            if repeat == 0:
                for value in modes[key][3][1]:
                    value.fill_(float('nan'))
            torch.cuda.synchronize()
            wall = time.perf_counter()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            rows.append(dict(mode=key, repeat=repeat, gpu_ms=start.elapsed_time(end),
                             wall_ms=1000*(time.perf_counter()-wall),
                             a_finish_ms=ae.elapsed_from(start), b_finish_ms=be.elapsed_from(start)))
            if repeat == 0:
                checks = {label: compare(refs[label], y) for label, y in zip(['A', 'B'], modes[key][3][1])}
                assert all(v['exact'] and v['finite'] for v in checks.values()), (key, checks)
                save(out / (key + '_checks.json'), checks)
    checks = {name: compare(refs[name], value) for name, value in outputs.items()}
    assert all(v['exact'] and v['finite'] for v in checks.values()), checks
    save(out / 'timing.json', rows)
    save(out / 'output_checks.json', checks)
    return rows


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--layers', type=int, default=24)
    parser.add_argument('--repeats', type=int, default=31)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--calibration', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'ordered_overlap_source.py').write_text(Path(__file__).read_text())
    torch.set_num_threads(2)
    torch.manual_seed(0)
    with torch.inference_mode():
        if args.self_test:
            sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
            a, b = Chain('A', sa), Chain('B', sb)
            for chain, value in [(a, 2.0), (b, 3.0)]:
                x = torch.full((256, 256), value, device='cuda')
                y = chain.op(0, 'multiply', torch.mul, x, x)
                z = chain.op(0, 'add', torch.add, y, x)
            modes = {'serial': scheduled_graph(a, b, [(0, None), (1, None), (None, 0), (None, 1)]),
                     'parallel': scheduled_graph(a, b, [(0, 0), (1, 1)])}
            refs = {'A': torch.full((256, 256), 6.0, device='cuda'),
                    'B': torch.full((256, 256), 12.0, device='cuda')}
            rows = measure_modes(modes, {}, refs, 5, args.out)
            assert all(0 < r['a_finish_ms'] <= r['gpu_ms'] and 0 < r['b_finish_ms'] <= r['gpu_ms'] for r in rows)
            print('CUDA_SELF_TEST_PASSED', flush=True)
            return
        model, layers, inputs = capture_inputs(args.out)
        assert 0 < args.layers <= len(layers)
        for record in inputs:
            assert bool((torch.diff(record['kwargs']['position_ids'], dim=-1) >= 0).all())
        eager = {}
        for label, record in zip(['A', 'B'], inputs):
            samples = []
            for _ in range(9):
                kw = clone(record['kwargs'])
                x = record['args'][0]
                torch.cuda.synchronize()
                start = time.perf_counter()
                for layer in layers[:args.layers]:
                    x = layer(x, **kw)[0]
                torch.cuda.synchronize()
                samples.append(1000*(time.perf_counter()-start))
            assert compare(record['outputs'][args.layers-1], x)['exact']
            eager[label] = samples
        save(args.out / 'native_eager.json', eager)
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        chains, outputs, refs, baseline = [], {}, {}, {}
        for label, stream, record in zip(['A', 'B'], streams, inputs):
            chain = Chain(label, stream)
            value = execute(chain, layers, record, args.layers)
            ref = record['outputs'][args.layers-1]
            check = compare(ref, value)
            print('NATIVE_CHECK', label, check['exact'], check['max_abs'], flush=True)
            assert check['exact'] and check['finite'], check
            chains.append(chain)
            outputs[label], refs[label] = value, ref
            save(args.out / ('chain_' + label + '.json'),
                 [dict(layer=n['layer'], kind=n['kind'], output=describe(n['output'])) for n in chain.nodes])
            # Capture the same operations directly, without boundaries between child graphs.
            plain = Chain(label, stream, segmented=False)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    execute(plain, layers, record, args.layers)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = execute(plain, layers, record, args.layers)
            graph.replay()
            torch.cuda.synchronize()
            assert compare(ref, y)['exact']
            baseline[label] = (graph, y, plain)
            print('CHAIN_READY', label, len(chain.nodes), flush=True)
        a, b = chains
        if args.calibration:
            rows = json.loads(args.calibration.read_text())
            save(args.out / 'calibration.json', rows)
            save(args.out / 'calibration_source.json', dict(path=str(args.calibration), sha=sha256(args.calibration)))
            lookup = {(r['a'], r['b']): r for r in rows}
        else:
            lookup = calibrate(a, b, args.out)
        torch.cuda.empty_cache()
        modes, plans = {}, {}
        # Unsegmented graph baselines use the same marker placement as the scheduled graphs.
        whole = []
        for chain in chains:
            proxy = Chain(chain.label, chain.stream)
            record = inputs[len(whole)]
            plain = Chain(chain.label, chain.stream, segmented=False)
            proxy.nodes = [dict(fn=lambda plain=plain, record=record: execute(plain, layers, record, args.layers),
                                args=(), output=baseline[chain.label][1])]
            whole.append(proxy)
        modes['whole_serial'] = scheduled_graph(*whole, [(0, None), (None, 0)])
        modes['whole_parallel'] = scheduled_graph(*whole, [(0, 0)])
        plans['segmented_serial'] = [(i, None) for i in range(len(a.nodes))] + [(None, j) for j in range(len(b.nodes))]
        for tolerance in [0.02, 0.05, 0.10]:
            key = 'head_greedy_' + str(int(tolerance*100))
            plans[key] = schedule(a, b, lookup, tolerance)
        for name, slots in plans.items():
            start = time.perf_counter()
            modes[name] = scheduled_graph(a, b, slots)
            save(args.out / (name + '_schedule.json'), dict(slots=slots,
                 paired=sum(i is not None and j is not None for i, j in slots),
                 graph_build_ms=1000*(time.perf_counter()-start)))
        all_outputs = {**outputs, **{k+'_whole': v[1] for k, v in baseline.items()}}
        all_refs = {**refs, **{k+'_whole': v for k, v in refs.items()}}
        rows = measure_modes(modes, all_outputs, all_refs, args.repeats, args.out)
        summary = {}
        for name in modes:
            samples = [r for r in rows if r['mode'] == name]
            summary[name] = {k: statistics.median(r[k] for r in samples)
                             for k in ['gpu_ms', 'wall_ms', 'a_finish_ms', 'b_finish_ms']}
            print('RESULT', name, summary[name], flush=True)
        solo = {k: time_graph(v[0], 31) for k, v in baseline.items()}
        save(args.out / 'solo.json', solo)
        save(args.out / 'summary.json', summary)
        save(args.out / 'environment.json', dict(script_sha=sha256(__file__),
             torch=torch.__version__, cuda=torch.version.cuda, device=str(torch.cuda.get_device_properties(0)),
             layers=args.layers, nodes_per_chain=len(a.nodes),
             allocated_bytes=torch.cuda.memory_allocated(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             tf32=torch.backends.cuda.matmul.allow_tf32))
        torch.cuda.cudart().cudaProfilerStart()
        for name, (graph, *_) in modes.items():
            torch.cuda.nvtx.range_push('ORDERED_' + name)
            graph.replay()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == '__main__':
    main()
