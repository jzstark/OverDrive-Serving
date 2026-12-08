"""Finite real-input FIFO replay: CPU preparation / transfer / native model."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time

import numpy as np
import torch
from experiment_utils import compare, save, sha256, state, restore

HERE = Path(__file__).resolve().parent


def tree(value, fn, memo=None):
    if memo is None:
        memo = {}
    if id(value) in memo:
        return memo[id(value)]
    if torch.is_tensor(value):
        result = fn(value)
    elif isinstance(value, dict):
        result = {k: tree(v, fn, memo) for k, v in value.items()}
    elif isinstance(value, tuple):
        parts = [tree(v, fn, memo) for v in value]
        result = type(value)(*parts) if hasattr(value, '_fields') else tuple(parts)
    elif isinstance(value, list):
        result = [tree(v, fn, memo) for v in value]
    else:
        result = value
    memo[id(value)] = result
    return result


def summary_check(a, b):
    result = compare(a, b)
    return {k: v for k, v in result.items() if k != 'leaves'}


def setup(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    generators = []
    if args.workload == 'minddrive':
        from adapters.minddrive.native import build_runtime, batch_for_index, sample_identity
        root = Path('/opt/MindDrive')
        config = root/'adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py'
        ckpt = root/'ckpts/minddrive_rltrain.pth'
        ann = Path(getattr(args, 'ann', root/'data/infos/b2d_infos_val_smoke8.pkl'))
        runtime = build_runtime(config, ckpt, ann, seed=0, workers_per_gpu=0)
        model = runtime.model.module
        model.requires_grad_(False)
        model.save_path = str(args.out/'native_text')+'/'
        assert args.frames <= len(runtime.dataset)
        def prepare(i):
            random.seed(1000+i)
            np.random.seed(1000+i)
            return batch_for_index(runtime, i)
        prepare.runtime = runtime  # Let execution probes configure the actual input pipeline.
        for transform in runtime.dataset.pipeline.transforms:
            for value in vars(transform).values():
                if isinstance(value, np.random.Generator):
                    generators.append((value, copy.deepcopy(value.bit_generator.state)))
        def select(result):
            d = result[0]['pts_bbox']
            return {k: d[k] for k in ['ego_fut_preds', 'pw_ego_fut_pred', 'speed_value', 'path_value'] if k in d}
        def predict(data):
            return select(model(data, return_loss=False))
        def native_predict(data):
            return select(runtime.model(data, return_loss=False))
        # Warm up native path and establish a reusable initial temporal state.
        with torch.inference_mode():
            native_predict(prepare(0))
        torch.cuda.synchronize()
        initial = state(model)
        def reset():
            restore(model, initial)
            for gen, gen_state in generators:
                gen.bit_generator.state = copy.deepcopy(gen_state)
        identities = [sample_identity(runtime, i) for i in range(args.frames)]
        files = [config, ann, ckpt]
        original_grid = model.grid_mask.forward
        def enable_split():
            assert not model.grid_mask.training
            model.grid_mask.forward = lambda x: x
        def disable_split():
            model.grid_mask.forward = original_grid
        native_input = prepare
    else:
        sys.path.insert(0, '/repo/research/feature_urgency')
        import extract_features as native
        native.ROOT = args.out
        import transformers.dynamic_module_utils as dynamic
        dynamic.HF_MODULES_CACHE = str(args.out/'hf_modules')
        os.environ['HF_MODULES_CACHE'] = str(args.out/'hf_modules')
        model, processor = native.load_model()
        tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
        frame_file = Path('/repo/research/feature_urgency/artifacts/pilot/town01_route_00_avoid/frames.json')
        rows = json.loads(frame_file.read_text())[:args.frames]
        assert len(rows) == args.frames
        source = inspect.getsource(native.driving_input)
        assert source.count('.cuda()') == 4 and source.count('device="cuda"') == 2
        source = source.replace('.cuda()', '').replace('device="cuda"', 'device="cpu"')
        namespace = dict(native.driving_input.__globals__)
        exec(compile(source, '<cpu_driving_input>', 'exec'), namespace)
        save(args.out/'cpu_input_source.json', {'source': source})
        def prepare(i):
            return namespace['driving_input'](rows[i], frame_file.parent, tokenizer)
        def native_input(i):
            return native.driving_input(rows[i], frame_file.parent, tokenizer)
        predict = model
        native_predict = model
        with torch.inference_mode():
            model(native_input(0))
        torch.cuda.synchronize()
        initial = (torch.get_rng_state(), torch.cuda.get_rng_state())
        def reset():
            torch.set_rng_state(initial[0])
            torch.cuda.set_rng_state(initial[1])
        identities = [{'frame_id': r['frame_id'], 'image': r['image']} for r in rows]
        files = [native.CONFIG, native.CHECKPOINT, frame_file]
        enable_split = disable_split = lambda: None
    save(args.out/'provenance.json', dict(workload=args.workload, identities=identities,
         torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
         threads=torch.get_num_threads(), files={str(p): sha256(p) for p in files},
         script_sha256=sha256(Path(__file__)), args={**vars(args), "out": str(args.out)}))
    return model, prepare, predict, native_input, native_predict, reset, enable_split, disable_split


def replay(args, prepare, predict, reset, mode, period):
    rows = [dict(index=i, release_ms=i*period) for i in range(args.frames)]
    prepared, gpu_inputs, results = [None]*args.frames, [None]*args.frames, [None]*args.frames
    events = [dict() for _ in rows]
    cpu_queue, gpu_queue = queue.Queue(2), queue.Queue(1)
    start_signal = threading.Event()
    cpu_ready, copy_ready = threading.Event(), threading.Event()
    worker_setup = {}
    copy_stream, output_stream = torch.cuda.Stream(), torch.cuda.Stream()
    compute_stream = torch.cuda.current_stream()
    origin = [0.0]
    def now():
        return (time.perf_counter()-origin[0])*1000
    def cpu(i):
        delay = (rows[i]['release_ms']-now())/1000
        if delay > 0:
            time.sleep(delay)
        rows[i]['cpu_start_ms'] = now()
        with torch.cuda.nvtx.range('CPU|%d' % i):
            item = prepare(i)
            rows[i]['prepare_end_ms'] = now()
            sizes = []
            def pin(x):
                assert x.device.type == 'cpu'
                sizes.append(x.numel()*x.element_size())
                return x.pin_memory()
            item = tree(item, pin)
            rows[i]['h2d_bytes'] = sum(sizes)
        rows[i]['cpu_end_ms'] = now()
        prepared[i] = item
        return item
    def upload(i, item):
        rows[i]['h2d_start_ms'] = now()
        with torch.cuda.stream(copy_stream), torch.cuda.nvtx.range('H2D|%d' % i):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            data = tree(item, lambda x: x.to('cuda', non_blocking=True))
            end.record()
        end.synchronize()
        events[i]['h2d'] = (begin, end)
        gpu_inputs[i] = data
        rows[i]['h2d_end_ms'] = now()
        return data
    def output(i, value, done):
        with torch.inference_mode(), torch.cuda.stream(output_stream), torch.cuda.nvtx.range('D2H|%d' % i):
            output_stream.wait_event(done)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            rows[i]['d2h_submit_ms'] = now()
            begin.record()
            sizes = []
            def copy_out(x):
                if x.device.type == 'cpu':
                    return x.clone()
                sizes.append(x.numel()*x.element_size())
                host = torch.empty_like(x, device='cpu', pin_memory=True)
                return host.copy_(x, non_blocking=True)
            host_value = tree(value, copy_out)
            rows[i]['explicit_d2h_bytes'] = sum(sizes)
            end.record()
            end.synchronize()
        events[i]['d2h'] = (begin, end)
        results[i] = host_value
        rows[i]['complete_ms'] = now()
    def get(q):
        item = q.get()
        if isinstance(item, BaseException):
            raise item
        return item
    def cpu_worker():
        try:
            torch.set_num_threads(args.threads)
            with torch.inference_mode():
                warm_start = time.perf_counter()
                warm = tree(prepare(0), lambda x: x.pin_memory())
                del warm
                worker_setup['cpu_warm_ms'] = (time.perf_counter()-warm_start)*1000
                worker_setup['cpu_threads'] = torch.get_num_threads()
        except BaseException as exc:
            cpu_queue.put(exc)
            cpu_ready.set()
            return
        cpu_ready.set()
        start_signal.wait()
        try:
            with torch.inference_mode():
                for i in range(args.frames):
                    cpu_queue.put((i, cpu(i)))
        except BaseException as exc:
            cpu_queue.put(exc)
    def copy_worker():
        with torch.cuda.stream(copy_stream):
            warm = torch.zeros(1, pin_memory=True).to('cuda', non_blocking=True)
            copy_stream.synchronize()
            del warm
        copy_ready.set()
        start_signal.wait()
        try:
            with torch.inference_mode():
                for _ in rows:
                    i, item = get(cpu_queue)
                    gpu_queue.put((i, upload(i, item)))
        except BaseException as exc:
            gpu_queue.put(exc)
    threads = []
    if mode != 'serial':
        threads.append(threading.Thread(target=cpu_worker, daemon=True))
    if mode == 'three_channel':
        threads.append(threading.Thread(target=copy_worker, daemon=True))
    for thread in threads:
        thread.start()
    if mode != 'serial':
        cpu_ready.wait()
    if mode == 'three_channel':
        copy_ready.wait()
    reset()
    pool = ThreadPoolExecutor(1)
    pool.submit(lambda: None).result()
    futures = []
    torch.cuda.synchronize()
    origin[0] = time.perf_counter()
    start_signal.set()
    with torch.inference_mode():
        for i in range(args.frames):
            if mode == 'serial':
                data = upload(i, cpu(i))
            elif mode == 'cpu_gpu':
                index, item = get(cpu_queue)
                assert index == i
                data = upload(i, item)
            else:
                index, data = get(gpu_queue)
                assert index == i
            if len(futures) >= 2:
                futures.pop(0).result()
            rows[i]['model_start_ms'] = now()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.nvtx.range('MODEL|%d' % i):
                begin.record(compute_stream)
                value = predict(data)
                end.record(compute_stream)
            rows[i]['model_return_ms'] = now()
            events[i]['model'] = (begin, end)
            if mode == 'three_channel':
                futures.append(pool.submit(output, i, value, end))
            else:
                output(i, value, end)
        for future in futures:
            future.result()
    total = now()
    for thread in threads:
        thread.join()
    pool.shutdown()
    for i, row in enumerate(rows):
        for stage, (begin, end) in events[i].items():
            row[stage+'_device_ms'] = begin.elapsed_time(end)
        row['latency_ms'] = row['complete_ms']-row['release_ms']
        row['cpu_queue_wait_ms'] = row['cpu_start_ms']-row['release_ms']
        row['post_cpu_wait_ms'] = row['model_start_ms']-row['cpu_end_ms']
    return dict(mode=mode, period_ms=period, total_ms=total, worker_setup=worker_setup, rows=rows), prepared, results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('workload', choices=['minddrive', 'simlingo'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--trace', action='store_true')
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'three_channel.py').write_text(Path(__file__).read_text())
    model, prepare, predict, native_input, native_predict, reset, enable, disable = setup(args)
    # Native references before applying the eval-only GridMask no-op.
    references, input_refs = [], []
    reset()
    with torch.inference_mode():
        for i in range(args.frames):
            item = native_input(i)
            input_refs.append(tree(item, lambda x: x.cpu().clone()))
            result = native_predict(item)
            references.append(tree(result, lambda x: x.cpu().clone()))
            print('NATIVE', i, flush=True)
    final_state = state(model) if args.workload == 'minddrive' else None
    enable()
    timings, checks = [], []
    if args.trace:
        torch.cuda.cudart().cudaProfilerStart()
    for repeat in range(args.repeats):
        modes = ['serial', 'cpu_gpu', 'three_channel']
        modes = modes[repeat % 3:]+modes[:repeat % 3]
        if args.trace:
            modes = ['serial', 'three_channel']
        for period in [0, 50]:
            for mode in modes:
                reset()
                with torch.cuda.nvtx.range('RUN|%s|%d' % (mode, period)):
                    result, inputs, actual = replay(args, prepare, predict, reset, mode, period)
                result['repeat'] = repeat
                # Comparisons and history snapshots occur after timing.
                run_checks = [dict(index=i, input=summary_check(input_refs[i], inputs[i]),
                                   output=summary_check(references[i], actual[i])) for i in range(args.frames)]
                history = summary_check(final_state, state(model)) if final_state is not None else None
                check = dict(mode=mode, period_ms=period, repeat=repeat, frames=run_checks, history=history)
                checks.append(check)
                timings.append(result)
                save(args.out/'timing.json', timings)
                save(args.out/'checks.json', checks)
                good = all(c['input']['exact'] and c['output']['exact'] and c['output']['finite'] for c in run_checks)
                if history is not None:
                    good = good and history['exact']
                print('RUN', repeat, period, mode, round(result['total_ms'], 3), 'checks', good, flush=True)
                assert good, check
                del inputs, actual
    if args.trace:
        torch.cuda.cudart().cudaProfilerStop()
    save(args.out/'validation.json', dict(passed=True, runs=len(timings), frames=sum(len(r['rows']) for r in timings)))
    disable()
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
