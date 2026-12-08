"""Finite MindDrive CPU/H2D/vision/tail FIFO experiment; temporal tail stays ordered."""
import argparse
import inspect
from pathlib import Path
import queue
import random
import threading
import time

import torch
from experiment_utils import clone, describe, save, sha256, state
from three_channel import setup, tree, summary_check


class Vision:
    def __init__(self, extract, sample, graph):
        self.stream = torch.cuda.Stream()
        self.extract, self.graph = extract, None
        self.shape = sample.shape
        self.input = sample.clone()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            # extract_img_feat squeezes its argument in place: supply a fresh view.
            for _ in range(2):
                self.output = extract(self.input.view(self.shape))
        self.stream.synchronize()
        if graph:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.output = extract(self.input.view(self.shape))
        self.stream.synchronize()

    def launch(self, sample, consumed=None, early=False):
        with torch.cuda.stream(self.stream):
            if consumed is not None:
                self.stream.wait_event(consumed)
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            self.input.copy_(sample.reshape(self.shape))
            if self.graph is None:
                self.output = self.extract(self.input.view(self.shape))
            else:
                self.graph.replay()
            end.record()
        return begin, end

    def finish_pending(self):
        pass


def synthetic():
    """Check event-protected static-buffer reuse before any model measurements."""
    a, b = torch.cuda.current_stream(), torch.cuda.Stream()
    x = torch.zeros(32, device='cuda')
    g = torch.cuda.CUDAGraph()
    b.wait_stream(a)
    with torch.cuda.graph(g, stream=b):
        y = x * 2
    with torch.cuda.stream(b):
        x.fill_(3)
        g.replay()
    a.wait_stream(b)
    held = y.clone()
    consumed = torch.cuda.Event()
    consumed.record(a)
    with torch.cuda.stream(b):
        b.wait_event(consumed)
        x.fill_(7)
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(held, torch.full_like(held, 6))
    assert torch.equal(y, torch.full_like(y, 14))
    return dict(static_buffer_reuse=True)


def replay(args, model, prepare, predict, reset, vision, refs, mode, period, copy_stream):
    count = args.frames
    serial = mode == 'serial'
    rows = [dict(index=i, release_ms=i*period) for i in range(count)]
    host, inputs, outputs = [[None]*count for _ in range(3)]
    events = [dict() for _ in rows]
    uploaded = [threading.Event() for _ in rows]
    slots, stop, go = threading.Semaphore(args.slots), threading.Event(), threading.Event()
    cpu_ready, copy_ready = threading.Event(), threading.Event()
    cpu_queue, errors = queue.Queue(2), []
    main = torch.cuda.current_stream()
    origin = 0

    def now():
        return (time.perf_counter()-origin)*1000

    def cpu(i):
        delay = rows[i]['release_ms']-now()
        if delay > 0:
            time.sleep(delay/1000)
        rows[i]['cpu_start_ms'] = now()
        with torch.cuda.nvtx.range('CPU|%d' % i):
            item = prepare(i)
            rows[i]['prepare_end_ms'] = now()
            sizes = []
            def pin(x):
                assert x.device.type == 'cpu'
                sizes.append(x.numel()*x.element_size())
                return x.pin_memory()
            host[i] = tree(item, pin)
        rows[i]['h2d_bytes'] = sum(sizes)
        rows[i]['cpu_end_ms'] = now()

    def upload(i):
        with torch.cuda.stream(copy_stream), torch.cuda.nvtx.range('H2D|%d' % i):
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            inputs[i] = tree(host[i], lambda x: x.to('cuda', non_blocking=True))
            end.record()
        end.synchronize()
        events[i]['h2d'] = (begin, end)
        rows[i]['h2d_ready_ms'] = now()
        uploaded[i].set()

    def cpu_worker():
        try:
            with torch.inference_mode():
                warm = tree(prepare(0), lambda x: x.pin_memory())
                del warm
                cpu_ready.set()
                go.wait()
                for i in range(count):
                    while not slots.acquire(timeout=.05):
                        if stop.is_set():
                            return
                    if stop.is_set():
                        return
                    cpu(i)
                    cpu_queue.put(i)
        except BaseException as exc:
            errors.append(exc)
            cpu_ready.set()
            stop.set()

    def copy_worker():
        try:
            with torch.inference_mode():
                with torch.cuda.stream(copy_stream):
                    warm = torch.zeros(1, pin_memory=True).to('cuda', non_blocking=True)
                    copy_stream.synchronize()
                    del warm
                copy_ready.set()
                go.wait()
                for _ in rows:
                    while True:
                        if stop.is_set():
                            return
                        try:
                            i = cpu_queue.get(timeout=.05)
                            break
                        except queue.Empty:
                            pass
                    upload(i)
        except BaseException as exc:
            errors.append(exc)
            copy_ready.set()
            stop.set()

    threads = []
    if not serial:
        threads = [threading.Thread(target=cpu_worker), threading.Thread(target=copy_worker)]
        for thread in threads:
            thread.start()
        cpu_ready.wait()
        copy_ready.wait()
    else:
        warm = tree(prepare(0), lambda x: x.pin_memory())
        del warm
    reset()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    memory_start = torch.cuda.memory_allocated()
    original_extract = model.extract_feat
    expert_names = ['inference_action_distribution', 'inference_waypoints']
    expert_methods = [getattr(model.lm_head, name) for name in expert_names]
    pending = None
    anchor = torch.cuda.Event(enable_timing=True)
    anchor.record()
    anchor.synchronize()
    origin = time.perf_counter()
    go.set()
    try:
        for i in range(count):
            if serial:
                cpu(i)
                upload(i)
            while not uploaded[i].wait(.05):
                if errors:
                    raise errors[0]
            rows[i]['dispatch_ms'] = now()
            vision.finish_pending()
            if pending is None:
                with torch.cuda.nvtx.range('VISION|%d' % i):
                    pending = vision.launch(inputs[i]['img'][0])
            events[i]['vision'] = pending
            main.wait_event(pending[1])
            current = vision.output.clone()
            consumed = torch.cuda.Event()
            consumed.record()
            model.extract_feat = lambda img: current
            pending = None

            def launch_next(gate):
                nonlocal pending
                if mode != gate or pending is not None or i+1 == count:
                    return
                rows[i]['gate_ms'] = now()
                rows[i]['next_ready_at_gate'] = uploaded[i+1].is_set()
                if uploaded[i+1].is_set():
                    with torch.cuda.nvtx.range('VISION|%d' % (i+1)):
                        pending = vision.launch(inputs[i+1]['img'][0], consumed, early=True)

            def wrap(method, gate):
                def call(*a, **kw):
                    launch_next(gate)
                    first, last = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    first.record()
                    with torch.cuda.nvtx.range('%s|%d' % (gate.upper(), i)):
                        result = method(*a, **kw)
                    last.record()
                    events[i][gate] = (first, last)
                    return result
                return call

            for name, method, gate in zip(expert_names, expert_methods, ['decision', 'action']):
                setattr(model.lm_head, name, wrap(method, gate))
            # Native position_embeding synchronizes its inverse before this head.
            # Checking at host submission of tail is too early: vision is still running.
            handle = model.map_head.register_forward_pre_hook(lambda module, args: launch_next('tail'))
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            try:
                with torch.cuda.nvtx.range('TAIL|%d' % i):
                    value = predict(inputs[i])
            finally:
                handle.remove()
            end.record()
            end.synchronize()
            outputs[i] = clone(value, 'cpu')
            events[i]['tail'] = (begin, end)
            rows[i]['complete_ms'] = now()
            del value, current
            inputs[i] = None
            slots.release()
            rows[i]['allocated_after_frame'] = torch.cuda.memory_allocated()
            rows[i]['reserved_after_frame'] = torch.cuda.memory_reserved()
        elapsed = now()
        torch.cuda.synchronize()
        memory = dict(start=memory_start, end=torch.cuda.memory_allocated(),
                      peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.memory_reserved())
    finally:
        stop.set()
        go.set()
        for thread in threads:
            thread.join()
        model.extract_feat = original_extract
        for name, method in zip(expert_names, expert_methods):
            setattr(model.lm_head, name, method)
    checks = [dict(input=summary_check(refs['inputs'][i], host[i]),
                   output=summary_check(refs['outputs'][i], outputs[i])) for i in range(count)]
    state_check = summary_check(refs['state'], clone(state(model), 'cpu'))
    for row, es in zip(rows, events):
        row.update({k+'_gpu_ms': a.elapsed_time(b) for k, (a, b) in es.items()})
        row['gpu_intervals_ms'] = {k: [anchor.elapsed_time(a), anchor.elapsed_time(b)] for k, (a, b) in es.items()}
        row['latency_ms'] = row['complete_ms']-row['release_ms']
        row['cpu_to_complete_ms'] = row['complete_ms']-row['cpu_start_ms']
    passed = state_check['exact'] and all(c[k]['exact'] for c in checks for k in c)
    return dict(mode=mode, period_ms=period, elapsed_ms=elapsed, rows=rows, memory=memory,
                checks=checks, state_check=state_check, passed=passed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--ann', type=Path, default=Path('/opt/MindDrive/data/infos/b2d_infos_val_smoke8.pkl'))
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--slots', type=int, default=3)
    p.add_argument('--repeats', type=int, default=7)
    p.add_argument('--periods', type=float, nargs='+', default=[0, 50, 600])
    p.add_argument('--modes', nargs='+', default=['serial', 'pipe', 'tail', 'decision', 'action'])
    p.add_argument('--eager-vision', action='store_true')
    p.add_argument('--segment-blocks', type=int, default=0)
    p.add_argument('--trace', action='store_true')
    p.add_argument('--confirm')
    args = p.parse_args()
    args.ann = str(args.ann)
    args.workload = 'minddrive'
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out/'synthetic.json', synthetic())
    model, prepare, predict, _, native_predict, reset, enable, disable = setup(args)
    save(args.out/'source.json', dict(sha256=sha256(Path(__file__))))
    (args.out/'minddrive_cross_frame.py').write_text(Path(__file__).read_text())
    import three_channel
    (args.out/'three_channel.py').write_text(Path(three_channel.__file__).read_text())
    sources = {}
    for label, module in dict(detector=model, backbone=model.img_backbone, neck=getattr(model, 'img_neck', None),
                              map=model.map_head, objects=model.pts_bbox_head,
                              language=model.lm_head.base_model.model).items():
        if module is None:
            continue
        path = Path(inspect.getfile(type(module)))
        sources[label] = dict(path=str(path), sha256=sha256(path))
        (args.out/(label+'_source.py')).write_text(path.read_text())
    save(args.out/'model_sources.json', sources)
    with torch.inference_mode():
        reset()
        refs = dict(inputs=[], outputs=[])
        for i in range(args.frames):
            item = prepare(i)
            refs['inputs'].append(clone(item, 'cpu'))
            refs['outputs'].append(clone(native_predict(item), 'cpu'))
        refs['state'] = clone(state(model), 'cpu')
        enable()
        sample = refs['inputs'][0]['img'][0].cuda()
        if args.segment_blocks:
            import minddrive_segmented_vision as segmented
            vision = segmented.SegmentedVision(model, sample, args.segment_blocks)
            (args.out/'minddrive_segmented_vision.py').write_text(Path(segmented.__file__).read_text())
        else:
            vision = Vision(model.extract_feat, sample, not args.eager_vision)
        save(args.out/'shapes.json', dict(vision_input=describe(sample), vision_output=describe(vision.output),
             planning_output=describe(refs['outputs'][0]), history=describe(refs['state'])))
        del sample
        copy_stream = torch.cuda.Stream()
        default_stream = torch.cuda.current_stream()
        high_stream = torch.cuda.Stream(priority=-1)
        def execute(mode, period):
            high = mode.endswith('_high')
            base_mode = mode[:-5] if high else mode
            if '_chunk' in base_mode:
                base_mode, count = base_mode.split('_chunk')
                assert args.segment_blocks
                vision.limit = int(count)
            else:
                vision.limit = None
            assert base_mode in ['serial', 'pipe', 'tail', 'decision', 'action']
            with torch.cuda.stream(high_stream if high else default_stream):
                row = replay(args, model, prepare, predict, reset, vision, refs, base_mode, period, copy_stream)
            row['mode'] = mode
            return row
        warmups = []
        for mode in dict.fromkeys(args.modes + ([args.confirm] if args.confirm else [])):
            row = execute(mode, 0)
            warmups.append(row)
            save(args.out/'warmups.json', warmups)
            assert row['passed'], row
        print('warmup and correctness PASS', flush=True)
        rows = []
        rng = random.Random(1741)
        if args.trace:
            torch.cuda.cudart().cudaProfilerStart()
        for rep in range(args.repeats):
            cases = [(period, mode) for period in args.periods for mode in args.modes]
            rng.shuffle(cases)
            if args.confirm:
                periods = list(args.periods)
                rng.shuffle(periods)
                cases = [(period, mode) for period in periods for mode in ['pipe', args.confirm, 'pipe']]
            for index, (period, mode) in enumerate(cases):
                with torch.cuda.nvtx.range('CAMPAIGN|%s|%s|%d' % (mode, period, rep)):
                    row = execute(mode, period)
                row.update(repetition=rep, order=index)
                rows.append(row)
                save(args.out/'results.json', rows)
                print(dict(rep=rep, mode=mode, period=period, elapsed_ms=round(row['elapsed_ms'], 2),
                           passed=row['passed'], memory=row['memory']), flush=True)
                assert row['passed'], (mode, row['state_check'], row['checks'])
        if args.trace:
            torch.cuda.cudart().cudaProfilerStop()
        disable()
    print('PASS %d streams / %d outputs and final temporal states' % (len(rows), len(rows)*args.frames), flush=True)


if __name__ == '__main__':
    main()
