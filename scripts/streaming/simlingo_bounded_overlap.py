"""Cached-language SimLingo: next vision progresses only inside declared windows."""
from pathlib import Path
import random
import time

import torch
from experiment_utils import clone, compare, save
from bounded_vision import SegmentQueue, WindowWorker, streams, synthetic
import simlingo_fixed_modules as fixed


def run(model, examples, bank, greedy, encoder, extract, pixels, vp, stream, refs, out, repeats, cap, trace=False):
    full, side, owner, resource = streams(cap)
    save(out/'bounded_resource.json', resource)
    save(out/'bounded_synthetic.json', synthetic(full, side))
    for name in ['simlingo_bounded_overlap.py', 'bounded_vision.py']:
        (out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    encoder.extract_feature = extract
    vision = fixed.VisionGraphs(encoder, pixels, full)
    restricted = fixed.VisionGraphs(encoder, pixels, side) if cap else vision
    graphs = [part['graph'] for part in restricted.parts]
    def queue():
        continuation = ([p['graph'] for p in vision.parts], vision.input,
                        [p['output'] for p in vision.parts]) if cap else None
        return SegmentQueue(graphs, restricted.input, vision.parts[-1]['output'], full, side,
                            continuation, [p['output'] for p in restricted.parts])
    cases = ['serial_full', 'serial_segments', 'window_decode', 'window_language']
    worker = WindowWorker()

    def trial(case, period):
        pending = None; rows = []; outputs = []
        worker.close(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        with torch.cuda.stream(stream):
            anchor = torch.cuda.Event(enable_timing=True); anchor.record(); anchor.synchronize()
            origin = time.perf_counter()
            def generated(*args, **kwargs):
                bank.reset(); value = greedy(*args, **kwargs); bank.generation = False
                return value
            model.language_model.greedy_sample = generated
            for i, ex in enumerate(examples):
                delay = i*period/1000-(time.perf_counter()-origin)
                if delay > 0: time.sleep(delay)
                transfer_bytes = 0
                if case=='serial_full':
                    vs, ve = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    vs.record(); pixels.copy_(ex.camera_images.reshape(pixels.shape)); vp['graph'].replay(); ve.record()
                    current = vp['output'].clone()
                else:
                    if pending is None: pending = queue()
                    vs, ve = pending.finish(ex.camera_images)
                    transfer_bytes = pending.copy_bytes
                    stream.wait_event(ve)
                    current = pending.output.clone()
                consumed = torch.cuda.Event(); consumed.record()
                encoder.extract_feature = lambda x: current
                pending = None
                phases = []
                def offered(embeddings, *args, **kwargs):
                    nonlocal pending
                    phase = 'action' if not bank.generation else ('prefill' if bank.seen==0 else 'decode')
                    allowed = bank.generation and (case=='window_language' or (case=='window_decode' and bank.seen>0))
                    ready = i+1<len(examples) and (time.perf_counter()-origin)*1000 >= (i+1)*period
                    if allowed and ready and pending is None:
                        pending = queue()
                        worker.open(pending, examples[i+1].camera_images, consumed)
                    s,e = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    s.record()
                    if phase=='action': worker.close(drain=True)
                    with torch.cuda.nvtx.range('PHASE|'+phase+'|'+str(i)): value = bank(embeddings, *args, **kwargs)
                    e.record(); phases.append((phase,s,e))
                    return value
                model.language_model.forward = offered
                ls, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                ls.record(); value = model(ex); end.record(); end.synchronize(); worker.close()
                early = 0 if pending is None else pending.done
                rows.append(dict(index=i, service_ms=vs.elapsed_time(end), language_ms=ls.elapsed_time(end),
                    gpu_end_ms=anchor.elapsed_time(end), response_ms=(time.perf_counter()-origin)*1000-i*period,
                    transfer_bytes=transfer_bytes, early_segments=early, skipped=0 if pending is None else pending.skipped,
                    phase_ms=[dict(phase=p,ms=s.elapsed_time(e)) for p,s,e in phases]))
                outputs.append(clone(value,'cpu'))
            torch.cuda.synchronize()
        checks = [compare(x,y) for x,y in zip(refs, outputs)]
        assert all(c['exact'] and c['finite'] for c in checks), (case, checks)
        return dict(case=case, period_ms=period, frames=rows, gpu_span_ms=rows[-1]['gpu_end_ms'],
                    checks=checks, peak_allocated=torch.cuda.max_memory_allocated())
    try:
        for case in cases: trial(case, 0)
        rows = []; rng = random.Random(1927)
        for rep in range(repeats):
            for period in [0,50]:
                order = list(cases); rng.shuffle(order)
                for case in order:
                    row = trial(case,period); row['repeat'] = rep; rows.append(row)
                save(out/'bounded_timings.json',rows)
            print('BOUNDED_SIM',cap,rep,[(r['case'],round(r['gpu_span_ms'],2)) for r in rows[-4:]],flush=True)
        if trace:
            torch.cuda.cudart().cudaProfilerStart()
            for case in cases:
                with torch.cuda.nvtx.range('CAMPAIGN|'+case): trial(case,0)
            torch.cuda.cudart().cudaProfilerStop()
    finally:
        worker.stop(); encoder.extract_feature = extract
    save(out/'bounded_complete.json',dict(cap=cap,frames=len(examples),streams=len(rows),
        scope='GPU-ready own-serial exact; one outstanding next-vision segment; separate full-capture continuation with boundary copy; worker stop/drain before action; worker dispatch and waits included'))
