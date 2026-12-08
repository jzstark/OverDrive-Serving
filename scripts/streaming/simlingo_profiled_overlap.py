"""Cached-language SimLingo: next vision progresses only inside declared windows."""
from pathlib import Path
import random
import time
import statistics
from types import SimpleNamespace

import torch
from experiment_utils import clone, compare, save
from bounded_vision import streams, synthetic
from profiled_vision import ProfiledQueue, ProfiledWorker, profile, prefix_count, synthetic_prefix
import simlingo_fixed_modules as fixed


def run(model, examples, bank, greedy, encoder, extract, pixels, vp, stream, refs, out, repeats, cap, trace=False):
    full, side, owner, resource = streams(cap)
    save(out/'bounded_resource.json', resource)
    save(out/'bounded_synthetic.json', synthetic(full, side))
    save(out/'prefix_synthetic.json', synthetic_prefix(full, side))
    for name in ['simlingo_profiled_overlap.py', 'profiled_vision.py', 'bounded_vision.py']:
        (out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    encoder.extract_feature = extract
    vision = fixed.VisionGraphs(encoder, pixels, full)
    restricted = fixed.VisionGraphs(encoder, pixels, side) if cap else vision
    graphs = [part['graph'] for part in restricted.parts]
    def queue():
        continuation = ([p['graph'] for p in vision.parts], vision.input,
                        [p['output'] for p in vision.parts]) if cap else None
        return ProfiledQueue(graphs, restricted.input, vision.parts[-1]['output'], full, side,
                            continuation, [p['output'] for p in restricted.parts])
    cases = ['serial_full', 'serial_segments', 'window_language', 'prefix_language']
    worker = ProfiledWorker()
    def bank_view(v):
        return SimpleNamespace(graphs=[p['graph'] for p in v.parts],stream=v.stream,input=v.input,shape=v.input.shape)
    restricted_profile=profile(bank_view(restricted),pixels)
    full_profile=profile(bank_view(vision),pixels)
    count=0

    def trial(case, period):
        pending = None; rows = []; outputs = []; queues = []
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
                phases = []; boundary = []
                def offered(embeddings, *args, **kwargs):
                    nonlocal pending
                    phase = 'action' if not bank.generation else ('prefill' if bank.seen==0 else 'decode')
                    allowed = bank.generation and case in ['window_language','prefix_language']
                    ready = i+1<len(examples) and (time.perf_counter()-origin)*1000 >= (i+1)*period
                    if allowed and ready and pending is None:
                        pending = queue()
                        if case=='prefix_language': pending.prefix(examples[i+1].camera_images,consumed,count)
                        else: worker.open(pending, examples[i+1].camera_images, consumed)
                    s,e = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    s.record()
                    if phase=='action':
                        boundary.append(s)
                        if case=='prefix_language':
                            if pending is not None and pending.last is not None: stream.wait_event(pending.last)
                        else: worker.close(drain=True)
                    with torch.cuda.nvtx.range('PHASE|'+phase+'|'+str(i)): value = bank(embeddings, *args, **kwargs)
                    e.record(); phases.append((phase,s,e))
                    return value
                model.language_model.forward = offered
                ls, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                ls.record(); value = model(ex); end.record(); end.synchronize(); worker.close()
                early = 0 if pending is None else pending.done
                if pending is not None: queues.append((i,pending,boundary[0]))
                rows.append(dict(index=i, service_ms=vs.elapsed_time(end), language_ms=ls.elapsed_time(end), tail_ms=ls.elapsed_time(end),
                    gpu_end_ms=anchor.elapsed_time(end), response_ms=(time.perf_counter()-origin)*1000-i*period,
                    transfer_bytes=transfer_bytes, early_segments=early, skipped=0 if pending is None else pending.skipped,
                    phase_ms=[dict(phase=p,ms=s.elapsed_time(e)) for p,s,e in phases]))
                outputs.append(clone(value,'cpu'))
            torch.cuda.synchronize()
        for i,q,cutoff in queues: rows[i]['next_vision']=q.diagnostics(anchor,origin,cutoff)
        checks = [compare(x,y) for x,y in zip(refs, outputs)]
        assert all(c['exact'] and c['finite'] for c in checks), (case, checks)
        return dict(case=case, period_ms=period, frames=rows, gpu_span_ms=rows[-1]['gpu_end_ms'],
                    checks=checks, history={'exact':True,'applicable':False}, peak_allocated=torch.cuda.max_memory_allocated())
    try:
        calibration=trial('serial_full',0)
        window=statistics.median(sum(p['ms'] for p in r['phase_ms'] if p['phase']!='action') for r in calibration['frames'])
        count=prefix_count(restricted_profile['median_ms'],window)
        save(out/'prefix_profile.json',dict(restricted=restricted_profile,full=full_profile,windows_ms={'prefix_language':window},counts={'prefix_language':count},budget_fraction=.95))
        print('PREFIX_COUNT',count,window,flush=True)
        for case in cases: trial(case, 0)
        rows = []; rng = random.Random(1927)
        for rep in range(repeats):
            for period in [0,50]:
                order = list(cases); rng.shuffle(order)
                for case in order:
                    row = trial(case,period); row['repeat'] = rep; rows.append(row)
                save(out/'profiled_timings.json',rows)
            print('PROFILED_SIM',cap,rep,[(r['case'],round(r['gpu_span_ms'],2)) for r in rows[-4:]],flush=True)
        if trace:
            torch.cuda.cudart().cudaProfilerStart()
            for case in cases:
                with torch.cuda.nvtx.range('CAMPAIGN|'+case): trial(case,0)
            torch.cuda.cudart().cudaProfilerStop()
    finally:
        worker.stop(); encoder.extract_feature = extract
    save(out/'profiled_complete.json',dict(cap=cap,frames=len(examples),streams=len(rows),
        scope='GPU-ready own-serial exact; profiled finite prefix versus worker-fed language window; drain before action; separate full continuation'))
