"""Matched 20/10 Hz raw-sensor replay, private S1 development experiment."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import MethodType

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'harness/sdk'))
from avh_sdk import clock
from harness.core.avh.streaming.age import age_coverage
from experiment_utils import clone, outputs, save, sha256
from minddrive_deployment_baseline import full_state
from minddrive_state_capture import execution_context, restore_rng, weights_digest
from minddrive_service_pair import Observer, check, calibration
from minddrive_period_runtime import split_agent, ImageQueue, AGENT_SHA
from adapters.minddrive.execution import freeze_token_registration
from adapters.minddrive.image_execution import ImagePreparationRewrite
from adapters.minddrive.replay_l2 import _build_released_agent_model


def cache_choices(root):
    return {str(f.relative_to(root)): {k:v for k,v in json.loads(f.read_text()).items()
            if k not in ('time_taken_ms', 'configs_hash', 'found_by_coordesc')}
            for f in root.rglob('*.best_config')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', type=int, default=200)
    p.add_argument('--seed', type=int, default=2701)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--locked-repeats', type=int, default=0)
    p.add_argument('--cache-seed', type=Path)
    p.add_argument('--settings-file', type=Path)
    p.add_argument('--torch-threads', type=int, default=24)
    p.add_argument('--interop-threads', type=int, default=24)
    p.add_argument('--opencv-threads', type=int)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    assert a.locked_repeats >= 0
    costs = {}
    started = clock.now_ns()
    save(a.out/'calibration.json', calibration())
    rawdir, modeldir = a.capture/'raw_capture', a.capture/'model_capture'
    index = json.loads((rawdir/'index.json').read_text())
    assert 8 <= a.frames <= len(index['frames']) and a.frames % 2 == 0
    assert sha256(rawdir/'initial.pt') == index['initial_sha256']
    initial = torch.load(rawdir/'initial.pt', weights_only=False)
    first = torch.load(rawdir/index['frames'][0]['path'], weights_only=False)
    rng = {k: first['rng'][k] for k in ('rng', 'numpy_rng', 'python_rng')}
    del first
    raw = []
    for row in index['frames'][:a.frames]:
        assert sha256(rawdir/row['path']) == row['sha256']
        frame = torch.load(rawdir/row['path'], weights_only=False)
        raw.append(frame['input_data'])
    del frame
    ticks = [json.loads(s) for s in (a.capture/'ticks.jsonl').read_text().splitlines()][:a.frames]
    timestamps = [r['simulation_time_s'] for r in ticks]
    assert np.allclose(np.diff(timestamps), .05, rtol=0, atol=1e-8)
    ref = torch.load(modeldir/'000.pt', map_location='cpu', weights_only=False)
    context = ref['context']
    assert a.torch_threads > 0 and a.interop_threads > 0
    assert a.opencv_threads is None or a.opencv_threads > 0
    torch.set_num_threads(a.torch_threads); torch.set_num_interop_threads(a.interop_threads)
    cv2.setNumThreads(initial['opencv_threads'] if a.opencv_threads is None else a.opencv_threads)
    torch.backends.cuda.matmul.allow_tf32 = context['identity']['matmul_tf32']
    torch.backends.cudnn.allow_tf32 = context['identity']['cudnn_tf32']
    torch.backends.cudnn.benchmark = context['cudnn_benchmark']
    torch.backends.cudnn.deterministic = context['cudnn_deterministic']
    torch.use_deterministic_algorithms(context['deterministic_algorithms'])
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    os.chdir('/opt/MindDrive')
    from mmcv import Config
    from mmcv.datasets.pipelines import Compose
    from team_code import minddrive_b2d_agent as upstream
    from minddrive_cpu_path_probe import fingerprint
    upstream.SAVE_PATH = None
    config = '/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py'
    load_start = clock.now_ns()
    model = _build_released_agent_model(config, '/opt/MindDrive/ckpts/minddrive_rltrain.pth')
    costs['model_load_ns'] = clock.now_ns()-load_start
    model.save_path = str(a.out/'native_text')+'/'
    assert weights_digest(model) == json.loads((modeldir/'weights.json').read_text())
    base_state = clone(full_state(model))
    pipeline = Compose(Config.fromfile(config).inference_only_pipeline)
    assert [type(t).__name__ for t in pipeline.transforms[:4]] == [
        'ResizeCropFlipRotImage', 'ResizeMultiview3D', 'NormalizeMultiviewImage', 'PadMultiViewImage']
    assert not pipeline.transforms[0].training
    resize = pipeline.transforms[1]
    assert len(resize.img_scale) == 1 and resize.ratio_range is None
    registration = freeze_token_registration(pipeline.transforms)
    observer = Observer(upstream, model, torch.cuda.synchronize)
    state_tick, state_prepare, image_shapes, model_finish = split_agent(upstream)
    agent = object.__new__(upstream.MinddriveAgent)
    agent.initialized, agent.model, agent.inference_only_pipeline = True, model, pipeline
    agent.get_metric_info = observer.ready

    def reset_agent(target):
        for key, value in initial.items():
            if key not in ('planner', 'opencv_threads'): setattr(target, key, copy.deepcopy(value))
        r = initial['planner']
        target._route_planner = upstream.RoutePlanner(r['min_distance'], r['max_distance'],
                                                      lat_ref=r['lat_ref'], lon_ref=r['lon_ref'])
        target._route_planner.route = copy.deepcopy(r['route'])
        target.metric_info = {}

    def reset():
        # Restore includes deleting fields first materialised during inference.
        for name, head in [('map', model.map_head), ('object', model.pts_bbox_head), ('model', model)]:
            for key in list(vars(head)):
                tracked = ('memory' in key or key in ('sample_time', 'his_state_counter')) if name != 'model' else key == 'planning_memory'
                if tracked and key not in base_state[name]: delattr(head, key)
            for key, value in base_state[name].items(): setattr(head, key, clone(value))
        restore_rng(rng)
        reset_agent(agent)
        state = object.__new__(upstream.MinddriveAgent)
        state.initialized = True
        reset_agent(state)
        state.tick = MethodType(state_tick, state)
        return state

    pools = []
    def image_pipeline(threads):
        transforms = copy.deepcopy(pipeline.transforms[:4])
        wrapper = object.__new__(ImagePreparationRewrite)
        wrapper.original = transforms[0]
        wrapper.pool = ThreadPoolExecutor(max_workers=threads)
        pools.append(wrapper.pool)
        transforms[0] = wrapper
        return Compose(transforms)

    def image_work(item, transform):
        begin = clock.now_ns()
        payload = dict(item['payload'])
        results = copy.deepcopy({k:v for k,v in payload['results'].items() if k != 'img'})
        images = []
        for image in payload['results']['img']:
            ok, encoded = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
            assert ok
            images.append(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
        results['img'] = images
        payload['results'] = transform(image_shapes(results))
        return dict(item, payload=payload, image_begin_ns=begin, image_done_ns=clock.now_ns())

    def prepare(state, i):
        begin = clock.now_ns()
        payload = state_prepare(state, raw[i], timestamps[i])
        return dict(id=i, payload=payload, state_begin_ns=begin, state_done_ns=clock.now_ns())

    tail = Compose(pipeline.transforms[4:])
    def finish(item):
        observer.stamps = dict(start=clock.now_ns())
        item['payload']['results'] = tail(item['payload']['results'])
        torch.compiler.cudagraph_mark_step_begin()
        control = model_finish(agent, item['payload'])
        delivered = clock.now_ns()
        value = dict(output=clone(outputs(observer.result), 'cpu'),
                     control=[control.steer, control.throttle, control.brake])
        return value, dict(observer.stamps, delivery=delivered, audit_done=clock.now_ns())

    def final(state):
        return dict(model=clone(full_state(model), 'cpu'),
                    route=[(np.asarray(pos).tolist(), command.value)
                           for pos,command in state._route_planner.route], step=state.step,
                    pid=dict(turn=list(agent.pidcontroller.turn_controller._window),
                             speed=list(agent.pidcontroller.speed_controller._window)))

    costs['input_setup_ns'] = clock.now_ns()-started-costs['model_load_ns']
    gate_start = clock.now_ns()
    # First prove the split against the original whole run_step, with continuous RNG.
    transform = image_pipeline(6)
    checks = []
    with torch.no_grad():
        reset()
        native = []
        entry = []
        observer.inspect_input = lambda args, kwargs: entry.append(fingerprint(args))
        for i in range(8):
            observer.stamps = dict(start=clock.now_ns())
            control = agent.run_step(copy.deepcopy(raw[i]), timestamps[i])
            native.append(dict(output=clone(outputs(observer.result), 'cpu'),
                               control=[control.steer, control.throttle, control.brake]))
        original_final = final(agent)
        state = reset()
        split_entry = []
        observer.inspect_input = lambda args, kwargs: split_entry.append(fingerprint(args))
        for i in range(8):
            before = clone(full_state(model), 'cpu')
            item = image_work(prepare(state, i), transform)
            unchanged = check(before, clone(full_state(model), 'cpu'))
            assert unchanged['exact'], unchanged
            value, _ = finish(item)
            row = dict(frame=i, value=check(native[i], value), input_exact=entry[i] == split_entry[i],
                       value_fingerprint_exact=fingerprint(native[i]) == fingerprint(value),
                       state_image_rng_unchanged=unchanged['exact'])
            checks.append(row)
            save(a.out/'split_checks.json', checks)
            assert row['value']['exact'] and row['input_exact'] and row['value_fingerprint_exact'], row
        end_check = check(original_final, final(state))
        end_check['fingerprint_exact'] = fingerprint(original_final) == fingerprint(final(state))
        save(a.out/'split_final.json', end_check)
        assert end_check['exact'], end_check
        assert end_check['fingerprint_exact'], end_check
        observer.inspect_input = None
    print('SPLIT_GATE 8/8 input/output/control/final/RNG exact', flush=True)

    costs['split_gate_ns'] = clock.now_ns()-gate_start
    cache_start = clock.now_ns()
    if a.cache_seed:
        cache = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
        assert not cache.exists()
        index = json.loads((a.cache_seed.parent/'cache_files.json').read_text())
        assert all(sha256(a.cache_seed/r['path']) == r['sha256'] for r in index)
        shutil.copytree(a.cache_seed, cache)
        save(a.out/'seed_cache_files.json', index)
    costs['cache_restore_ns'] = clock.now_ns()-cache_start
    build_start = clock.now_ns()
    backbone = model.img_backbone
    compiled = None
    if not a.smoke:
        build_parts = dict(cache_mode='restored' if a.cache_seed else 'empty compiler caches', calls=[])
        compiled = copy.deepcopy(backbone)
        delegate = torch.compile(compiled.forward, mode='reduce-overhead')
        def compiled_forward(x):
            with torch.autocast('cuda', dtype=torch.float16): value = delegate(x)
            return type(value)(v.float() for v in value) if isinstance(value, (tuple,list)) else value.float()
        compiled.forward = compiled_forward
        model.img_backbone = compiled
        build_parts['wrapper_setup_ns'] = clock.now_ns()-build_start
        warm_fingerprints = []
        with torch.no_grad():
            for warm_round in range(2):
                state = reset()
                for i in range(8):
                    call_start = clock.now_ns()
                    value, _ = finish(image_work(prepare(state, i), transform))
                    torch.cuda.synchronize()
                    build_parts['calls'].append(dict(round=warm_round, frame=i, wall_ns=clock.now_ns()-call_start))
                    warm_fingerprints.append(dict(round=warm_round, frame=i, output=fingerprint(value)))
                    save(a.out/'build_parts.json', build_parts)
                warm_fingerprints.append(dict(round=warm_round, final=fingerprint(final(state))))
        save(a.out/'warm_fingerprints.json', warm_fingerprints)
        from minddrive_compile_diagnostic import cache_snapshot
        save(a.out/'compiler_warm.json', cache_snapshot(dict(compiled.named_modules())))
        if a.cache_seed:
            same = cache_choices(a.cache_seed) == cache_choices(Path(os.environ['TORCHINDUCTOR_CACHE_DIR']))
            save(a.out/'cache_lock_warm.json', dict(selected_configs_equal=same))
            assert same, 'warmup changed cached kernel choices'
    costs['compile_setup_and_warmup_ns'] = clock.now_ns()-build_start
    save(a.out/'startup_costs.json', costs)
    settings = [(period, threads, workers, comp, 'arrival')
                for period in (50,100) for threads in (3,6) for workers in (1,2)
                for comp in (False,True)]
    settings += [(period,6,1,comp,'ready') for period in (50,100) for comp in (False,True)]
    if a.smoke: settings = [(50,6,2,False,'arrival'), (100,3,2,False,'ready')]
    if a.settings_file:
        assert not a.locked_repeats
        settings = json.loads(a.settings_file.read_text())
        assert settings and all(tuple(s) in [(p,6,w,c,r) for p in (50,100)
            for c in (False,True) for w,r in ((1,'arrival'),(2,'arrival'),(1,'ready'))] for s in settings)
    elif a.locked_repeats:
        settings = []
        for repeat in range(a.locked_repeats):
            block = [(period,6,workers,comp,policy) for period in (50,100)
                     for comp in (False,True) for workers,policy in ((1,'arrival'),(2,'arrival'),(1,'ready'))]
            random.Random(a.seed+repeat).shuffle(block)
            settings.extend(block)
    else:
        random.Random(a.seed).shuffle(settings)
    save(a.out/'settings.json', settings)
    summaries = []
    for number, (period, threads, workers, comp, policy) in enumerate(settings):
        switch_start = clock.now_ns()
        model.img_backbone = compiled if comp else backbone
        state = reset()
        q = ImageQueue()
        indices = list(range(0,a.frames,period//50))
        transforms = [image_pipeline(threads) for _ in range(workers)]
        rows, arrivals, preparations, values = [], [], [], []
        switch_ns = clock.now_ns()-switch_start
        stream_start = clock.now_ns()
        epoch = clock.now_ns()+200_000_000
        end = epoch+a.frames*50_000_000
        def producer():
            try:
                for i in indices:
                    delay = (epoch+i*50_000_000-clock.now_ns())/1e9
                    if delay > 0: time.sleep(delay)
                    item = prepare(state, i)
                    arrivals.append({k:v for k,v in item.items() if k!='payload'})
                    with q.cv:
                        if q.closed: continue
                        q.arrive(item)
            except BaseException as exc:
                with q.cv: q.error=exc; q.cv.notify_all()
        def worker(transform):
            try:
                with torch.no_grad():
                    while True:
                        with q.cv:
                            item = None
                            while not q.closed and item is None:
                                item = q.claim()
                                if item is None: q.cv.wait()
                            if q.closed: return
                        result = image_work(item, transform)
                        with q.cv:
                            preparations.append({k:v for k,v in result.items() if k!='payload'})
                            q.complete(result)
            except BaseException as exc:
                with q.cv: q.error=exc; q.cv.notify_all()
        producer_thread = threading.Thread(target=producer)
        worker_threads = [threading.Thread(target=worker,args=(t,)) for t in transforms]
        try:
            for t in worker_threads: t.start()
            producer_thread.start()
            with torch.no_grad():
                while clock.now_ns() < end:
                    with q.cv:
                        item = None
                        while item is None and clock.now_ns() < end:
                            if q.error: raise q.error
                            arrived = min(len(indices)-1,(clock.now_ns()-epoch)//(period*1_000_000))
                            item = q.take(policy,indices[arrived] if arrived >= 0 else -1)
                            if item is None: q.cv.wait(timeout=min(.01,max(0,(end-clock.now_ns())/1e9)))
                    if item is None: break
                    value, stamps = finish(item)
                    values.append(value)
                    rows.append(dict(frame=item['id'], source_ns=epoch+item['id']*50_000_000,
                        state_begin_ns=item['state_begin_ns'], state_done_ns=item['state_done_ns'],
                        image_begin_ns=item['image_begin_ns'], image_done_ns=item['image_done_ns'], **stamps))
        finally:
            with q.cv: q.closed=True; q.cv.notify_all()
            producer_thread.join()
            for t in worker_threads: t.join()
        if q.error: raise q.error
        stream_ns = clock.now_ns()-stream_start
        verify_start = clock.now_ns()
        observed_final = final(state)
        save(a.out/f'case_{number}_trace.json', dict(epoch_ns=epoch,end_ns=end,rows=rows,
                                                    arrivals=arrivals,preparations=preparations))
        # Reconstruct all arriving state updates, but execute exactly the selected frames.
        selected = {r['frame']:v for r,v in zip(rows,values)}
        state = reset()
        replay_checks = []
        with torch.no_grad():
            for i in indices:
                item = prepare(state,i)
                if i in selected:
                    value,_ = finish(image_work(item,transform))
                    replay_checks.append(dict(frame=i,check=check(selected[i],value),
                                              fingerprint_exact=fingerprint(selected[i])==fingerprint(value)))
        replay_final = final(state)
        final_check = check(observed_final,replay_final)
        final_check['fingerprint_exact'] = fingerprint(observed_final)==fingerprint(replay_final)
        save(a.out/f'case_{number}_replay.json',dict(outputs=replay_checks,final=final_check))
        assert all(r['check']['exact'] and r['fingerprint_exact'] for r in replay_checks)
        assert final_check['exact'] and final_check['fingerprint_exact']
        verify_ns = clock.now_ns()-verify_start
        publications = [(r['delivery'],r['source_ns'],True) for r in rows]
        coverage = {str(b):age_coverage(publications,start_ns=epoch,end_ns=end,
                    budgets=[(epoch,b*1_000_000)]) for b in (250,300,400,500,750,1000)}
        steady = {str(b):age_coverage(publications,start_ns=epoch+2_000_000_000,end_ns=end,
                  budgets=[(epoch,b*1_000_000)]) for b in (250,300,400,500,750,1000)} if a.frames>40 else {}
        summary = dict(case=number,repeat=number//12 if a.locked_repeats else None,
            cost_ns=dict(switch=switch_ns,stream=stream_ns,verification=verify_ns),period_ms=period,camera_threads=threads,workers=workers,
            compile=comp,policy=policy,outputs=len(rows),prepared=len(preparations),arrivals=len(arrivals),
            replay_exact=True,coverage=coverage,steady=steady,
            qualification='development timing only; compiled artifact has no closed-loop qualification')
        summaries.append(summary); save(a.out/'summary.json',summaries)
        print('CASE',number,period,threads,workers,comp,policy,len(rows),'REPLAY_EXACT',flush=True)
        for t in transforms:
            t.transforms[0].pool.shutdown(wait=True)
    if compiled is not None:
        save(a.out/'compiler_final.json',cache_snapshot(dict(compiled.named_modules())))
        assert json.loads((a.out/'compiler_warm.json').read_text()) == json.loads((a.out/'compiler_final.json').read_text())
        cache=Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
        if a.cache_seed:
            same = cache_choices(a.cache_seed) == cache_choices(cache)
            save(a.out/'cache_lock.json', dict(selected_configs_equal=same,seed=str(a.cache_seed)))
            assert same, 'cached kernel choices changed'
        shutil.copytree(cache,a.out/'inductor_cache')
        save(a.out/'cache_files.json',[dict(path=str(f.relative_to(cache)),sha256=sha256(f),bytes=f.stat().st_size)
                                      for f in sorted(cache.rglob('*')) if f.is_file()])
    with torch.no_grad():
        save(a.out/'identity.json',dict(context=execution_context(model),opencv_threads=cv2.getNumThreads(),
            agent_sha256=AGENT_SHA,raw_index_sha256=sha256(rawdir/'index.json'),registration=registration))
    save(a.out/'complete.json',dict(cases=len(summaries),frames=a.frames,smoke=a.smoke,seed=a.seed))
    for pool in pools: pool.shutdown(wait=True)


if __name__ == '__main__': main()
