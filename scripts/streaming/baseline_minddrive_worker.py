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
    p.add_argument('--variant',choices=['native_serial','optimized_serial','optimized_pipe'],required=True)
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
    registration = freeze_token_registration(pipeline.transforms) if a.variant!='native_serial' else None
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
    # Use the same split implementation as the prior period matrix, with current half/compile tools.
    from baseline_preparation import prepared_inputs
    from flashdrive_phase_stream import coverage
    transform=image_pipeline(6)
    if a.variant!='native_serial':
        backbone=model.img_backbone.half()
        delegate=torch.compile(backbone.forward,mode='reduce-overhead')
        def compiled_forward(x):
            with torch.autocast('cuda',dtype=torch.float16):value=delegate(x.half())
            return type(value)(v.float() for v in value) if isinstance(value,(tuple,list)) else value.float()
        backbone.forward=compiled_forward
    def native_call(i):
        observer.stamps=dict(start=clock.now_ns())
        control=agent.run_step(copy.deepcopy(raw[i]),timestamps[i])
        return dict(output=clone(outputs(observer.result),'cpu'),control=[control.steer,control.throttle,control.brake])
    with torch.no_grad():
        for _ in range(2):
            state=reset()
            for i in range(0,16,2):
                if a.variant=='native_serial':native_call(i)
                else:finish(image_work(prepare(state,i),transform))
    indices=list(range(0,a.frames,2));period=100000000
    rows=[];values=[];preps=[];state=reset();origin=clock.now_ns()+50000000
    if a.variant=='native_serial':
        with torch.no_grad():
            for j,i in enumerate(indices):
                delay=(origin+j*period-clock.now_ns())/1e9
                if delay>0:time.sleep(delay)
                begin=clock.now_ns();value=native_call(i);done=clock.now_ns()
                rows.append(dict(index=i,source_ns=j*period,model_start_ns=begin-origin,
                    publish_ns=done-origin,service_ns=done-begin,generated=True))
                values.append(value)
        observed_final=final(agent)
    else:
        def prepare_full(i):return image_work(prepare(state,i),transform)
        feed=prepared_inputs(indices,period,origin,prepare_full,a.variant=='optimized_pipe',preps,torch.no_grad)
        try:
            with torch.no_grad():
                for item,prep,_ in feed:
                    begin=clock.now_ns();value,_=finish(item);done=clock.now_ns()
                    rows.append(dict(**prep,model_start_ns=begin-origin,publish_ns=done-origin,
                        service_ns=done-begin,generated=True));values.append(value)
        finally:feed.close()
        observed_final=final(state)
    save(a.out/'stream.json',dict(rows=rows,outputs=values,preparations=preps))
    # Replay the full original run_step under the SAME implementation's arithmetic.
    # Optimized replay retains camera rewrite and token/half/compile but has no phase scheduling.
    if a.variant!='native_serial':
        original=pipeline.transforms[0]
        wrapper=object.__new__(ImagePreparationRewrite);wrapper.original=original
        wrapper.pool=ThreadPoolExecutor(max_workers=6);pools.append(wrapper.pool)
        pipeline.transforms[0]=wrapper
    reset();checks=[]
    with torch.no_grad():
        for i,value in zip(indices,values):
            ref=native_call(i)
            checks.append(dict(index=i,comparison=check(value,ref),fingerprint_exact=fingerprint(value)==fingerprint(ref)))
    final_check=check(observed_final,final(agent))
    final_exact=fingerprint(observed_final)==fingerprint(final(agent))
    passed=all(c['comparison']['exact'] and c['fingerprint_exact'] for c in checks) and final_check['exact'] and final_exact
    save(a.out/'replay.json',dict(checks=checks,final=final_check,final_fingerprint_exact=final_exact))
    result=dict(variant=a.variant,count=len(indices),period_ms=100,qualified=passed,
        drain_ms=rows[-1]['publish_ns']/1e6,
        budgets={str(b):coverage(rows,period,len(indices),b*1000000) for b in (250,400,500,1000)},
        scope='Recorded six-camera raw input through planned trajectory and control; all offered frames processed',
        torch_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
        registration=registration,wall_ns=clock.now_ns()-started)
    save(a.out/'result.json',result)
    for pool in pools:pool.shutdown(wait=True)
    print('MINDDRIVE_COMPLETE',json.dumps(result),flush=True)
    assert passed,'same implementation whole-agent replay differs; stop B2 MindDrive'

if __name__=='__main__':main()
