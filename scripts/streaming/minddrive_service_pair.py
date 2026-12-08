"""Bounded raw-input replay of the deployed agent, with paired service timings."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'harness/sdk'))
from avh_sdk import clock
from experiment_utils import clone, compare, outputs, restore, save, sha256
from minddrive_deployment_baseline import full_state
from minddrive_service_capture import restore_generators
from minddrive_state_capture import execution_context, restore_rng, weights_digest
from adapters.minddrive.execution import freeze_token_registration
from adapters.minddrive.image_execution import ImagePreparationRewrite
from adapters.minddrive.replay_l2 import _build_released_agent_model

CASES = ['native', 'token_once', 'camera6', 'half', 'compile', 'threads2', 'inference']
POINTS = ['start', 'collated', 'transferred', 'wrapped', 'model_enter', 'model_done', 'control_ready']
STAGES = ['cpu', 'h2d', 'wrap', 'dispatch', 'model_sync', 'control']


def durations(stamps):
    values = [stamps[k] for k in POINTS]
    assert values == sorted(values)
    result = {key: values[i+1]-values[i] for i,key in enumerate(STAGES)}
    result['service'] = values[-1]-values[0]
    assert sum(result[k] for k in STAGES) == result['service']
    return result


def check(a, b):
    value = compare(a, b)
    return {k: v for k,v in value.items() if k != 'leaves'}


class Observer:
    def __init__(self, module, model, synchronize):
        self.stamps = {}
        self.synchronize = synchronize
        self.inspect_input = None
        self.result = None
        self.stage_probe = None
        collate, wrap, forward = module.mm_collate_to_batch_form, module.custom_wrap_fp16_model, model.forward
        def observed_collate(*args, **kwargs):
            value = collate(*args, **kwargs)
            self.stamps['collated'] = clock.now_ns()
            return value
        def observed_wrap(*args, **kwargs):
            self.stamps['transferred'] = clock.now_ns()
            value = wrap(*args, **kwargs)
            self.stamps['wrapped'] = clock.now_ns()
            return value
        def observed_forward(*args, **kwargs):
            if self.inspect_input is not None:
                self.inspect_input(args, kwargs)
            self.stamps['model_enter'] = clock.now_ns()
            if self.stage_probe:
                self.stage_probe.begin(self.stage_probe.enabled)
            value = forward(*args, **kwargs)
            if self.stage_probe:
                self.stage_probe.mark('model_end')
            self.synchronize()
            self.stamps['model_done'] = clock.now_ns()
            self.result = value
            return value
        module.mm_collate_to_batch_form = observed_collate
        module.custom_wrap_fp16_model = observed_wrap
        model.forward = observed_forward

    def ready(self):
        self.stamps['control_ready'] = clock.now_ns()
        return {}


def calibration():
    assert durations(dict(zip(POINTS, [10, 13, 15, 18, 19, 25, 27]))) == dict(
        cpu=3, h2d=2, wrap=3, dispatch=1, model_sync=6, control=2, service=17)
    module = SimpleNamespace(mm_collate_to_batch_form=lambda x:x+1,
                             custom_wrap_fp16_model=lambda x:x+2)
    model = SimpleNamespace(forward=lambda x:x*3)
    observer = Observer(module, model, lambda: None)
    start = clock.now_ns()
    for _ in range(1000):
        observer.stamps = dict(start=clock.now_ns())
        assert module.mm_collate_to_batch_form(2) == 3
        assert module.custom_wrap_fp16_model(3) == 5
        assert model.forward(5) == 15
        assert observer.ready() == {}
        durations(observer.stamps)
    return dict(parts_exact=True, pass_through=True, synthetic_mean_ns=(clock.now_ns()-start)/1000,
                scope='CPU observer/decomposition check, excludes CUDA synchronization cost')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--matrix-compile', choices=['autocast', 'half'])
    parser.add_argument('--order-seed', type=int, default=0)
    parser.add_argument('--stage-probe', action='store_true')
    parser.add_argument('--nsys-request', action='store_true')
    parser.add_argument('--split-probe',action='store_true')
    parser.add_argument('--sm-probe',action='store_true')
    parser.add_argument('--sm-reverse',action='store_true')
    args = parser.parse_args()
    cases = CASES if args.matrix_compile is None else [
        'native', 'camera6', 'half', 'compile_autocast' if args.matrix_compile == 'autocast' else 'compile']
    args.out.mkdir(exist_ok=False)
    save(args.out/'calibration.json', calibration())
    if args.matrix_compile is not None:
        from minddrive_compile_diagnostic import calibration as compile_calibration
        save(args.out/'compiler_calibration.json', compile_calibration())
    rawdir, modeldir = args.capture/'raw_capture', args.capture/'model_capture'
    rawindex = json.loads((rawdir/'index.json').read_text())
    modelindex = json.loads((modeldir/'index.json').read_text())
    assert len(rawindex['frames']) == len(modelindex['frames']) == 20
    assert sha256(rawdir/'initial.pt') == rawindex['initial_sha256']
    for directory,index in ((rawdir,rawindex), (modeldir,modelindex)):
        assert all(sha256(directory/r['path']) == r['sha256'] for r in index['frames'])
    raw = [torch.load(rawdir/r['path'], weights_only=False) for r in rawindex['frames']]
    refs = [torch.load(modeldir/r['path'], map_location='cpu', weights_only=False) for r in modelindex['frames']]
    initial = torch.load(rawdir/'initial.pt', weights_only=False)
    ticks = [json.loads(line) for line in (args.capture/'ticks.jsonl').read_text().splitlines()]
    assert len(ticks) == 20
    context = refs[0]['context']
    assert context['threads'] == 24 and context['interop_threads'] == 24
    assert not context['inference_mode'] and not context['grad_enabled']
    torch.set_num_threads(24)
    torch.set_num_interop_threads(24)
    cv2.setNumThreads(initial['opencv_threads'])
    torch.backends.cuda.matmul.allow_tf32 = context['identity']['matmul_tf32']
    torch.backends.cudnn.allow_tf32 = context['identity']['cudnn_tf32']
    torch.backends.cudnn.benchmark = context['cudnn_benchmark']
    torch.backends.cudnn.deterministic = context['cudnn_deterministic']
    torch.use_deterministic_algorithms(context['deterministic_algorithms'])
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    os.chdir('/opt/MindDrive')
    from mmcv import Config
    from mmcv.datasets.pipelines import Compose
    from team_code import minddrive_b2d_agent as upstream
    from minddrive_cpu_path_probe import fingerprint
    upstream.SAVE_PATH = None  # After-control debug disk writes are outside the registered boundary.
    config = '/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py'
    model = _build_released_agent_model(config, '/opt/MindDrive/ckpts/minddrive_rltrain.pth')
    model.save_path = str(args.out/'native_text')+'/'
    expected_weights = json.loads((modeldir/'weights.json').read_text())
    assert weights_digest(model) == expected_weights
    initial_model = clone(full_state(model))
    pipeline = Compose([p for p in Config.fromfile(config).inference_only_pipeline
                        if p['type'] != 'LoadMultiViewImageFromFilesInCeph'])
    transforms = pipeline.transforms
    token = next(t for t in transforms if type(t).__name__ == 'LoadAnnoatationMixCriticalVQATest')
    original_add = token.tokenizer.add_tokens
    registration = freeze_token_registration(transforms)
    frozen_add = token.tokenizer.add_tokens
    image_index = next(i for i,t in enumerate(transforms) if type(t).__name__ == 'ResizeCropFlipRotImage')
    image_original = transforms[image_index]
    assert not image_original.training and image_original.data_aug_conf['rot_lim'] == (0., 0.)
    # Same checked per-camera operation as the dataset experiment, without a disk loader.
    parallel = object.__new__(ImagePreparationRewrite)
    parallel.original = image_original
    parallel.pool = ThreadPoolExecutor(max_workers=6)
    backbone = model.img_backbone
    backbones = dict(native=backbone)
    for case in ('half', 'compile', 'compile_autocast'):
        if args.matrix_compile is not None and case not in cases:
            continue
        if args.matrix_compile is None and case == 'compile_autocast':
            continue
        candidate = copy.deepcopy(backbone)
        explicit_half = case != 'compile_autocast'
        if explicit_half:
            candidate.half()
        forward = candidate.forward
        if case in ('compile', 'compile_autocast'):
            forward = (torch.compile(forward,options={'triton.cudagraphs':False}) if args.sm_probe
                       else torch.compile(forward, mode='reduce-overhead'))
        def half_forward(x, delegate=forward, cast_input=explicit_half):
            with torch.autocast('cuda', dtype=torch.float16):
                value = delegate(x.half() if cast_input else x)
            return type(value)(v.float() for v in value) if isinstance(value, (list,tuple)) else value.float()
        candidate.forward = half_forward
        backbones[case] = candidate
    observer = Observer(upstream, model, torch.cuda.synchronize)
    stage_probe, stage_records, rope_inputs = None, [], []
    if args.stage_probe:
        from stage_cost_probe import StageCostProbe
        stage_probe = StageCostProbe(lambda: torch.cuda.Event(enable_timing=True))
        observer.stage_probe = stage_probe
        stage_probe.wrap(model, 'extract_feat', after='vision_end')
        stage_probe.wrap(model.lm_head, 'set_adapter', before='expert_begin')
        stage_probe.wrap(model.lm_head, 'inference_action_distribution', before='decision_begin', after='decision_end')
        stage_probe.wrap(model.lm_head, 'inference_waypoints', before='action_begin', after='action_end')
        # Hooks only on eager native modules, removed before any compilation.
        rope_handles = []
        for name in ('rope_win', 'rope_glb'):
            module = getattr(backbone, name)
            def record_rope(mod, inputs, label=name):
                if not any(r['module'] == label for r in rope_inputs):
                    x = inputs[0]
                    rope_inputs.append(dict(module=label, input_dtype=str(x.dtype), shape=list(x.shape),
                        stride=list(x.stride()), cosine_dtype=str(mod.freqs_cos.dtype),
                        sine_dtype=str(mod.freqs_sin.dtype),
                        old_kernel_dtype_compatible=x.dtype == mod.freqs_cos.dtype == mod.freqs_sin.dtype == torch.float32))
            rope_handles.append(module.register_forward_pre_hook(record_rope))
    agent = object.__new__(upstream.MinddriveAgent)
    agent.model, agent.inference_only_pipeline = model, pipeline
    agent.initialized = True
    agent.get_metric_info = observer.ready
    references, final_states, checks, records, identities = {}, {}, [], [], {}

    def reset():
        restore(model, initial_model)
        for key,value in initial.items():
            if key not in ('planner', 'opencv_threads'):
                setattr(agent, key, copy.deepcopy(value))
        p = initial['planner']
        agent._route_planner = upstream.RoutePlanner(p['min_distance'], p['max_distance'],
                                                    lat_ref=p['lat_ref'], lon_ref=p['lon_ref'])
        agent._route_planner.route = copy.deepcopy(p['route'])
        agent.metric_info = {}

    if args.split_probe or args.sm_probe:
        if args.sm_probe:
            from minddrive_sm_probe import run
        else:
            from minddrive_split_probe import run
        model.img_backbone=backbones["compile"]
        token.tokenizer.add_tokens=frozen_add
        transforms[image_index]=parallel
        extra={'reverse':args.sm_reverse} if args.sm_probe else {}
        run(model,agent,raw[:6],ticks,reset,transforms,image_original,observer,args.out,**extra)
        parallel.pool.shutdown()
        return

    def sequence(case, phase, round_index):
        sequence_start = clock.now_ns()
        model.img_backbone = backbones.get(case, backbone)
        token.tokenizer.add_tokens = original_add if case == 'native' else frozen_add
        transforms[image_index] = image_original if case in ('native', 'token_once') else parallel
        torch.set_num_threads(2 if case == 'threads2' else 24)
        reset()
        observed = []
        with torch.inference_mode(case == 'inference'), torch.no_grad():
            for i,frame in enumerate(raw):
                restore_rng(frame['rng'])
                # Generator indices refer to the original pipeline, even when its image call is wrapped.
                originals = list(transforms)
                originals[image_index] = image_original
                restore_generators(originals, frame['generators'])
                data = copy.deepcopy(frame['input_data'])
                input_checks = {}
                def inspect(call_args, kwargs):
                    input_checks['input_exact'] = fingerprint(call_args) == fingerprint(refs[i]['args'])
                    input_checks['kwargs_exact'] = kwargs == refs[i]['kwargs']
                    input_checks['context_exact'] = execution_context(model) == refs[i]['context']
                    input_checks['before'] = check(refs[i]['before'], clone(full_state(model), 'cpu'))
                observer.inspect_input = inspect if phase == 'validate' else None
                torch.compiler.cudagraph_mark_step_begin()
                torch.cuda.synchronize()
                observer.stamps = dict(start=clock.now_ns())
                if stage_probe:
                    stage_probe.enabled = phase == 'measure' and round_index == 1
                profiling = args.nsys_request and case == 'compile' and phase == 'measure' and round_index == 1 and i == 0
                if profiling:
                    torch.cuda.cudart().cudaProfilerStart()
                    torch.cuda.nvtx.range_push('od_minddrive_compiled_service')
                control = agent.run_step(data, ticks[i]['simulation_time_s'])
                if profiling:
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.cudart().cudaProfilerStop()
                timing = durations(observer.stamps)
                if stage_probe and stage_probe.enabled:
                    stage_records.append(dict(case=case, frame=i, **stage_probe.result()))
                value = dict(outputs=clone(outputs(observer.result), 'cpu'),
                             control=[control.steer, control.throttle, control.brake])
                observed.append(value)
                if phase == 'validate':
                    row = dict(frame=i, **input_checks,
                               output=check(refs[i]['outputs'], value['outputs']),
                               control=check(ticks[i]['control'], value['control']),
                               after=check(refs[i]['after'], clone(full_state(model), 'cpu')))
                    checks.append(dict(case=case, phase=phase, **row))
                    save(args.out/'checks.json', checks)
                    assert all(row[k] for k in ('input_exact','kwargs_exact','context_exact')), row
                    assert all(row[k]['exact'] for k in ('before','output','control','after')), row
                if phase == 'measure':
                    own = check(references[case][i], value)
                    checks.append(dict(case=case, phase=phase, round=round_index, frame=i, own=own))
                    assert own['exact'], checks[-1]
                    records.append(dict(case=case, round=round_index, frame=i, ns=timing))
            state = dict(model=clone(full_state(model), 'cpu'),
                         pid=dict(turn=list(agent.pidcontroller.turn_controller._window),
                                  speed=list(agent.pidcontroller.speed_controller._window)))
            identities[case] = dict(context=execution_context(model), opencv_threads=cv2.getNumThreads(),
                                    camera_threads=0 if case in ('native','token_once') else 6)
        if phase == 'warmup' and round_index == 1:
            references[case], final_states[case] = observed, state
            if case != 'native':
                delta = [check(a,b) for a,b in zip(references['native'], observed)]
                history = check(final_states['native'], state)
                save(args.out/(case+'_vs_native.json'), dict(outputs=delta, final=history))
                if case in ('token_once','camera6'):
                    assert all(r['exact'] for r in delta) and history['exact']
        if phase == 'measure':
            final = check(final_states[case], state)
            checks.append(dict(case=case, phase=phase, round=round_index, final=final))
            assert final['exact'], checks[-1]
        save(args.out/'checks.json', checks)
        save(args.out/'records.json', records)
        save(args.out/'model_identity.json', identities)
        if args.matrix_compile is not None:
            from minddrive_compile_diagnostic import cache_snapshot
            snapshot = cache_snapshot(dict(model.img_backbone.named_modules()))
            snapshot['elapsed_ns'] = clock.now_ns()-sequence_start
            save(args.out/('%s_%s_%s_compiler.json' % (case, phase, round_index)), snapshot)
        print('SEQUENCE', case, phase, round_index, 'OK', flush=True)

    try:
        sequence('native', 'validate', 0)
        if args.stage_probe:
            for handle in rope_handles:
                handle.remove()
            save(args.out/'rope_inputs.json', rope_inputs)
        for case in cases:
            for repeat in range(2):
                sequence(case, 'warmup', repeat)
        order_rng = random.Random(args.order_seed)
        for repeat in range(3):
            order = cases[repeat:]+cases[:repeat]
            if args.matrix_compile is not None:
                order_rng.shuffle(order)
            for case in order:
                sequence(case, 'measure', repeat)
        torch.save(dict(outputs=references, final=final_states), args.out/'reference.pt')
        save(args.out/'complete.json', dict(measured_frames=len(records), cases=cases,
             matrix_compile=args.matrix_compile, order_seed=args.order_seed,
             raw_index_sha256=sha256(rawdir/'index.json'), model_index_sha256=sha256(modeldir/'index.json'),
             scope='20 development ticks, serial full control computation; not closed-loop qualification',
             registration=registration))
        if args.stage_probe:
            save(args.out/'stage_records.json', stage_records)
    finally:
        parallel.pool.shutdown(wait=True)
        cache = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
        if cache.exists():
            shutil.copytree(cache, args.out/'inductor_cache')
            save(args.out/'cache_files.json', [dict(path=str(p.relative_to(cache)), sha256=sha256(p), bytes=p.stat().st_size)
                                             for p in sorted(cache.rglob('*')) if p.is_file()])


if __name__ == '__main__':
    main()
