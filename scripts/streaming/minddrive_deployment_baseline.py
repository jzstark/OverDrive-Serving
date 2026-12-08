"""Paired numerical settings on captured live inputs; not end-to-end service."""
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from experiment_utils import clone, compare, describe, outputs, save, sha256, state
from minddrive_cross_frame import Vision
from adapters.minddrive.l2 import load_replay_payload, input_observation, project_output
from adapters.minddrive.replay_l2 import _build_released_agent_model, _move_batch_to_cuda

MODES = ['offline_flags', 'deployed', 'deployed_half', 'deployed_half_graph', 'deployed_half_compile']


def timing_parts(start, wrapped, done):
    assert start <= wrapped <= done
    return dict(wrap_ns=wrapped-start, model_sync_ns=done-wrapped, total_ns=done-start)


def identity(model):
    return dict(parameters={n: str(p.dtype) for n, p in model.named_parameters()},
                buffers={n: str(p.dtype) for n, p in model.named_buffers()},
                fp16_enabled={n: bool(m.fp16_enabled) for n, m in model.named_modules()
                              if hasattr(m, 'fp16_enabled')},
                training={n: m.training for n, m in model.named_modules()},
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32)


def full_state(model):
    value = state(model)
    rng = np.random.get_state()
    value['numpy_rng'] = (rng[0], torch.from_numpy(rng[1].astype(np.int64)), *rng[2:])
    value['python_rng'] = random.getstate()
    return value


def observe_boundaries(model, function):
    rows, handles = [], []
    for name in ['img_backbone', 'map_head', 'pts_bbox_head']:
        module = getattr(model, name)
        def before(mod, args, kwargs, name=name):
            rows.append(dict(module=name, boundary='enter', autocast=torch.is_autocast_enabled(),
                             autocast_dtype=str(torch.get_autocast_gpu_dtype()),
                             inputs=describe(args), kwargs=describe(kwargs)))
        def after(mod, args, result, name=name):
            rows.append(dict(module=name, boundary='exit', autocast=torch.is_autocast_enabled(),
                             outputs=describe(result)))
        handles.extend([module.register_forward_pre_hook(before, with_kwargs=True),
                        module.register_forward_hook(after)])
    try:
        function()
    finally:
        for handle in handles:
            handle.remove()
    return rows


def calibration():
    assert timing_parts(10, 15, 27) == dict(wrap_ns=5, model_sync_ns=12, total_ns=17)
    tiny = torch.nn.Linear(4, 4).cuda().eval()
    holder = torch.nn.Module()
    holder.img_backbone = tiny
    holder.map_head = torch.nn.Identity()
    holder.pts_bbox_head = torch.nn.Identity()
    holder.fp16_enabled = False
    x = torch.ones(1, 4, device='cuda')
    def forward():
        with torch.autocast('cuda', dtype=torch.float16):
            y = holder.img_backbone(x)
        holder.map_head(y)
        holder.pts_bbox_head(y)
        return y
    ref = forward()
    observed = []
    rows = observe_boundaries(holder, lambda: observed.append(forward()))
    assert torch.equal(ref, observed[0])
    assert rows[0]['autocast'] and rows[1]['outputs']['dtype'] == 'torch.float16'
    assert not rows[2]['autocast'] and len(rows) == 6
    assert identity(holder)['fp16_enabled'] == {'': False}
    start = time.monotonic_ns()
    for _ in range(1000):
        identity(holder)
    identity_ns = (time.monotonic_ns()-start)/1000
    start = time.monotonic_ns()
    for _ in range(100):
        observe_boundaries(holder, forward)
    torch.cuda.synchronize()
    return dict(boundaries_correct=True, pass_through_exact=True,
                identity_mean_ns=identity_ns, instrumented_synthetic_call_mean_ns=(time.monotonic_ns()-start)/100,
                scope='synthetic only; identity hooks excluded from real timing')


def main(diagnostics=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    if diagnostics:
        from minddrive_compile_diagnostic import cache_snapshot, calibration as cache_calibration
        save(args.out/'cache_calibration.json', cache_calibration())
    os.chdir('/opt/MindDrive')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    save(args.out/'calibration.json', calibration())
    capture_path = Path('/results/minddrive_online_cpu_native_v2/wiring/minddrive_closed_loop_wiring_l2.json')
    assert sha256(capture_path) == '72caf7cf3f6e05f7a7c0015be3fecb5ec84214588abe71cc0893e05c24b75e5b'
    captured = json.loads(capture_path.read_text())
    assert len(captured['records']) == 20
    batches = []
    for row in captured['records']:
        raw = load_replay_payload(capture_path, row['replay_payload'])
        assert input_observation(raw['model_input']) == row['input']
        _move_batch_to_cuda(raw['model_input'], 'cuda')
        batches.append(raw['model_input'])
    config = '/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py'
    checkpoint = '/opt/MindDrive/ckpts/minddrive_rltrain.pth'
    model = _build_released_agent_model(config, checkpoint)
    model.requires_grad_(False)
    model.save_path = str(args.out/'native_text')+'/'
    original = model.img_backbone
    default_flags = identity(model)['fp16_enabled']
    save(args.out/'identity_loaded.json', identity(model))
    from team_code.minddrive_b2d_agent import custom_wrap_fp16_model
    save(args.out/'provenance.json', dict(
        capture_sha256=sha256(capture_path), payloads=[r['replay_payload'] for r in captured['records']],
        config_sha256=sha256(config), checkpoint_sha256=sha256(checkpoint),
        torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
        peft=importlib.metadata.version('peft'), modes=MODES, repeats=5,
        script_sha256=sha256(__file__), scope='captured-input model replay, no CPU/H2D, no new driving qualification'))
    backbones = {'offline_flags': original, 'deployed': original}
    half_boundaries = {}
    for mode in MODES[2:]:
        backbone = copy.deepcopy(original).half()
        forward = backbone.forward
        if mode == 'deployed_half_compile':
            forward = torch.compile(forward, mode='reduce-overhead')
        def half_forward(x, forward=forward):
            with torch.autocast('cuda', dtype=torch.float16):
                value = forward(x.half())
            if isinstance(value, (tuple, list)):
                return type(value)(v.float() for v in value)
            return value.float()
        def first_half_forward(x, forward=forward, mode=mode, backbone=backbone, delegate=half_forward):
            with torch.autocast('cuda', dtype=torch.float16):
                half_input = x.half()
                row = dict(autocast=torch.is_autocast_enabled(), input=describe(half_input))
                value = forward(half_input)
                row['raw_output'] = describe(value)
            half_boundaries[mode] = row
            backbone.forward = delegate
            if isinstance(value, (tuple, list)):
                return type(value)(v.float() for v in value)
            return value.float()
        backbone.forward = first_half_forward
        backbones[mode] = backbone
    banks, references, histories, identities, projected = {}, {}, {}, {}, {}
    extract = model.extract_feat

    def diagnostic_snapshot(label):
        if diagnostics:
            modules = {'model.'+n: m for n, m in model.named_modules()}
            for mode, backbone in backbones.items():
                modules.update({mode+'.'+n: m for n, m in backbone.named_modules()})
            save(args.out/('cache_'+label+'.json'), cache_snapshot(modules))
            print('CACHE_SNAPSHOT', label, flush=True)

    def select(mode):
        model.img_backbone = backbones[mode]
        model.extract_feat = extract
        if mode == 'offline_flags':
            for name, module in model.named_modules():
                if name in default_flags:
                    module.fp16_enabled = default_flags[name]
        else:
            custom_wrap_fp16_model(model)

    def reset():
        model.map_head.reset_memory()
        model.pts_bbox_head.reset_memory()
        if hasattr(model, 'planning_memory'):
            model.planning_memory = None
        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)

    def call(mode, data):
        if mode == 'deployed_half_compile':
            torch.compiler.cudagraph_mark_step_begin()
        if mode in banks:
            # CUDA replay does not replay the eval GridMask's host RNG draw.
            assert model.grid_mask(data['img'][0]) is data['img'][0]
            _, done = banks[mode].launch(data['img'][0])
            torch.cuda.current_stream().wait_event(done)
            current = banks[mode].output.clone()
            model.extract_feat = lambda img: current
        try:
            return model(data, return_loss=False)
        finally:
            model.extract_feat = extract

    with torch.inference_mode():
        diagnostic_snapshot('before_warmup')
        for mode in MODES:
            select(mode)
            reset()
            identities[mode] = dict(configured=identity(model))
            # Inspect eager boundaries before graph/compile capture, outside timing.
            if mode != 'deployed_half_compile':
                identities[mode]['eager_boundaries'] = observe_boundaries(
                    model, lambda: model(clone(batches[0]), return_loss=False))
                identities[mode]['after_first_forward'] = identity(model)
            if mode == 'deployed_half_graph':
                banks[mode] = Vision(extract, batches[0]['img'][0], True)
            for warm in range(2):
                reset()
                values, projections = [], []
                for data in batches:
                    if mode != 'offline_flags':
                        custom_wrap_fp16_model(model)
                    result = call(mode, clone(data))
                    values.append(clone(outputs(result), 'cpu'))
                    projections.append(project_output(result))
                references[mode] = values
                projected[mode] = projections
                histories[mode] = clone(full_state(model), 'cpu')
                if mode == 'deployed_half_compile':
                    diagnostic_snapshot('warm_'+str(warm))
            identities[mode]['after_warmup'] = identity(model)
            print('WARMED', mode, flush=True)
        for mode, boundary in half_boundaries.items():
            identities[mode]['first_half_execution'] = boundary
        save(args.out/'model_identity.json', identities)
        cross = {}
        for mode in MODES:
            cross[mode] = dict(outputs=[compare(a, b) for a, b in zip(references['deployed'], references[mode])],
                               history=compare(histories['deployed'], histories[mode]))
        save(args.out/'cross_configuration.json', cross)
        save(args.out/'captured_output_check.json', dict(
            outputs=[compare(r['output'], p) for r, p in zip(captured['records'], projected['deployed'])],
            note='capture TF32/RNG not fully recorded; mismatch limits live equivalence'))
        torch.save(dict(outputs=references, histories=histories), args.out/'references.pt')
        checks = []
        with (args.out/'frames.jsonl').open('w') as log:
            for repeat in range(5):
                order = MODES[repeat:] + MODES[:repeat]
                for mode in order:
                    select(mode)
                    reset()
                    for i, data in enumerate(batches):
                        item = clone(data)
                        torch.cuda.synchronize()
                        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        start = time.monotonic_ns()
                        if mode != 'offline_flags':
                            custom_wrap_fp16_model(model)
                        wrapped = time.monotonic_ns()
                        begin.record()
                        result = call(mode, item)
                        end.record()
                        end.synchronize()
                        done = time.monotonic_ns()
                        check = compare(references[mode][i], clone(outputs(result), 'cpu'))
                        row = dict(mode=mode, repeat=repeat, frame=i, check=check,
                                   model_stream_ms=begin.elapsed_time(end), **timing_parts(start, wrapped, done))
                        log.write(json.dumps(row)+'\n')
                        log.flush()
                        assert check['exact'] and check['finite'], row
                    check = compare(histories[mode], clone(full_state(model), 'cpu'))
                    checks.append(dict(mode=mode, repeat=repeat, check=check))
                    save(args.out/'history_checks.json', checks)
                    assert check['exact'], checks[-1]
                    print('ROUND', repeat, mode, flush=True)
                    if mode == 'deployed_half_compile':
                        diagnostic_snapshot('round_'+str(repeat))
        caches = {}
        cache_root = Path('/tmp/inductor')
        for path in cache_root.rglob('*'):
            if path.is_file():
                caches[str(path.relative_to(cache_root))] = sha256(path)
        save(args.out/'compile_cache_hashes.json', caches)
        save(args.out/'complete.json', dict(frames=500, histories=25, own_exact=True,
             peak_allocated=torch.cuda.max_memory_allocated(), driving_qualified=False))


if __name__ == '__main__':
    main()
