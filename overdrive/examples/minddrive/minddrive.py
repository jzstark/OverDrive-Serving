"""MindDrive as an OverDrive program, replaying the online 20 Hz capture from its sensors.

Each captured tick holds the raw sensor input of the released agent and the
random state before its call. The agent's own `run_step` prepares the frame on
the CPU (route planning, image encoding, the inference pipeline, transfer); the
model call follows on the GPU. The history is MindDrive's temporal memory in its
perception heads; the two language experts produce the trajectory. The released
program runs in its own container, which the worker uses unchanged.
"""
import copy
import inspect
import json
import textwrap
import types
from pathlib import Path

from overdrive import Output, Program, Request

HERE = Path(__file__).resolve().parent
CAPTURE = Path('/home/stark/Code/OverDrive/runs/streaming/minddrive_20hz_capture_v1')
STRIDE = 4          # 20 Hz capture -> one input every 200 ms of recorded time


class _Prepared(Exception):
    def __init__(self, args, kwargs):
        self.call = (args, kwargs)


class _StopAtCall:
    """The agent's model during preparation: everything but the call reaches the real model."""

    def __init__(self, model):
        self.__dict__['model'] = model

    def __getattr__(self, key):
        return getattr(self.model, key)

    def __call__(self, *args, **kwargs):
        raise _Prepared(args, kwargs)


class MindDrive(Program):
    spec = 'spec.json'
    model = {}
    container = dict(json.loads((HERE / 'container.json').read_text()), python='/opt/conda/envs/md/bin/python',
                     workdir='/opt/MindDrive',
                     pythonpath=['/home/stark/Code/OverDrive', '/home/stark/Code/OverDrive/scripts/streaming',
                                 '/home/stark/Code/OverDrive/research/feature_urgency/inference_overlap'])

    def frame_ids(self, inputs):
        n = len(json.loads((Path(inputs) / 'raw_capture/index.json').read_text())['frames'])
        return list(range(0, n, STRIDE))

    def frame(self, inputs, frame_id):
        import torch
        entry = json.loads((Path(inputs) / 'raw_capture/index.json').read_text())['frames'][frame_id]
        ticks = (Path(inputs) / 'ticks.jsonl').read_text().splitlines()
        return dict(index=frame_id, raw=torch.load(Path(inputs) / 'raw_capture' / entry['path'], weights_only=False),
                    timestamp=json.loads(ticks[frame_id])['simulation_time_s'])

    def request(self, frame):
        return Request(tokens=[], payload=frame, frame_id=frame['index'])

    def warmup(self, frames):
        frames = list(frames)
        return frames[:6], frames[6:]

    # ---- the released program, as the PyTorch backend loads and calls it ----
    def load(self):
        import torch
        from mmcv import Config
        from mmcv.models import build_model
        from mmcv.utils import load_checkpoint
        from team_code import minddrive_b2d_agent as upstream
        c = json.loads(Path('/requests.json').read_text())['context']
        torch.backends.cuda.matmul.allow_tf32 = c['identity']['matmul_tf32']
        torch.backends.cudnn.allow_tf32 = c['identity']['cudnn_tf32']
        torch.backends.cudnn.benchmark = c['cudnn_benchmark']
        torch.backends.cudnn.deterministic = c['cudnn_deterministic']
        upstream.SAVE_PATH = None
        cfg = Config.fromfile('/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py')
        model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
        torch.set_num_threads(c['threads'])
        torch.set_num_interop_threads(c['interop_threads'])
        load_checkpoint(model, '/opt/MindDrive/ckpts/minddrive_rltrain.pth', map_location='cpu')
        model.cuda().eval()
        model.save_path = '/out/model_text/'
        agent = self._agent(cfg, model, upstream)
        # generator boundary before the language experts: perception and memory first, experts on request
        source = textwrap.dedent(inspect.getsource(model.simple_test_pts))
        marker = '    if self.with_lm_head:\n'
        assert source.count(marker) == 1
        source = source.replace(marker, '    yield None  # history updated; experts follow\n' + marker)
        namespace = dict(model.simple_test_pts.__func__.__globals__)
        exec(compile(source, '<history-boundary>', 'exec'), namespace)
        split = types.MethodType(namespace['simple_test_pts'], model)
        whole = model.simple_test

        def split_test(img_metas, **data):
            data['img_feats'] = model.extract_feat(data['img'])
            if data['img'].dim() == 4:
                data['img'] = data['img'].unsqueeze(0)
            g = split(img_metas, **data)
            next(g)
            return g, img_metas
        transforms = agent.inference_only_pipeline.transforms

        def camera_items(pool):             # per-camera image preparation of the prepare stage
            i = next(i for i, t in enumerate(transforms) if type(t).__name__ == 'ResizeCropFlipRotImage')
            assert not transforms[i].training and transforms[i].data_aug_conf['rot_lim'] == (0., 0.)
            transforms[i] = _Cameras(transforms[i], pool)
        return dict(model=model, agent=agent, upstream=upstream, whole=whole, split=split_test, context=c,
                    torch=torch, regions=dict(perception=model.img_backbone),
                    guards=dict(token_setup=lambda: _freeze_tokens(transforms)), items=dict(prepare=camera_items))

    def _agent(self, cfg, model, upstream):
        import cv2
        import torch
        from mmcv.datasets.pipelines import Compose
        agent = object.__new__(upstream.MinddriveAgent)
        agent.model = _StopAtCall(model)
        agent.inference_only_pipeline = Compose([p for p in cfg.inference_only_pipeline
                                                 if p['type'] != 'LoadMultiViewImageFromFilesInCeph'])
        agent.initialized = True
        agent.get_metric_info = lambda: {}
        initial = torch.load(CAPTURE / 'raw_capture/initial.pt', weights_only=False)
        cv2.setNumThreads(initial['opencv_threads'])
        for key, value in initial.items():
            if key not in ('planner', 'opencv_threads'):
                setattr(agent, key, copy.deepcopy(value))
        p = initial['planner']
        agent._route_planner = upstream.RoutePlanner(p['min_distance'], p['max_distance'],
                                                     lat_ref=p['lat_ref'], lon_ref=p['lon_ref'])
        agent._route_planner.route = copy.deepcopy(p['route'])
        agent.metric_info = {}
        return agent

    def prepare(self, b, request):
        """The agent's run_step up to the model call: CPU work and the transfer to the GPU."""
        import numpy as np
        import random
        f = request.payload
        rng = f['raw']['rng']
        b['torch'].set_rng_state(rng['rng']['cpu'])
        n = rng['numpy_rng']
        np.random.set_state((n[0], n[1].numpy().astype(np.uint32), *n[2:]))
        random.setstate(rng['python_rng'])
        try:
            b['agent'].run_step(copy.deepcopy(f['raw']['input_data']), f['timestamp'])
        except _Prepared as done:
            return dict(call=done.call, cuda_rng=rng['rng']['cuda'])
        raise AssertionError('run_step returned without calling the model')

    def _enter(self, b, prepared, path):
        b['torch'].cuda.set_rng_state(prepared['cuda_rng'])
        args, kwargs = prepared['call']
        b['torch'].compiler.cudagraph_mark_step_begin()
        b['model'].simple_test = path
        try:
            return b['model'](*args, **kwargs)
        finally:
            b['model'].simple_test = b['whole']

    def _out(self, b, value):
        from experiment_utils import clone, outputs
        value = clone(outputs(value), 'cpu')
        b['torch'].cuda.synchronize()
        return Output(tokens=[], text='', data=dict(plan=value['ego_fut_preds'].tolist()))

    def call(self, b, request):
        return self._out(b, self._enter(b, request, b['whole']))

    def update(self, b, request):
        ticket = self._enter(b, request, b['split'])
        b['torch'].cuda.synchronize()
        return ticket

    def finish(self, b, ticket):
        g, img_metas = ticket
        try:
            next(g)
        except StopIteration as done:
            bbox_pts, text, lanes, metric = done.value
        else:
            raise AssertionError('more than one boundary')
        bbox = [dict() for _ in img_metas]
        for r, pts in zip(bbox, bbox_pts):
            r['pts_bbox'], r['metric_results'] = pts, metric
        bbox[0]['text_out'] = text
        bbox[0]['pts_bbox'].update(lanes[0])
        return self._out(b, bbox)

    def close(self, b, ticket):
        ticket[0].close()

    # the history: the model's temporal memory, and the step and route the CPU part advances
    def snapshot(self, b):
        from agent_minddrive_evaluate import memory
        a = b['agent']
        return dict(memory=memory(b['model']), step=a.step, route=copy.deepcopy(a._route_planner.route))

    def restore(self, b, state):
        from agent_minddrive_evaluate import restore_memory
        restore_memory(b['model'], state['memory'])
        b['agent'].step = state['step']
        b['agent']._route_planner.route = copy.deepcopy(state['route'])

    def context(self, b):
        import contextlib
        c, torch = b['context'], b['torch']
        stack = contextlib.ExitStack()
        stack.enter_context(torch.inference_mode(c['inference_mode']))
        stack.enter_context(torch.set_grad_enabled(c['grad_enabled']))
        return stack

    # ---- fidelity: normalized RMS difference of the trajectory within 1% (search gate, Appendix) ----
    def trajectory(self, out):
        return out.data.get('plan')

    def deviates(self, plan, reference):
        a, b = _flat(plan), _flat(reference)
        if len(a) != len(b):
            return True
        rms = lambda v: (sum(x * x for x in v) / len(v)) ** 0.5
        return rms([x - y for x, y in zip(a, b)]) > 0.01 * max(rms(b), 1.0)


TOKEN_GROUPS = (
    ('<maintain_moderate_speed>', '<stop>', '<maintain_slow_speed>', '<speed_up>', '<slow_down>',
     '<maintain_fast_speed>', '<slow_down_rapidly>'),
    ('<lanefollow>', '<straight>', '<turn_left>', '<change_lane_left>', '<turn_right>', '<change_lane_right>'),
    ('<waypoint_ego>',), ('<path_waypoint_ego>',))


def _freeze_tokens(transforms):
    """guard_source of token_setup: the pipeline registers the same special tokens every frame."""
    [transform] = [t for t in transforms if type(t).__name__ == 'LoadAnnoatationMixCriticalVQATest']
    assert transform.use_meta_action and transform.use_gen_token and transform.is_decoupling
    tokenizer = transform.tokenizer
    for group in TOKEN_GROUPS:
        tokenizer.add_tokens(list(group), special_tokens=True)
    size = len(tokenizer)

    def registered(tokens, special_tokens=False):
        if not special_tokens or tuple(tokens) not in TOKEN_GROUPS or len(tokenizer) != size:
            raise ValueError('token registration differs from the frozen planning configuration')
        return 0
    tokenizer.add_tokens = registered


class _Cameras:
    """The released resize/crop transform, mapped over the six camera images on a pool."""

    def __init__(self, original, pool):
        self.original, self.pool = original, pool

    def __call__(self, results):
        import numpy as np
        from PIL import Image
        images = results['img']
        assert len(images) == 6
        assert all(im.dtype in (np.dtype('uint8'), np.dtype('float32')) for im in images)
        resize, resize_dims, crop, flip, rotate = self.original._sample_augmentation()

        def transform(im):
            image, matrix = self.original._img_transform(Image.fromarray(np.uint8(im)), resize=resize,
                                                         resize_dims=resize_dims, crop=crop, flip=flip, rotate=rotate)
            return np.array(image).astype(np.float32), matrix
        outputs = list(self.pool.map(transform, images))
        for i, (_, matrix) in enumerate(outputs):
            results['cam_intrinsic'][i][:3, :3] = matrix @ results['cam_intrinsic'][i][:3, :3]
        results['img'] = [image for image, _ in outputs]
        results['lidar2img'] = [results['cam_intrinsic'][i] @ results['lidar2cam'][i]
                                for i in range(len(results['lidar2cam']))]
        return results


def _flat(x):
    return [v for y in x for v in _flat(y)] if isinstance(x, (list, tuple)) else [float(x)]
