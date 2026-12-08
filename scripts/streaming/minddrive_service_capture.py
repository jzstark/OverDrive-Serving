"""Private raw-sensor capture for replaying the released control computation."""
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2
import torch
from experiment_utils import clone, save, sha256
from minddrive_deployment_baseline import full_state


def generators(transforms):
    return {str(i)+':'+key: copy.deepcopy(value.bit_generator.state)
            for i,t in enumerate(transforms) for key,value in vars(t).items()
            if isinstance(value, np.random.Generator)}


def restore_generators(transforms, values):
    for name, value in values.items():
        index, key = name.split(':', 1)
        getattr(transforms[int(index)], key).bit_generator.state = copy.deepcopy(value)


def install(agent, directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    original = agent.tick
    rows = []

    def tick(input_data):
        # Native run_step has completed _init, but has not advanced tick/route/PID.
        if not rows:
            planner = agent._route_planner
            initial = {name: copy.deepcopy(getattr(agent, name)) for name in
                       ('lat_ref','lon_ref','lidar2img','lidar2cam','lidar2ego','pidcontroller','step')}
            initial['planner'] = {name: copy.deepcopy(getattr(planner, name)) for name in
                                  ('route','min_distance','max_distance','lat_ref','lon_ref')}
            initial['opencv_threads'] = cv2.getNumThreads()
            torch.save(initial, directory/'initial.pt')
        path = directory/('%03d.pt' % len(rows))
        torch.save(dict(input_data=copy.deepcopy(input_data),
                        rng=clone(full_state(agent.model), 'cpu'),
                        generators=generators(agent.inference_only_pipeline.transforms)), path)
        rows.append(dict(path=path.name, sha256=sha256(path)))
        save(directory/'index.json', dict(frames=rows, initial_sha256=sha256(directory/'initial.pt')))
        return original(input_data)

    agent.tick = tick


def calibration(directory):
    model = torch.nn.Module()
    model.map_head = torch.nn.Module()
    model.pts_bbox_head = torch.nn.Module()
    agent = SimpleNamespace(model=model, inference_only_pipeline=SimpleNamespace(transforms=[]),
                            lat_ref=0., lon_ref=0., lidar2img={}, lidar2cam={}, lidar2ego=np.eye(4),
                            pidcontroller={}, step=-1,
                            _route_planner=SimpleNamespace(route=[(np.zeros(2), 4)], min_distance=4.,
                                                         max_distance=50., lat_ref=0., lon_ref=0.))
    def tick(data):
        data['pixels'][0] = 99
        return int(data['pixels'].sum())
    agent.tick = tick
    install(agent, directory)
    start = time.monotonic_ns()
    result = agent.tick({'pixels': np.arange(3)})
    elapsed = time.monotonic_ns()-start
    recorded = torch.load(Path(directory)/'000.pt', weights_only=False)
    assert np.array_equal(recorded['input_data']['pixels'], np.arange(3))
    assert result == 102 and recorded['generators'] == {}
    assert sha256(Path(directory)/'000.pt') == json.loads((Path(directory)/'index.json').read_text())['frames'][0]['sha256']
    return dict(pre_mutation_input=True, pass_through=True, sha_verified=True, synthetic_record_ns=elapsed)
