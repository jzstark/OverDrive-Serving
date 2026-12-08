"""Data-only thread comparison and attribution, using the released dataset path."""
import argparse
import cProfile
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, '/repo/harness/sdk')
from avh_sdk import clock
from adapters.minddrive.native import NativeRuntime, batch_for_index
from adapters.minddrive.execution import freeze_token_registration
from experiment_utils import save, sha256
from mmcv.datasets import build_dataloader, build_dataset
from mmcv.parallel.data_container import DataContainer
from mmcv.utils import Config, set_random_seed


def fingerprint(value):
    digest = hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):
            visit(v.detach().cpu().numpy())
        elif isinstance(v, np.ndarray):
            visit((str(v.dtype), v.shape))
            digest.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, np.generic):
            visit(v.item())
        elif isinstance(v, dict):
            for k in sorted(v):
                visit(k)
                visit(v[k])
        elif isinstance(v, (list, tuple)):
            digest.update(b'[')
            for item in v:
                visit(item)
            digest.update(b']')
        elif isinstance(v, type):
            visit(v.__module__+'.'+v.__qualname__)
        elif isinstance(v, DataContainer):
            visit((v.cpu_only, v.stack, v.data))
        elif hasattr(v, 'tensor') and torch.is_tensor(v.tensor):
            visit((type(v).__module__+'.'+type(v).__qualname__, v.tensor))
        elif v is None or isinstance(v, (str, int, float, bool)):
            digest.update(repr(v).encode()+b'\0')
        else:
            raise TypeError(type(v))
    visit(value)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--token-registration-once', action='store_true')
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    a = torch.tensor([1., 2.])
    assert fingerprint({'x': a}) == fingerprint({'x': a.clone()})
    assert fingerprint({'x': a}) != fingerprint({'x': a+1})
    assert fingerprint(DataContainer(a, cpu_only=True)) == fingerprint(DataContainer(a.clone(), cpu_only=True))
    root = Path('/opt/MindDrive')
    os.chdir(root)
    config = root/'adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py'
    ann = root/'data/infos/b2d_infos_val.pkl'
    manifest = Path('/repo/findings/streaming/cache_precision_quality_manifest.json')
    selection = json.loads(manifest.read_text())
    assert sha256(ann) == selection['minddrive_ann_sha256']
    indices = [r['index'] for r in selection['minddrive']]
    cfg = Config.fromfile(str(config))
    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = str(ann)
    samples = cfg.data.test.pop('samples_per_gpu', 1)
    assert samples == 1
    set_random_seed(0, deterministic=False)
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False,
                             shuffle=False, nonshuffler_sampler=cfg.data.nonshuffler_sampler)
    runtime = NativeRuntime(cfg, dataset, loader, None)
    registration = freeze_token_registration(dataset.pipeline.transforms) if args.token_registration_once else None
    generators = [(v, copy.deepcopy(v.bit_generator.state))
                  for transform in dataset.pipeline.transforms for v in vars(transform).values()
                  if isinstance(v, np.random.Generator)]
    clip_indices = {indices[i] for i in selection['minddrive_clip_starts']}
    def prepare(index):
        random.seed(1000+index)
        np.random.seed(1000+index)
        if index in clip_indices:
            for gen, original in generators:
                gen.bit_generator.state = copy.deepcopy(original)
        return batch_for_index(runtime, index)
    fields = None
    default = cv2.getNumThreads()
    sequence = [default, 1, 2, 4, default]
    own, rows = {}, []
    for trial, threads in enumerate(sequence):
        cv2.setNumThreads(threads)
        prepare(indices[0])
        for repeat in range(2):
            elapsed = []
            for index in indices:
                start = clock.now_ns()
                item = prepare(index)
                end = clock.now_ns()
                assert {'img', 'input_ids', 'ego_pose'} <= item.keys()
                if fields is None:
                    fields = sorted(item)
                assert fields == sorted(item)
                value = fingerprint(item)
                if index not in own:
                    own[index] = value
                assert own[index] == value, (trial, repeat, index)
                rows.append(dict(trial=trial, cv2_threads=threads, repeat=repeat, index=index,
                                 start_ns=start, end_ns=end, cpu_ns=end-start, model_input_sha256=value))
                elapsed.append((end-start)/1e6)
            save(args.out/'timing.json', rows)
            print('CPU', trial, threads, repeat, round(statistics.median(elapsed), 3), flush=True)
    cv2.setNumThreads(default)
    observations = []
    def observed(fn, name):
        def call(*a, **kw):
            start = clock.now_ns()
            result = fn(*a, **kw)
            observations.append(dict(name=name, elapsed_ns=clock.now_ns()-start))
            return result
        return call
    dataset.get_data_info = observed(dataset.get_data_info, 'get_data_info')
    dataset.pipeline.transforms = [observed(t, type(t).__name__) for t in dataset.pipeline.transforms]
    profile = cProfile.Profile()
    profile.enable()
    for index in indices[::8]:
        prepare(index)
    profile.disable()
    profile.dump_stats(str(args.out/'prepare.prof'))
    save(args.out/'stage_observations.json', observations)
    sources = [Path(__file__), config, ann, manifest,
        Path('/repo/findings/streaming/minddrive_cpu_path_protocol.md'),
        Path('/repo/adapters/minddrive/native.py'), Path('/repo/harness/sdk/avh_sdk/clock.py'),
        Path('/repo/adapters/minddrive/execution.py'), root/'mmcv/datasets/B2D_minddrive_Dataset.py']
    for source in sources:
        if source != ann:  # Keep source snapshots, not another copy of the dataset.
            target = args.out/'sources'/source.relative_to('/')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    save(args.out/'complete.json', dict(scope='development dataset CPU only; no live tick or concurrent GPU',
        frames=len(indices), sequence=sequence, rows=len(rows), model_input_fingerprints_exact=True,
        fields=fields, torch_threads=torch.get_num_threads(), clock_domain=clock.CLOCK_DOMAIN,
        token_registration=registration,
        files_sha256={str(p): sha256(p) for p in sources}))
    (args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())


if __name__ == '__main__':
    main()
