"""Exact released MindDrive open-loop setup reused by L1 capture and adapter."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class NativeRuntime:
    cfg: object
    dataset: object
    loader: object
    model: object


def released_root(config_path):
    """Return the MindDrive checkout containing the released config."""
    config_path = Path(config_path).resolve()
    expected = Path("adzoo/minddrive/configs")
    if config_path.parents[3].name != "MindDrive":
        raise ValueError("MindDrive config must be below %s: %s" % (expected, config_path))
    return config_path.parents[3]


def _agent_equivalent_hybrid_pipeline(cfg):
    """D54: build the 3B open-loop pipeline as an agent-equivalent hybrid.

    The released 3B ``data.test`` pipeline routes through
    ``LoadAnnoatationMixCriticalVQATest(load_type=critical_qa, with_history_vqa=True)``,
    which hits an undefined ``critical_obj_sentences`` (transforms_3d.py:2885).
    Keep ``data.test``'s offline loaders / image transforms / format+collect, but
    replace only that one transform with the released ``inference_only_pipeline``
    planning transform (the real driving path the closed-loop agent runs).  This
    recombines released config components without editing any upstream file.
    """
    planning = [s for s in cfg.inference_only_pipeline
                if s.get("type") == "LoadAnnoatationMixCriticalVQATest"]
    if len(planning) != 1:
        raise RuntimeError(
            "agent_equivalent_hybrid: expected one planning "
            "LoadAnnoatationMixCriticalVQATest in inference_only_pipeline, got %d" % len(planning))
    swapped, new_pipe = 0, []
    for step in cfg.data.test.pipeline:
        if step.get("type") == "LoadAnnoatationMixCriticalVQATest":
            new_pipe.append(planning[0]); swapped += 1
        else:
            new_pipe.append(step)
    if swapped != 1:
        raise RuntimeError(
            "agent_equivalent_hybrid: expected one LoadAnnoatationMixCriticalVQATest "
            "in data.test to swap, got %d" % swapped)
    cfg.data.test.pipeline = new_pipe


def build_runtime(config_path, checkpoint_path, ann_file, *, seed=0, workers_per_gpu=0,
                  open_loop_pipeline=None):
    """Mirror released ``adzoo/minddrive/test.py`` through model construction."""
    from mmcv.datasets import build_dataloader, build_dataset, replace_ImageToTensor
    from mmcv.models import build_model
    from mmcv.utils import Config, load_checkpoint, set_random_seed
    from torch.nn import DataParallel
    from adzoo.minddrive.test import custom_wrap_fp16_model

    # The released test entry is run from its checkout; this config deliberately
    # contains paths such as ./Bench2DriveZoo/ckpts/llava-qwen2-0.5b.
    os.chdir(released_root(config_path))
    cfg = Config.fromfile(str(config_path))
    cfg.model.pretrained = None
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        cfg.data.test.ann_file = str(ann_file)
        samples_per_gpu = cfg.data.test.pop("samples_per_gpu", 1)
        if samples_per_gpu > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    else:
        raise TypeError("MindDrive released test config must expose dict data.test")
    cfg.data.workers_per_gpu = workers_per_gpu
    if open_loop_pipeline == "agent_equivalent_hybrid":
        _agent_equivalent_hybrid_pipeline(cfg)
    elif open_loop_pipeline not in (None, "released_data_test"):
        raise ValueError("unknown open_loop_pipeline: %r" % open_loop_pipeline)
    set_random_seed(seed, deterministic=False)
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=False,
        shuffle=False,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler,
    )
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        custom_wrap_fp16_model(model)
    load_checkpoint(model, str(checkpoint_path), map_location="cpu")
    model = DataParallel(model, device_ids=[0])
    model.eval()
    return NativeRuntime(cfg=cfg, dataset=dataset, loader=loader, model=model)


def batch_for_index(runtime, dataset_index):
    row = runtime.dataset[int(dataset_index)]
    if row is None:
        raise ValueError("MindDrive dataset returned None at index %s" % dataset_index)
    return runtime.loader.collate_fn([row])


def sample_identity(runtime, dataset_index):
    info = runtime.dataset.data_infos[int(dataset_index)]
    return {"folder": info["folder"], "frame_idx": int(info["frame_idx"])}


def provenance(config_path, checkpoint_path, ann_file, *, seed):
    return {
        "config": str(Path(config_path)),
        "checkpoint": str(Path(checkpoint_path)),
        "ann_file": str(Path(ann_file)),
        "seed": int(seed),
        "execution_mode": "open_loop_replay",
        "upstream_entry_equivalence": "released_test_setup_and_model_call",
    }
