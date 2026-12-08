"""Build Impromptu-VLA streams from its released QA rows and nuScenes metadata.

The realtime variants retain one row per physical CAM_FRONT observation (D6).
``adapter_golden`` deliberately keeps the upstream 6019 rows in original order
and is not a FrameStream, so it cannot be passed to the replay driver.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from avh.stream import stream_hash, write_file_stream


DEFAULT_SOURCE = Path("~/Code/overdrive_upstream/Impromptu-VLA/nuscenes_test.json").expanduser()
DEFAULT_NUSCENES = Path("~/overdrive_data/datasets/nuscenes").expanduser()
SWEEP_SCENES = (
    "scene-0103", "scene-0553", "scene-0796", "scene-0916", "scene-1077",
)
HORIZONS_MS = [500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0]


def _read_json(path):
    with Path(path).open(encoding="utf-8") as fh:
        return json.load(fh)


def _version_dir(root, variant):
    if variant == "full":
        return root / "v1.0-trainval"
    return root / "v1.0-mini"


def _metadata(root, variant):
    version = _version_dir(root, variant)
    required = ("scene", "sample", "sample_data", "calibrated_sensor", "sensor", "ego_pose")
    absent = [str(version / (name + ".json")) for name in required
              if not (version / (name + ".json")).is_file()]
    if absent:
        raise FileNotFoundError(
            "%s 需要 nuScenes metadata；缺少 %s" % (variant, ", ".join(absent))
        )
    records = {name: _read_json(version / (name + ".json")) for name in required}
    scene_name = {row["token"]: row["name"] for row in records["scene"]}
    sample_scene = {row["token"]: scene_name[row["scene_token"]]
                    for row in records["sample"]}
    sensor_channel = {row["token"]: row["channel"] for row in records["sensor"]}
    calibrated_channel = {
        row["token"]: sensor_channel[row["sensor_token"]]
        for row in records["calibrated_sensor"]
    }
    data_by_filename = {row["filename"]: row for row in records["sample_data"]}
    poses = {row["token"]: row for row in records["ego_pose"]}
    return {
        "sample_scene": sample_scene,
        "channel": calibrated_channel,
        "by_filename": data_by_filename,
        "poses": poses,
    }


def _relative_image_path(raw_path):
    prefix = "nuscenes/"
    if not raw_path.startswith(prefix):
        raise ValueError("Impromptu image path 不以 %r 开头: %s" % (prefix, raw_path))
    return raw_path[len(prefix):]


def _prompt_ego_state(prompt):
    """只提取上游 prompt 已给出的当前状态，不推断未来轨迹。"""
    values = {}
    patterns = {
        "speed_mps": r"Velocity:\s*([-+]?\d+(?:\.\d+)?)\s*m/s",
        "accel_x_mps2": r"Acceleration:\s*X\s*([-+]?\d+(?:\.\d+)?)",
        "accel_y_mps2": r"Acceleration:\s*X\s*[-+]?\d+(?:\.\d+)?\s*,\s*Y\s*([-+]?\d+(?:\.\d+)?)",
        "steering_angle": r"Steering angle:\s*([-+]?\d+(?:\.\d+)?)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, prompt)
        values[key] = float(match.group(1)) if match else None
    return values


def _speed_by_sample_data(meta):
    """由实际 ego pose 的相邻位置计算速度，供 sweeps 的场景说明复核。"""
    grouped = defaultdict(list)
    for filename, row in meta["by_filename"].items():
        if meta["channel"].get(row["calibrated_sensor_token"]) != "CAM_FRONT":
            continue
        scene = meta["sample_scene"].get(row["sample_token"])
        if scene:
            grouped[scene].append((row["timestamp"], row))
    speeds = {}
    for scene, entries in grouped.items():
        previous = None
        for timestamp, row in sorted(entries):
            pose = meta["poses"][row["ego_pose_token"]]
            speed = None
            if previous is not None:
                prev_t, prev_xyz = previous
                dt_s = (timestamp - prev_t) / 1e6
                if dt_s > 0:
                    xyz = pose["translation"]
                    speed = sum((a - b) ** 2 for a, b in zip(xyz[:2], prev_xyz[:2])) ** 0.5 / dt_s
            speeds[row["token"]] = speed
            previous = (timestamp, pose["translation"])
    return speeds


def _frame(row, *, frame_id, source_seq, path, sample_data, scene, speed_mps):
    prompt = row["messages"][0]["content"]
    target = row["messages"][1]["content"]
    t_ms = sample_data["timestamp"] / 1000.0
    ego = _prompt_ego_state(prompt)
    if ego["speed_mps"] is None:
        ego["speed_mps"] = speed_mps
    return {
        "frame_id": frame_id,
        "t_source_ms": t_ms,
        "source_seq": source_seq,
        "scene_id": scene,
        "observation_start_ms": t_ms,
        "observation_end_ms": t_ms,
        "prediction_anchor_ms": t_ms,
        "target_horizons_ms": HORIZONS_MS,
        "sensor_refs": [{
            "modality": "camera", "sensor_id": "CAM_FRONT", "path": str(path),
            "t_source_ms": t_ms, "frame_transform": None, "valid": True,
        }],
        "history_refs": [],
        "uses_future_context": False,
        "ego_state": ego,
        "nav": {},
        "extras": {
            "sample_id": row["id"], "source_row_index": source_seq,
            "sample_token": sample_data["sample_token"],
            "sample_data_token": sample_data["token"],
            "prompt": prompt, "target_text": target,
        },
    }


def _write_stream(output, *, stream_id, variant, frames, split_definition, purpose,
                  scene_speed_mps=None):
    output.mkdir(parents=True, exist_ok=True)
    digest = stream_hash(frames)
    metadata = {
        "stream_id": stream_id,
        "dataset": "nuScenes",
        "revision": "v1.0-mini" if variant != "full" else "v1.0-trainval",
        "nominal_source_hz": 12.0 if variant == "sweeps" else 2.0,
        "source_time_unit": "ms",
        "source_time_unavailable": False,
        "stream_hash": digest,
        "purpose": purpose,
        "split_definition": split_definition,
    }
    if scene_speed_mps is not None:
        metadata["scene_speed_mps"] = scene_speed_mps
    write_file_stream(output, metadata, frames)
    return output


def _realtime_frames(metadata_variant, raw_rows, root, *, require_all, exclude_scenes=()):
    """D6 去重后的 realtime 帧列表；``exclude_scenes`` 里的 scene 全部剔除（held-out 用）。"""
    meta = _metadata(root, metadata_variant)
    speeds = _speed_by_sample_data(meta)
    selected = []
    seen_images = set()
    for source_index, row in enumerate(raw_rows):
        image = _relative_image_path(row["images"][0])
        if image in seen_images:  # D6：原文件顺序的首次出现胜出。
            continue
        sample_data = meta["by_filename"].get(image)
        path = root / image
        if sample_data is None or not path.is_file():
            if require_all:
                raise FileNotFoundError("full 流缺少 metadata 或图像: %s" % path)
            continue
        if meta["channel"].get(sample_data["calibrated_sensor_token"]) != "CAM_FRONT":
            continue
        seen_images.add(image)
        scene = meta["sample_scene"][sample_data["sample_token"]]
        if scene in exclude_scenes:   # held-out test：剔除历史已观察 scene
            continue
        selected.append((scene, sample_data["timestamp"], source_index, row, path, sample_data))
    if not selected:
        raise FileNotFoundError("没有可用的 Impromptu CAM_FRONT 图像（exclude=%d）" % len(exclude_scenes))
    selected.sort(key=lambda item: (item[0], item[1], item[2]))
    return [_frame(row, frame_id=frame_id, source_seq=source_index, path=path,
                   sample_data=sample_data, scene=scene, speed_mps=speeds.get(sample_data["token"]))
            for frame_id, (scene, _, source_index, row, path, sample_data) in enumerate(selected)]


def _build_realtime(variant, output, raw_rows, root):
    frames = _realtime_frames(variant, raw_rows, root, require_all=(variant == "full"))
    return _write_stream(
        output, stream_id="impromptu/%s" % variant, variant=variant, frames=frames,
        purpose="realtime_replay",
        split_definition={
            "raw_row_count": len(raw_rows), "unique_physical_observations": len(frames),
            "dedupe_rule": "CAM_FRONT image path; retain first source row in original file order",
            "source": "nuscenes_test.json",
        },
    )


def build_holdout_test(output_root, observed_scenes, *, source_json=None, nuscenes_root=None,
                       audit="manifests/m6_impromptu_scene_audit.yaml"):
    """M6 Impromptu held-out prospective test 流 = full 的 val keyframe scene **剔除历史已观察
    scene**（mini/sweeps/dev12）。**只索引不运行模型**（D58/D59）。"""
    raw_rows = _read_json(Path(source_json).expanduser() if source_json else DEFAULT_SOURCE)
    root = Path(nuscenes_root).expanduser() if nuscenes_root else DEFAULT_NUSCENES
    frames = _realtime_frames("full", raw_rows, root, require_all=True,
                              exclude_scenes=set(observed_scenes))
    scenes = sorted({f["scene_id"] for f in frames})
    output = Path(output_root).expanduser() / "impromptu" / "m6-test"
    _write_stream(
        output, stream_id="impromptu/m6-test", variant="full", frames=frames,
        purpose="m6_impromptu_holdout_prospective_test",
        split_definition={
            "role": "test", "selection": "all v1.0-trainval val keyframe scenes minus historically-observed",
            "observed_excluded": sorted(observed_scenes), "scene_count": len(scenes),
            "scene_ids": scenes, "observation_audit": audit,
            "source": "nuscenes_test.json", "revision": "v1.0-trainval",
            "boundary": "built (indexed) not run; prospective test model NOT executed (D58/D59)",
        },
    )
    return output, len(frames), scenes


def _speed_summary(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return {"count": 0, "mean_mps": None, "p50_mps": None}
    return {
        "count": len(values), "mean_mps": sum(values) / len(values),
        "p50_mps": values[len(values) // 2],
    }


def _build_sweeps(output, root):
    meta = _metadata(root, "mini")
    speeds = _speed_by_sample_data(meta)
    records = []
    for filename, sample_data in meta["by_filename"].items():
        if meta["channel"].get(sample_data["calibrated_sensor_token"]) != "CAM_FRONT":
            continue
        if sample_data["is_key_frame"]:
            continue
        scene = meta["sample_scene"].get(sample_data["sample_token"])
        path = root / filename
        if scene in SWEEP_SCENES and path.is_file():
            records.append((scene, sample_data["timestamp"], filename, sample_data, path))
    records.sort(key=lambda item: (item[0], item[1], item[2]))
    if not records:
        raise FileNotFoundError("本地 nuScenes mini 未找到 CAM_FRONT sweeps")
    frames = []
    scene_speeds = defaultdict(list)
    for frame_id, (scene, timestamp, filename, sample_data, path) in enumerate(records):
        speed = speeds.get(sample_data["token"])
        scene_speeds[scene].append(speed)
        t_ms = timestamp / 1000.0
        frames.append({
            "frame_id": frame_id, "t_source_ms": t_ms, "source_seq": frame_id,
            "scene_id": scene, "observation_start_ms": t_ms,
            "observation_end_ms": t_ms, "prediction_anchor_ms": t_ms,
            "target_horizons_ms": HORIZONS_MS,
            "sensor_refs": [{"modality": "camera", "sensor_id": "CAM_FRONT",
                             "path": str(path), "t_source_ms": t_ms,
                             "frame_transform": None, "valid": True}],
            "history_refs": [], "uses_future_context": False,
            "ego_state": {"speed_mps": speed}, "nav": {},
            "extras": {"similarity_only": True, "nuScenes_filename": filename},
        })
    summary = {scene: _speed_summary(scene_speeds[scene]) for scene in SWEEP_SCENES}
    return _write_stream(
        output, stream_id="impromptu/sweeps", variant="sweeps", frames=frames,
        purpose="similarity_only",
        split_definition={"scenes": list(SWEEP_SCENES), "keyframes_included": False,
                          "accuracy_protocol": "forbidden"},
        scene_speed_mps=summary,
    )


def _build_golden(output, raw_rows):
    """保存原始行的最小无损投影，不伪装成可 replay 的物理时间流。"""
    output.mkdir(parents=True, exist_ok=True)
    samples = [{
        "source_row_index": index, "sample_id": row["id"],
        "image_path": row["images"][0], "user_prompt": row["messages"][0]["content"],
        "target_text": row["messages"][1]["content"],
    } for index, row in enumerate(raw_rows)]
    pq.write_table(pa.Table.from_pylist(samples), output / "samples.parquet")
    with (output / "golden.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump({
            "dataset": "nuScenes", "purpose": "adapter_golden",
            "raw_row_count": len(samples), "ordering": "original nuscenes_test.json order",
            "key": "source_row_index", "realtime_replay": False,
        }, fh, allow_unicode=True, sort_keys=False)
    return output


def build(variant, output_root, *, source_json=None, nuscenes_root=None):
    """Public entry point used by ``avh stream build impromptu`` and tests."""
    if variant not in {"mini", "full", "sweeps", "adapter_golden"}:
        raise ValueError("未知 Impromptu stream variant: %s" % variant)
    raw_rows = _read_json(Path(source_json).expanduser() if source_json else DEFAULT_SOURCE)
    output = Path(output_root).expanduser() / "impromptu" / variant
    if variant == "adapter_golden":
        return _build_golden(output, raw_rows)
    root = Path(nuscenes_root).expanduser() if nuscenes_root else DEFAULT_NUSCENES
    if variant == "sweeps":
        return _build_sweeps(output, root)
    return _build_realtime(variant, output, raw_rows, root)
