"""Build the M3 SimLingo stream from the released CARLA driving records.

The released measurement files do not carry a wall-clock timestamp.  The
upstream agent saves every fifth 20 Hz CARLA tick, so the FrameStream timeline
uses that documented 4 Hz capture cadence while retaining the missing source
timestamp as ``None`` in provenance.
"""

import gzip
import json
from pathlib import Path

from avh.stream import stream_hash, write_file_stream


DEFAULT_SOURCE_ROOT = Path("~/overdrive_data/datasets/simlingo_m3_source").expanduser()
DEFAULT_ROUTE = "Town13_Rep0_2157_route0_01_11_12_49_08"
SOURCE_HZ = 4.0
SOURCE_DT_MS = 1000.0 / SOURCE_HZ
HIST_LEN = 1
PRED_LEN = 11
SKIP_FIRST_N_FRAMES = 10
CAMERA_WIDTH = 1024
CAMERA_HEIGHT = 512
CAMERA_FOV_DEG = 110.0


def _route_dir(source_root, route_name):
    root = Path(source_root).expanduser()
    matches = sorted(root.glob("data/simlingo/*/*/*/%s" % route_name))
    if len(matches) != 1:
        raise FileNotFoundError("未唯一找到 SimLingo route %s（matches=%d）" %
                                (route_name, len(matches)))
    return matches[0]


def _measurement(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _prompt(measurement):
    """The upstream evaluation loader's deterministic target-point prompt."""
    speed = round(float(measurement["speed"]), 1)
    return "Current speed: %s m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. Predict the waypoints." % speed


def _frame(route, seq, frame_id):
    measurement_path = route / "measurements" / ("%04d.json.gz" % seq)
    image_path = route / "rgb" / ("%04d.jpg" % seq)
    if not measurement_path.is_file() or not image_path.is_file():
        raise FileNotFoundError("SimLingo frame %04d 缺少 measurement 或 rgb" % seq)
    record = _measurement(measurement_path)
    t_ms = seq * SOURCE_DT_MS
    target_points = [record["target_point"], record["target_point_next"]]
    prompt = _prompt(record)
    return {
        "frame_id": frame_id,
        "t_source_ms": t_ms,
        "source_seq": seq,
        "scene_id": route.name,
        "observation_start_ms": t_ms,
        "observation_end_ms": t_ms,
        "prediction_anchor_ms": t_ms,
        "target_horizons_ms": [SOURCE_DT_MS * i for i in range(1, 11)],
        "sensor_refs": [{
            "modality": "camera", "sensor_id": "CAM_FRONT", "path": str(image_path),
            "t_source_ms": t_ms, "frame_transform": None, "valid": True,
        }],
        "history_refs": [],
        "uses_future_context": False,
        "ego_state": {"speed_mps": record["speed"]},
        "nav": {"target_point": record["target_point"],
                "target_point_next": record["target_point_next"],
                "command": record["command"], "next_command": record["next_command"]},
        "extras": {
            "driving_input": {
                "measurement_path": str(measurement_path),
                "measurement_timestamp": record.get("timestamp"),
                "measurement_timestamp_status": "absent_in_released_record",
                "history_len": HIST_LEN,
                "current_speed_mps": record["speed"],
                "target_points": target_points,
                "prompt": prompt,
                "camera": {
                    "width": CAMERA_WIDTH, "height": CAMERA_HEIGHT,
                    "fov_deg": CAMERA_FOV_DEG,
                    "intrinsics_source": "upstream get_camera_intrinsics(W,H,110)",
                    "extrinsics_source": "upstream get_camera_extrinsics()",
                },
            },
            "prompt": prompt,
            "route_dir": str(route),
            "measurement_fields": record,
        },
    }


def _route_frames(route, start_frame_id):
    """一个 route 的 loader-eligible 连续帧（scene_id=route.name），frame_id 从 start_frame_id 起。"""
    n_saved = len(list((route / "measurements").glob("*.json.gz")))
    stop = n_saved - PRED_LEN - HIST_LEN - 1
    if stop <= SKIP_FIRST_N_FRAMES:
        raise ValueError("route %s 帧数 %d 不足 loader 连续样本要求" % (route.name, n_saved))
    frames = [_frame(route, seq, start_frame_id + i)
              for i, seq in enumerate(range(SKIP_FIRST_N_FRAMES, stop))]
    return frames


def build_split(role, route_names, output_root, *, source_root=DEFAULT_SOURCE_ROOT,
                selection_ref="D59 candidate C (seed 20260810 shuffle)",
                audit="manifests/m6_simlingo_route_audit.yaml"):
    """M6 SimLingo split 流（多 route，每 route 一个 scene）。**只索引不运行模型**。

    机械构建：把 candidate C 选中的 `route_names`（按给定顺序，通常已按 route index 排序）逐 route
    展开 loader-eligible 连续帧，跨 route 顺接 frame_id，scene 边界落在 route 变化处。写 stream.yaml +
    manifest.parquet；不加载模型、不产生任何输出。
    """
    if role not in ("calibration", "dev", "test"):
        raise ValueError("role 必须为 calibration/dev/test，收到 %r" % role)
    frames = []
    for route_name in route_names:
        frames.extend(_route_frames(_route_dir(source_root, route_name), len(frames)))
    metadata = {
        "stream_id": "simlingo/m6-%s" % role,
        "dataset": "RenzKa/simlingo",
        "revision": "796abab62acaddb6183d0d01c9b43a622c5c58c8",
        "nominal_source_hz": SOURCE_HZ,
        "source_time_unit": "ms",
        "source_time_unavailable": False,
        "stream_hash": stream_hash(frames),
        "purpose": "m6_simlingo_%s_split" % role,
        "split_definition": {
            "role": role,
            "selection": selection_ref,
            "observation_audit": audit,
            "route_count": len(route_names),
            "route_ids": list(route_names),
            "town": "Town13", "weather_config": "random_weather_seed_2_balanced_150",
            "archive": "data_simlingo_validation_1_scenario_routes_validation_random_weather_seed_2_balanced_150_chunk_003.tar.gz",
            "source_timestamp": "t_source_ms=source_seq*250 ms from upstream 20 Hz/data_save_freq=5",
            "hist_len": HIST_LEN, "pred_len": PRED_LEN, "camera": "official front RGB only",
            "boundary": "built (indexed) not run; test split model NOT executed (D58/D59)",
        },
    }
    output = Path(output_root).expanduser() / "simlingo" / ("m6-" + role)
    write_file_stream(output, metadata, frames)
    return output, len(frames)


def build(variant, output_root, *, source_root=DEFAULT_SOURCE_ROOT, route_name=DEFAULT_ROUTE):
    """Write one short, contiguous, official-loader-compatible M3 stream."""
    if variant != "mini":
        raise ValueError("SimLingo 当前只定义 mini variant，不接受 %r" % variant)
    route = _route_dir(source_root, route_name)
    n_saved = len(list((route / "measurements").glob("*.json.gz")))
    # Match BaseDataset's eligibility bounds: range(skip, n - pred_len - hist_len - 1).
    stop = n_saved - PRED_LEN - HIST_LEN - 1
    if stop <= SKIP_FIRST_N_FRAMES:
        raise ValueError("route 帧数 %d 不足 SimLingo loader 的连续样本要求" % n_saved)
    frames = [_frame(route, seq, frame_id)
              for frame_id, seq in enumerate(range(SKIP_FIRST_N_FRAMES, stop))]
    metadata = {
        "stream_id": "simlingo/m3-mini",
        "dataset": "RenzKa/simlingo",
        "revision": "796abab62acaddb6183d0d01c9b43a622c5c58c8",
        "nominal_source_hz": SOURCE_HZ,
        "source_time_unit": "ms",
        "source_time_unavailable": False,
        "stream_hash": stream_hash(frames),
        "purpose": "m3_mini_golden_and_ab_calibration",
        "split_definition": {
            "archive": "data_simlingo_validation_1_scenario_routes_validation_random_weather_seed_2_balanced_150_chunk_003.tar.gz",
            "route": route.name,
            "route_result": "score_composed=100, num_infractions=0",
            "selection": "shortest continuous released validation route; loader-eligible contiguous frames",
            "source_timestamp": "absent in released measurement JSON; t_source_ms=source_seq*250 ms from upstream 20 Hz/data_save_freq=5",
            "hist_len": HIST_LEN,
            "pred_len": PRED_LEN,
            "camera": "official front RGB only",
        },
    }
    output = Path(output_root).expanduser() / "simlingo" / variant
    write_file_stream(output, metadata, frames)
    return output
