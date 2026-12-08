"""FrameStream（spec §3.1）。

M0a 只需要**合成流**：固定图片重复 / 纯噪声，用于调试与测量开销隔离。真实数据集的
stream 构建脚本随各负载在 M1/M3/M4 加入，读的是同一份 ``stream.yaml`` +
``manifest.parquet`` 格式。
"""

import hashlib
import json
from pathlib import Path


STREAM_REQUIRED = (
    "stream_id", "dataset", "revision", "nominal_source_hz", "source_time_unit",
    "source_time_unavailable", "stream_hash", "purpose", "split_definition",
)
FRAME_REQUIRED = (
    "frame_id", "t_source_ms", "source_seq", "scene_id", "observation_start_ms",
    "observation_end_ms", "prediction_anchor_ms", "target_horizons_ms", "sensor_refs",
    "history_refs", "uses_future_context", "ego_state", "nav", "extras",
)


def synthetic_stream(
    n_frames,
    *,
    source_hz=10.0,
    scene_len=None,
    stream_id="synthetic",
    sensor_path=None,
):
    """生成 n_frames 条 §3.1 形状的帧记录。

    ``scene_len`` 给定时按其切分 scene——driver 会在场景边界发 ``scene_reset``。
    ``sensor_path`` 为 None 时 sensor_refs 为空（纯合成，不碰磁盘）。
    """
    dt_ms = 1000.0 / source_hz
    frames = []
    for i in range(n_frames):
        t_ms = i * dt_ms
        scene_idx = 0 if not scene_len else i // scene_len
        frames.append(
            {
                "frame_id": i,
                "t_source_ms": t_ms,
                "source_seq": i,
                "scene_id": "%s-scene-%d" % (stream_id, scene_idx),
                "observation_start_ms": t_ms,
                "observation_end_ms": t_ms,
                "prediction_anchor_ms": t_ms,
                "target_horizons_ms": [500.0, 1000.0],
                "sensor_refs": (
                    []
                    if sensor_path is None
                    else [
                        {
                            "modality": "camera",
                            "sensor_id": "CAM_FRONT",
                            "path": str(sensor_path),
                            "t_source_ms": t_ms,
                            "frame_transform": None,
                            "valid": True,
                        }
                    ]
                ),
                "history_refs": [],
                "uses_future_context": False,
                "ego_state": {"speed_mps": 5.0},
                "nav": {},
                "extras": {},
            }
        )
    return {
        "stream_id": stream_id,
        "dataset": "synthetic",
        "revision": None,
        "nominal_source_hz": source_hz,
        "source_time_unit": "ms",
        "source_time_unavailable": False,
        "stream_hash": None,
        "purpose": "harness_selftest",
        "split_definition": None,
        "frames": frames,
    }


def sensor_paths(frame):
    return [r["path"] for r in frame.get("sensor_refs", [])]


def stream_hash(frames):
    """给 manifest 内容一个稳定哈希，传感器文件本身仍由 validator 单独检查。"""
    blob = json.dumps(frames, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def load_file_stream(stream_dir):
    """读 ``stream.yaml`` 与 ``manifest.parquet``，转换为 driver 使用的 dict。"""
    import pyarrow.parquet as pq
    import yaml
    root = Path(stream_dir)
    with (root / "stream.yaml").open(encoding="utf-8") as fh:
        meta = yaml.safe_load(fh)
    frames = pq.read_table(root / "manifest.parquet").to_pylist()
    for frame in frames:
        for name in ("ego_state", "nav", "extras"):
            if isinstance(frame.get(name), str):
                frame[name] = json.loads(frame[name])
    return {**meta, "frames": frames}


def write_file_stream(stream_dir, metadata, frames):
    """写 file stream，并把自由形态 dict 编成 JSON 列避免空 struct 无法落 Parquet。

    driver 读取时会无损还原这些列；其余字段保持 Parquet 的结构化列表/标量类型。
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    stored = []
    for frame in frames:
        row = dict(frame)
        for name in ("ego_state", "nav", "extras"):
            row[name] = json.dumps(row[name], ensure_ascii=False, sort_keys=True)
        stored.append(row)
    root = Path(stream_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "stream.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(metadata, fh, allow_unicode=True, sort_keys=False)
    pq.write_table(pa.Table.from_pylist(stored), root / "manifest.parquet")


def feasibility_subset(source_dir, output_dir, n_frames):
    """从已验证 stream 派生短 feasibility-only 的单 scene 连续前缀。"""
    source = load_file_stream(source_dir)
    require_source_time(source, "feasibility subset / temporal-overlap analysis")
    if n_frames < 2:
        raise ValueError("feasibility subset 至少需要 2 帧以验证跨帧干预")
    scene = source["frames"][0]["scene_id"]
    frames = [dict(f) for f in source["frames"] if f["scene_id"] == scene][:n_frames]
    if len(frames) < n_frames:
        raise ValueError("首个 scene 只有 %d 帧，不足请求的 %d" % (len(frames), n_frames))
    for i, frame in enumerate(frames):
        frame["frame_id"] = i
    metadata = {key: source[key] for key in STREAM_REQUIRED}
    metadata.update({
        "stream_id": "%s/feasibility-%d" % (source["stream_id"], n_frames),
        "stream_hash": stream_hash(frames), "purpose": "m2_feasibility_only",
        "split_definition": {"parent_stream_hash": source["stream_hash"], "scene_id": scene,
                             "n_frames": n_frames, "selection": "first_contiguous_scene_prefix"},
    })
    write_file_stream(output_dir, metadata, frames)
    return Path(output_dir)


def subset_by_scenes(source, output_dir, scene_ids, *, stream_id, purpose, split_definition):
    """从已加载 source stream 过滤出 ``scene_ids`` 的帧（每 scene 内按 source_seq 保序），
    重排 frame_id 连续，写子流。返回 (Path, actual_scene_ids, stream_hash)。exact-set 校验由调用方做。"""
    want = set(scene_ids)
    frames = [dict(f) for f in source["frames"] if f["scene_id"] in want]
    frames.sort(key=lambda f: (f["scene_id"], f.get("source_seq") or 0))
    for i, frame in enumerate(frames):
        frame["frame_id"] = i
    actual = sorted({f["scene_id"] for f in frames})
    meta = {key: source[key] for key in STREAM_REQUIRED if key in source}
    meta.update({"stream_id": stream_id, "purpose": purpose,
                 "stream_hash": stream_hash(frames), "split_definition": split_definition})
    write_file_stream(output_dir, meta, frames)
    return Path(output_dir), actual, meta["stream_hash"]


def repeat_file_stream(source_dir, output_dir, repetitions, *, stream_id, purpose,
                       split_definition):
    """将一个已存在 file stream 重复为独立 logical scenes。

    这是 supervisor/liveness 的 observed-only 长程诊断工具：它复用已有物理观测，
    不可被标为新的 dataset sample 或 prospective test。每一轮重编号 frame/source
    sequence，并平移所有 source-time 字段，避免时间语义或 scene 生命周期相互重叠。
    """
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("repetitions 必须为正整数")
    source = load_file_stream(source_dir)
    # M6's older observed mini ledger predates the explicit boolean field.  Its
    # frames carry complete millisecond timestamps, so normalize only legacy
    # null to false in this derived artifact; an explicit true still refuses.
    if source.get("source_time_unavailable") is None:
        source["source_time_unavailable"] = False
    require_source_time(source, "repeated observed liveness stream")
    original = source["frames"]
    if not original:
        raise ValueError("source stream 为空")
    times = [f["t_source_ms"] for f in original]
    period_ms = max(times) - min(times) + 1000.0 / source["nominal_source_hz"]
    frames = []
    for repeat in range(repetitions):
        offset = repeat * period_ms
        for original_frame in original:
            frame = dict(original_frame)
            frame["frame_id"] = len(frames)
            frame["source_seq"] = len(frames)
            frame["scene_id"] = "%s__repeat%02d" % (original_frame["scene_id"], repeat)
            for field in ("t_source_ms", "observation_start_ms", "observation_end_ms",
                          "prediction_anchor_ms"):
                frame[field] = original_frame[field] + offset
            refs = []
            for ref in original_frame.get("sensor_refs", []):
                copied = dict(ref)
                copied["t_source_ms"] = ref["t_source_ms"] + offset
                refs.append(copied)
            frame["sensor_refs"] = refs
            extras = dict(original_frame.get("extras") or {})
            extras.update({"repeated_observed_source_frame_id": original_frame["frame_id"],
                           "repeated_observed_source_scene_id": original_frame["scene_id"],
                           "repeated_observed_repeat": repeat})
            frame["extras"] = extras
            frames.append(frame)
    metadata = {key: source[key] for key in STREAM_REQUIRED}
    metadata.update({"stream_id": stream_id, "stream_hash": stream_hash(frames),
                     "purpose": purpose, "split_definition": split_definition})
    write_file_stream(output_dir, metadata, frames)
    return Path(output_dir), metadata["stream_hash"]


def source_time_capabilities(stream):
    """Declare the analyses a stream may support; missing metadata is an error."""
    unavailable = stream.get("source_time_unavailable")
    if not isinstance(unavailable, bool):
        raise ValueError("stream 必须显式声明 source_time_unavailable: true|false")
    available = not unavailable
    return {
        "source_time": available,
        "staleness": available,
        "nominal_source_hz": available,
        "temporal_overlap": available,
        "f3_temporal_redundancy": available,
    }


def require_source_time(stream, purpose):
    if not source_time_capabilities(stream)["source_time"]:
        raise ValueError(
            "%s 被拒绝：stream source_time_unavailable=true；不得产出 staleness、"
            "source Hz、temporal-overlap 或 F3 结论" % purpose
        )


def validate_stream(stream, *, check_files=True):
    """校验 §3.1 的时间语义，返回问题列表；调用方决定是否将其变成 CLI 失败。

    同一 scene 的不同 sensor 允许有相同时间戳。重复物理观测只按
    ``(scene_id, sensor_id)`` 分组判定，符合 D6 的通用规则。
    """
    errors = []
    missing = [name for name in STREAM_REQUIRED if name not in stream]
    if missing:
        errors.append("stream.yaml 缺字段: %s" % ", ".join(missing))
    try:
        unavailable = not source_time_capabilities(stream)["source_time"]
    except ValueError as error:
        errors.append(str(error))
        unavailable = False
    if unavailable:
        if stream.get("nominal_source_hz") is not None:
            errors.append("source_time_unavailable stream 的 nominal_source_hz 必须为 null")
        if stream.get("source_time_unit") != "unavailable":
            errors.append("source_time_unavailable stream 的 source_time_unit 必须为 unavailable")
    elif stream.get("nominal_source_hz") is None or stream.get("nominal_source_hz") <= 0:
        errors.append("有 source time 的 stream 必须有正的 nominal_source_hz")
    frames = stream.get("frames", [])
    previous_frame_id = None
    seen_sensor_times = set()
    scene_last = {}

    for pos, frame in enumerate(frames):
        prefix = "frame[%d]" % pos
        missing = [name for name in FRAME_REQUIRED if name not in frame]
        if missing:
            errors.append("%s 缺字段: %s" % (prefix, ", ".join(missing)))
            continue
        frame_id = frame["frame_id"]
        if previous_frame_id is not None and frame_id != previous_frame_id + 1:
            errors.append("%s frame_id 必须连续递增" % prefix)
        previous_frame_id = frame_id

        start = frame["observation_start_ms"]
        end = frame["observation_end_ms"]
        anchor = frame["prediction_anchor_ms"]
        if unavailable:
            time_fields = ("t_source_ms", "observation_start_ms", "observation_end_ms",
                           "prediction_anchor_ms")
            if any(frame[name] is not None for name in time_fields):
                errors.append("%s source_time_unavailable 时所有 source-time fields 必须为 null" % prefix)
            if frame["target_horizons_ms"]:
                errors.append("%s source_time_unavailable 时 target_horizons_ms 必须为空" % prefix)
            if any(ref.get("t_source_ms") is not None
                   for ref in frame["sensor_refs"] + frame["history_refs"]):
                errors.append("%s source_time_unavailable 时引用不得携带 source time" % prefix)
        elif start > end or end > anchor:
            errors.append("%s observation/anchor 时间顺序错误" % prefix)
        if frame["uses_future_context"]:
            errors.append("%s uses_future_context 必须为 false" % prefix)
        if not unavailable and any(ref.get("t_source_ms", anchor) > anchor
                                   for ref in frame["sensor_refs"] + frame["history_refs"]):
            errors.append("%s 含晚于 prediction_anchor 的引用" % prefix)
        if any(h <= 0 for h in frame["target_horizons_ms"]):
            errors.append("%s target_horizons_ms 必须为正数" % prefix)

        if not unavailable:
            scene = frame["scene_id"]
            source_time = frame["t_source_ms"]
            if scene in scene_last and source_time <= scene_last[scene]:
                errors.append("%s 在 scene 内 t_source_ms 必须严格递增" % prefix)
            scene_last[scene] = source_time
            for sensor in frame["sensor_refs"]:
                sensor_id = sensor.get("sensor_id")
                t_sensor = sensor.get("t_source_ms")
                key = (scene, sensor_id, t_sensor)
                if key in seen_sensor_times:
                    errors.append("%s 重复物理观测: %r" % (prefix, key))
                seen_sensor_times.add(key)
        for sensor in frame["sensor_refs"]:
            path = sensor.get("path")
            if check_files and sensor.get("valid", True) and (not path or not Path(path).is_file()):
                errors.append("%s 传感器文件不存在: %s" % (prefix, path))

    expected_hash = stream.get("stream_hash")
    if expected_hash and expected_hash != stream_hash(frames):
        errors.append("stream_hash 与 manifest.parquet 不一致")
    return errors
