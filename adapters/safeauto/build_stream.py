"""Build a SafeAuto BDD-X offline-eval stream without inventing source time."""

import json
import re
from collections import defaultdict
from pathlib import Path

from avh.stream import stream_hash, write_file_stream

from .retrieval_inputs import retrieval_signal
from .retrieval_predicate import retrieval_predicate_vector


DEFAULT_UPSTREAM = Path("~/Code/overdrive_upstream/SafeAuto").expanduser()
def _clip_key(video):
    match = re.match(r"(.+)_([0-9]+)\.mp4$", Path(video).name)
    if not match:
        raise ValueError("BDD-X clip filename lacks expected opaque suffix: %s" % video)
    return match.group(1), int(match.group(2))


def build(output_root, *, upstream_root=DEFAULT_UPSTREAM, extraction_path=None, vectorize=None,
          sample_ids=None, stream_name="bddx_offline_eval"):
    """Build one clip-per-request stream; no suffix is interpreted as time."""
    upstream = Path(upstream_root).expanduser().resolve()
    if extraction_path is None:
        raise FileNotFoundError("requires completed extraction_bddx_eval.json")
    extraction_path = Path(extraction_path).expanduser()
    if not extraction_path.is_file():
        raise FileNotFoundError("requires completed extraction_bddx_eval.json")
    conversations = json.loads((upstream / "data/conversation/bddx/conversation_bddx_eval.json").read_text())
    extraction = {str(row["id"]): row for row in json.loads(extraction_path.read_text())}
    vectorize = vectorize or retrieval_predicate_vector
    selected = None if sample_ids is None else {str(sample_id) for sample_id in sample_ids}
    if stream_name not in ("bddx_offline_eval", "bddx_clip_golden"):
        raise ValueError("SafeAuto stream_name must be bddx_offline_eval or bddx_clip_golden")
    if stream_name == "bddx_clip_golden" and not selected:
        raise ValueError("bddx_clip_golden requires explicit sample_ids")
    grouped = defaultdict(list)
    for row in conversations:
        sample_id = str(row["id"])
        if selected is not None and sample_id not in selected:
            continue
        if sample_id not in extraction:
            raise ValueError("missing completed extraction for eval id %s" % sample_id)
        video = row["video"][0]
        drive, suffix = _clip_key(video)
        grouped[drive].append((suffix, video, row, extraction[sample_id]))
    if selected is not None:
        missing = selected - {str(row["id"]) for rows in grouped.values() for _, _, row, _ in rows}
        if missing:
            raise ValueError("requested SafeAuto sample ids absent from eval/extraction: %s" % sorted(missing))

    frames = []
    for drive in sorted(grouped):
        for ordinal, (suffix, video, row, extracted) in enumerate(sorted(grouped[drive])):
            predicate = vectorize(extracted)
            if len(predicate) != 36:
                raise ValueError("BDD-X retrieval predicate must have 36 values, got %d" % len(predicate))
            video_path = Path(video)
            if not video_path.is_absolute():
                video_path = upstream / video_path
            if not video_path.is_file():
                raise FileNotFoundError(video_path)
            frames.append({
                "frame_id": len(frames), "t_source_ms": None, "source_seq": ordinal,
                "scene_id": drive, "observation_start_ms": None, "observation_end_ms": None,
                "prediction_anchor_ms": None, "target_horizons_ms": [],
                "sensor_refs": [{"modality": "video", "sensor_id": "CAM_FRONT",
                                 "path": str(video_path), "t_source_ms": None,
                                 "frame_transform": None, "valid": True}],
                "history_refs": [], "uses_future_context": False, "ego_state": {}, "nav": {},
                "extras": {
                    "sample_id": str(row["id"]), "source_time_status": "unavailable",
                    "safeauto_retrieval": {"signal": retrieval_signal(row["conversations"][0]["value"]),
                                            "predicate": predicate},
                    "opaque_clip_suffix": suffix,
                },
            })
    metadata = {
        "stream_id": "safeauto/" + stream_name.replace("_", "-"), "dataset": "SafeAuto-BDDX",
        "revision": "SafeAuto@a77e172", "nominal_source_hz": None,
        "source_time_unit": "unavailable", "source_time_unavailable": True,
        "stream_hash": stream_hash(frames), "purpose": "m4_safeauto_clip_level_system_and_evaluator",
        "split_definition": {
            "conversation": "conversation_bddx_eval.json", "sample_count": len(frames),
            "ordering": "drive-id then opaque clip suffix; suffix is not interpreted as time",
            "source_time": "unavailable in SafeAuto processed release; D32 blocks staleness/Hz/overlap/F3",
            "extraction": str(extraction_path.resolve()),
            "selection": "all eval clips" if selected is None else sorted(selected),
        },
    }
    output = Path(output_root).expanduser() / "safeauto" / stream_name
    write_file_stream(output, metadata, frames)
    return output
