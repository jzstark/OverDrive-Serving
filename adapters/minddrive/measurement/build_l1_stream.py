"""Build a gitignored MindDrive L1 replay stream from released smoke infos."""

import argparse
import hashlib
import pickle

from avh.stream import stream_hash, write_file_stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infos", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stream-id", default="minddrive_open_loop_l1_smoke8")
    parser.add_argument("--purpose", default="M4b L1 adapter/driver wiring only; not a source-time or quality evaluation")
    args = parser.parse_args()

    with open(args.infos, "rb") as fh:
        infos = pickle.load(fh)
    if not infos:
        raise ValueError("MindDrive infos is empty")
    if any(info.get("timestamp") is not None for info in infos):
        raise ValueError("timestamp is available; this L1-only builder must not discard source time")

    frames = []
    for dataset_index, info in enumerate(infos):
        frames.append({
            "frame_id": dataset_index,
            "t_source_ms": None,
            "source_seq": dataset_index,
            "scene_id": info["folder"],
            "observation_start_ms": None,
            "observation_end_ms": None,
            "prediction_anchor_ms": None,
            "target_horizons_ms": [],
            "sensor_refs": [],
            "history_refs": [],
            "uses_future_context": False,
            "ego_state": {},
            "nav": {},
            "extras": {"minddrive": {"dataset_index": dataset_index,
                                        "frame_idx": int(info["frame_idx"])}},
        })
    with open(args.infos, "rb") as fh:
        infos_sha256 = hashlib.sha256(fh.read()).hexdigest()
    metadata = {
        "stream_id": args.stream_id,
        "dataset": "Bench2Drive-Mini / Chat-B2D processed infos",
        "revision": "MindDrive@1a4085da",
        "nominal_source_hz": None,
        "source_time_unit": "unavailable",
        "source_time_unavailable": True,
        "stream_hash": stream_hash(frames),
        "purpose": args.purpose,
        "split_definition": {"infos_sha256": infos_sha256, "count": len(frames)},
    }
    write_file_stream(args.output, metadata, frames)


if __name__ == "__main__":
    main()
