"""Run-local L1 golden observation format for MindDrive.

The capture code observes the released model call; it never recomputes actions
or trajectories.  Data-bearing JSON artifacts are intentionally kept in
``runs/`` because the Bench2Drive license forbids redistributing derivatives.
"""

import hashlib
import json
import math
from pathlib import Path


SCHEMA_VERSION = "minddrive_l1_capture_v1"
CAPTURE_METHOD = "native_test_pipeline_wrapper_not_format_only"
TRAJECTORY_ATOL = 1e-5
TRAJECTORY_RTOL = 1e-5


def _is_tensor(value):
    return hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "dtype")


def _tensor_fingerprint(value):
    value = value.detach().cpu().contiguous()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest(),
    }


def fingerprint_tree(value):
    """Return stable fingerprints for every tensor leaf in a collated value."""
    leaves = []

    def visit(current, path):
        if _is_tensor(current):
            leaves.append({"path": path, **_tensor_fingerprint(current)})
        elif current.__class__.__name__ == "DataContainer":
            visit(current.data, path + ".data")
        elif isinstance(current, dict):
            for key in sorted(current):
                visit(current[key], "%s.%s" % (path, key))
        elif isinstance(current, (list, tuple)):
            for index, item in enumerate(current):
                visit(item, "%s[%d]" % (path, index))

    visit(value, "root")
    encoded = json.dumps(leaves, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"leaves": leaves, "sha256": hashlib.sha256(encoded).hexdigest()}


def input_observation(batch):
    return {
        "image": fingerprint_tree(batch["img"]),
        "tokens": fingerprint_tree(batch["input_ids"]),
    }


def _plain(value):
    if _is_tensor(value):
        return value.detach().float().cpu().tolist()
    if hasattr(value, "item"):
        return value.item()
    return value


def project_output(result):
    """Project released ``model(data, return_loss=False)`` output without re-deriving it."""
    if not isinstance(result, list) or len(result) != 1:
        raise ValueError("MindDrive L1 expects one released result per batch")
    pts_bbox = result[0].get("pts_bbox", {})
    required = ("ego_fut_preds", "speed_value", "path_value")
    missing = [name for name in required if name not in pts_bbox]
    if missing:
        raise ValueError("released output missing L1 fields: %s" % ", ".join(missing))
    projected = {
        "trajectory": _plain(pts_bbox["ego_fut_preds"]),
        "meta_action": {
            "speed_value": _plain(pts_bbox["speed_value"]),
            "path_value": _plain(pts_bbox["path_value"]),
        },
    }
    if "pw_ego_fut_pred" in pts_bbox:
        projected["path_trajectory"] = _plain(pts_bbox["pw_ego_fut_pred"])
    return projected


def write_artifact(path, *, provenance, records):
    payload = {
        "schema_version": SCHEMA_VERSION,
        "capture_method": CAPTURE_METHOD,
        "provenance": provenance,
        "records": records,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded + b"\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _numbers_equal(left, right, path, mismatches, *, atol, rtol):
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if not math.isclose(float(left), float(right), abs_tol=atol, rel_tol=rtol):
            mismatches.append({"field": path, "native": left, "adapter": right})
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            mismatches.append({"field": path + ".length", "native": len(left), "adapter": len(right)})
            return
        for index, (native, adapter) in enumerate(zip(left, right)):
            _numbers_equal(native, adapter, "%s[%d]" % (path, index), mismatches,
                           atol=atol, rtol=rtol)
        return
    if left != right:
        mismatches.append({"field": path, "native": left, "adapter": right})


def compare_artifacts(native, adapter, *, atol=TRAJECTORY_ATOL, rtol=TRAJECTORY_RTOL):
    """Compare L1 artifacts: inputs/actions exact; numeric trajectories within tolerance."""
    native_by_index = {row["dataset_index"]: row for row in native["records"]}
    adapter_by_index = {row["dataset_index"]: row for row in adapter["records"]}
    mismatches = []
    if sorted(native_by_index) != sorted(adapter_by_index):
        mismatches.append({"field": "dataset_indices", "native": sorted(native_by_index),
                           "adapter": sorted(adapter_by_index)})
    for index in sorted(set(native_by_index) & set(adapter_by_index)):
        left, right = native_by_index[index], adapter_by_index[index]
        prefix = "records[%s]" % index
        for name in ("sample", "input"):
            if left[name] != right[name]:
                mismatches.append({"field": prefix + "." + name, "native": left[name],
                                   "adapter": right[name]})
        if left["output"]["meta_action"] != right["output"]["meta_action"]:
            mismatches.append({"field": prefix + ".output.meta_action",
                               "native": left["output"]["meta_action"],
                               "adapter": right["output"]["meta_action"]})
        for name in ("trajectory", "path_trajectory"):
            if name in left["output"] or name in right["output"]:
                _numbers_equal(left["output"].get(name), right["output"].get(name),
                               prefix + ".output." + name, mismatches, atol=atol, rtol=rtol)
    return {"valid": not mismatches, "atol": atol, "rtol": rtol, "mismatches": mismatches}
