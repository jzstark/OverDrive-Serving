"""Run-local L2 (closed-loop ``run_step``) golden observation format for MindDrive.

Layer 2 of the D41 three-layer golden: observe the released
``MinddriveAgent.run_step`` path — the model input batch it builds, the released
``model(data, return_loss=False)`` output, the *necessary* PID controller state
carried across ticks, and the final ``carla.VehicleControl`` — then compare a
replay against the adapter.  The observer never recomputes actions, trajectories,
or control; it only records what the released code produced (see ``capture_l2``).

Data-bearing JSON artifacts stay in ``runs/`` (Bench2Drive license forbids
redistributing derivatives), so Git keeps only code, schema, and artifact SHA.
"""

import hashlib
import json
import os
from itertools import combinations
from pathlib import Path

from .l1 import _is_tensor, _plain, fingerprint_tree  # reuse pure helpers only

SCHEMA_VERSION_V1 = "minddrive_l2_capture_v1"
CAPTURE_METHOD_V1 = "native_run_step_observer_not_reimplemented"
SCHEMA_VERSION_V2 = "minddrive_l2_capture_v2"
CAPTURE_METHOD_V2 = "native_run_step_observer_with_replay_sidecar_not_reimplemented"
# New captures use v2.  v1 remains readable historical wiring evidence only.
SCHEMA_VERSION = SCHEMA_VERSION_V2
CAPTURE_METHOD = CAPTURE_METHOD_V2
CONTROL_ATOL = 1e-5
CONTROL_RTOL = 1e-5


def controller_state_snapshot(pidcontroller):
    """Snapshot the PID memory carried across ticks (the replay-necessary state).

    ``PIDController`` (team_code/pid_controller_de.py) holds a ``turn_controller``
    and ``speed_controller``, each a ``PID`` with a ``_window`` deque of past
    errors driving its integral/derivative term.  That deque is the state a
    faithful replay must start from; everything else in a tick is recomputed from
    the observed inputs.
    """
    def window(pid):
        return [float(v) for v in list(getattr(pid, "_window"))]
    return {
        "turn_window": window(pidcontroller.turn_controller),
        "speed_window": window(pidcontroller.speed_controller),
    }


def _plainval(value):
    """Robustly convert a tensor / numpy array / scalar to plain JSON-able data.

    ``l1._plain`` calls ``.item()`` on non-tensors, which raises on multi-element
    numpy arrays such as ``local_command_xy`` (shape (2,)); this handles arrays."""
    if _is_tensor(value):
        return value.detach().float().cpu().tolist()
    if hasattr(value, "tolist"):        # numpy arrays
        return value.tolist()
    if hasattr(value, "item"):          # numpy scalars
        try:
            return value.item()
        except (ValueError, TypeError):
            return value
    return value


def input_observation(batch):
    """Fingerprint the model input batch built inside ``run_step`` (pre-forward)."""
    obs = {
        "image": fingerprint_tree(batch["img"]),
        "tokens": fingerprint_tree(batch["input_ids"]),
    }
    # can_bus / command steer the released model and are part of the tick input.
    if "can_bus" in batch:
        obs["can_bus"] = fingerprint_tree(batch["can_bus"])
    if "command" in batch:
        obs["command"] = fingerprint_tree(batch["command"])
    return obs


def project_output(result):
    """Project released closed-loop ``model(...)`` output without re-deriving it.

    ``run_step`` reads ``pts_bbox['ego_fut_preds']`` (out_truck) and
    ``pts_bbox['pw_ego_fut_pred']`` (out_truck_path); ``speed_value``/``path_value``
    carry the meta-action when present.
    """
    if not isinstance(result, list) or len(result) != 1:
        raise ValueError("MindDrive L2 expects one released result per tick")
    pts_bbox = result[0].get("pts_bbox", {})
    for name in ("ego_fut_preds", "pw_ego_fut_pred"):
        if name not in pts_bbox:
            raise ValueError("released run_step output missing L2 field: %s" % name)
    projected = {
        "trajectory": _plain(pts_bbox["ego_fut_preds"]),          # out_truck
        "path_trajectory": _plain(pts_bbox["pw_ego_fut_pred"]),   # out_truck_path
    }
    meta = {}
    for name in ("speed_value", "path_value"):
        if name in pts_bbox:
            meta[name] = _plain(pts_bbox[name])
    if meta:
        projected["meta_action"] = meta
    return projected


def tick_record(step, *, model_input, model_output, controller_input,
                controller_state, control, replay_payload=None):
    """Assemble one observed tick record (all fields observed, none recomputed)."""
    record = {
        "step": int(step),
        "input": input_observation(model_input),
        "output": project_output(model_output),
        "controller_input": {
            "speed": _plainval(controller_input["speed"]),
            "local_command_xy": _plainval(controller_input["local_command_xy"]),
        },
        "controller_state": controller_state,   # PID windows BEFORE this tick's control
        "control": {
            "steer": _plainval(control["steer"]),
            "throttle": _plainval(control["throttle"]),
            "brake": _plainval(control["brake"]),
        },
    }
    if replay_payload is not None:
        record["replay_payload"] = replay_payload
    return record


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_replay_payload(capture_path, step, *, model_input, controller_input,
                         controller_state):
    """Write one opaque, run-local replay input sidecar and return its JSON ref.

    ``torch.save`` preserves MindDrive's real MMCV ``DataContainer`` batch without
    inventing a JSON representation.  The payload is intentionally gitignored;
    only its relative path and content hash enter the public JSON capture.
    """
    import torch

    capture_path = Path(capture_path)
    sidecar_dir = capture_path.parent / (capture_path.name + ".replay_payloads")
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    target = sidecar_dir / ("tick_%06d.pt" % int(step))
    temporary = target.with_suffix(".pt.tmp")
    if target.exists():
        raise FileExistsError("refusing to overwrite replay payload: %s" % target)
    torch.save({
        "model_input": model_input,
        "controller_input": controller_input,
        "controller_state": controller_state,
    }, temporary)
    os.replace(temporary, target)
    return {
        "format": "torch_save_raw_run_step_inputs_v1",
        "path": str(target.relative_to(capture_path.parent)),
        "sha256": _sha256(target),
    }


def replay_payload_path(capture_path, reference):
    """Resolve a sidecar ref beneath its capture directory (no path traversal)."""
    root = Path(capture_path).parent.resolve()
    target = (root / reference["path"]).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        raise ValueError("replay sidecar escapes capture directory: %s" % reference["path"])
    return target


def load_replay_payload(capture_path, reference):
    """Verify a run-local sidecar before trusted loading of its MMCV object graph."""
    if reference.get("format") != "torch_save_raw_run_step_inputs_v1":
        raise ValueError("unsupported replay payload format: %s" % reference.get("format"))
    path = replay_payload_path(capture_path, reference)
    if not path.is_file() or _sha256(path) != reference.get("sha256"):
        raise ValueError("replay sidecar hash mismatch: %s" % path)
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def write_capture(path, *, provenance, records, schema_version=SCHEMA_VERSION,
                  capture_method=CAPTURE_METHOD):
    """Persist an L2 artifact stamped with the L2 schema/method (never the L1 label)."""
    payload = {
        "schema_version": schema_version,
        "capture_method": capture_method,
        "provenance": provenance,
        "records": records,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded + b"\n")
    return _sha256(path)


def _numbers_equal(left, right, path, mismatches, *, atol, rtol):
    import math
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if not math.isclose(float(left), float(right), abs_tol=atol, rel_tol=rtol):
            mismatches.append({"field": path, "native": left, "adapter": right})
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            mismatches.append({"field": path + ".length", "native": len(left),
                               "adapter": len(right)})
            return
        for i, (a, b) in enumerate(zip(left, right)):
            _numbers_equal(a, b, "%s[%d]" % (path, i), mismatches, atol=atol, rtol=rtol)
        return
    if left != right:
        mismatches.append({"field": path, "native": left, "adapter": right})


def compare_captures(native, adapter, *, atol=CONTROL_ATOL, rtol=CONTROL_RTOL):
    """Compare L2 captures: input + controller_state exact; trajectories/control within tolerance."""
    native_by_step = {row["step"]: row for row in native["records"]}
    adapter_by_step = {row["step"]: row for row in adapter["records"]}
    mismatches = []
    if sorted(native_by_step) != sorted(adapter_by_step):
        mismatches.append({"field": "steps", "native": sorted(native_by_step),
                           "adapter": sorted(adapter_by_step)})
    for step in sorted(set(native_by_step) & set(adapter_by_step)):
        left, right = native_by_step[step], adapter_by_step[step]
        prefix = "records[%s]" % step
        for name in ("input", "controller_state", "controller_input"):
            if left[name] != right[name]:
                mismatches.append({"field": "%s.%s" % (prefix, name),
                                   "native": left[name], "adapter": right[name]})
        for name in ("trajectory", "path_trajectory"):
            _numbers_equal(left["output"].get(name), right["output"].get(name),
                           "%s.output.%s" % (prefix, name), mismatches, atol=atol, rtol=rtol)
        if left["output"].get("meta_action") != right["output"].get("meta_action"):
            mismatches.append({"field": prefix + ".output.meta_action",
                               "native": left["output"].get("meta_action"),
                               "adapter": right["output"].get("meta_action")})
        for name in ("steer", "throttle", "brake"):
            _numbers_equal(left["control"][name], right["control"][name],
                           "%s.control.%s" % (prefix, name), mismatches, atol=atol, rtol=rtol)
    return {"valid": not mismatches, "atol": atol, "rtol": rtol, "mismatches": mismatches}


def _numeric_deltas(left, right, field, deltas, mismatches):
    """Collect absolute numeric leaf deltas while rejecting shape/type drift."""
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        deltas.setdefault(field, []).append(abs(float(left) - float(right)))
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            mismatches.append({"field": field + ".length", "left": len(left), "right": len(right)})
            return
        for i, (a, b) in enumerate(zip(left, right)):
            _numeric_deltas(a, b, "%s[%d]" % (field, i), deltas, mismatches)
        return
    if isinstance(left, dict) and isinstance(right, dict):
        if sorted(left) != sorted(right):
            mismatches.append({"field": field + ".keys", "left": sorted(left), "right": sorted(right)})
            return
        for key in sorted(left):
            _numeric_deltas(left[key], right[key], field + "." + key, deltas, mismatches)
        return
    mismatches.append({"field": field, "left": left, "right": right})


def _output_control_deltas(left, right):
    """Return numeric per-leaf deltas for the L2 numeric comparison domain."""
    deltas, mismatches = {}, []
    for name in ("trajectory", "path_trajectory", "meta_action"):
        _numeric_deltas(left["output"].get(name), right["output"].get(name),
                        "output." + name, deltas, mismatches)
    for name in ("steer", "throttle", "brake"):
        _numeric_deltas(left["control"].get(name), right["control"].get(name),
                        "control." + name, deltas, mismatches)
    return deltas, mismatches


def _percentile95(values):
    values = sorted(values)
    return values[(95 * len(values) + 99) // 100 - 1]


def _delta_summary(values):
    return {field: {"sample_count": len(samples), "max_abs": max(samples),
                    "p95_abs": _percentile95(samples)}
            for field, samples in sorted(values.items())}


def self_variance_envelope(captures):
    """Measure all pairwise released-forward variation across a fixed L2 sequence."""
    if len(captures) < 2:
        raise ValueError("self-variance calibration requires at least two captures")
    by_repeat = [{row["step"]: row for row in capture["records"]} for capture in captures]
    expected_steps = sorted(by_repeat[0])
    if any(sorted(rows) != expected_steps for rows in by_repeat[1:]):
        raise ValueError("self-variance captures have different steps")
    values, structural_mismatches = {}, []
    for first, second in combinations(by_repeat, 2):
        for step in expected_steps:
            left, right = first[step], second[step]
            for name in ("input", "controller_state", "controller_input"):
                if left[name] != right[name]:
                    structural_mismatches.append({"step": step, "field": name})
            deltas, mismatches = _output_control_deltas(left, right)
            structural_mismatches.extend({"step": step, **item} for item in mismatches)
            for field, samples in deltas.items():
                values.setdefault(field, []).extend(samples)
    if structural_mismatches:
        raise ValueError("self-variance structural mismatch: %s" % structural_mismatches[0])
    return {
        "repeat_count": len(captures),
        "pair_count": len(captures) * (len(captures) - 1) // 2,
        "fields": _delta_summary(values),
    }


def compare_captures_with_envelope(native, adapter, envelope):
    """L2 gate: strict input/state identity; numeric delta ≤ pre-frozen self envelope."""
    native_by_step = {row["step"]: row for row in native["records"]}
    adapter_by_step = {row["step"]: row for row in adapter["records"]}
    mismatches = []
    if sorted(native_by_step) != sorted(adapter_by_step):
        mismatches.append({"field": "steps", "native": sorted(native_by_step),
                           "adapter": sorted(adapter_by_step)})
    limits = envelope.get("fields", {})
    cross_path_values = {}
    for step in sorted(set(native_by_step) & set(adapter_by_step)):
        left, right = native_by_step[step], adapter_by_step[step]
        prefix = "records[%s]" % step
        for name in ("input", "controller_state", "controller_input"):
            if left[name] != right[name]:
                mismatches.append({"field": prefix + "." + name,
                                   "native": left[name], "adapter": right[name]})
        deltas, structural = _output_control_deltas(left, right)
        mismatches.extend({"field": prefix + "." + item["field"],
                           "native": item.get("left"), "adapter": item.get("right")}
                          for item in structural)
        for field, samples in deltas.items():
            cross_path_values.setdefault(field, []).extend(samples)
            limit = limits.get(field, {}).get("max_abs")
            if limit is None:
                mismatches.append({"field": prefix + "." + field,
                                   "reason": "missing_calibration_limit"})
            else:
                for index, delta in enumerate(samples):
                    if delta > limit:
                        mismatches.append({"field": "%s.%s[%d]" % (prefix, field, index),
                                           "delta": delta, "limit": limit})
    return {"valid": not mismatches, "criterion": "self_variance_max_abs_envelope",
            "repeat_count": envelope.get("repeat_count"),
            "cross_path_delta": {"fields": _delta_summary(cross_path_values)},
            "mismatches": mismatches}


def artifact_sha256(path):
    from pathlib import Path
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
