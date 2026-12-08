"""Replay a D47 L2 v2 native capture without starting a CARLA server.

The adapter loads only SHA-verified, run-local sidecars, executes the released
MindDrive model forward, and calls the released PID controller on the captured
inputs/state.  It does not rebuild sensor data, trajectories, meta-actions, or
control law.
"""

import argparse
import hashlib
import json
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .l2 import (SCHEMA_VERSION_V2, load_replay_payload, tick_record,
                 write_capture)

ADAPTER_CAPTURE_METHOD = "open_loop_replay_adapter_released_forward_and_pid"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _move_batch_to_cuda(batch, device):
    """Use the released agent's pre-forward device-transfer sequence."""
    for key, data in batch.items():
        if key != "img_metas" and torch.is_tensor(data[0]):
            data[0] = data[0].to(device)
        if key == "input_ids":
            for i in range(len(data[0])):
                for j in range(len(data[0][i])):
                    data[0][i][j] = data[0][i][j].to(device)


def _restore_pid_state(pidcontroller, state):
    for name in ("turn", "speed"):
        window = getattr(pidcontroller, name + "_controller")._window
        window.clear()
        window.extend(state[name + "_window"])


def _released_control(pidcontroller, output, controller_input):
    """Released agent's direct PID call and final VehicleControl clamps."""
    pts_bbox = output[0]["pts_bbox"]
    out_truck = pts_bbox["ego_fut_preds"].cpu().numpy()
    out_truck_path = pts_bbox["pw_ego_fut_pred"].cpu().numpy()
    speed = controller_input["speed"]
    target = np.asarray(controller_input["local_command_xy"])
    steer, throttle, brake, _ = pidcontroller.control_pid(
        out_truck_path, out_truck, speed, target)
    if brake < 0.05:
        brake = 0.0
    if throttle > brake:
        brake = 0.0
    if speed > 5:
        throttle = 0
    return {
        "steer": np.clip(float(steer), -1, 1),
        "throttle": np.clip(float(throttle), 0, 0.75),
        "brake": np.clip(float(brake), 0, 1),
    }


def _build_released_agent_model(config, checkpoint):
    """Reuse the released MinddriveAgent.setup model-construction path only."""
    from mmcv import Config
    from mmcv.models import build_model
    from mmcv.utils import load_checkpoint

    cfg = Config.fromfile(config)
    if getattr(cfg, "plugin", False):
        plugin_dir = os.path.join("Bench2DriveZoo", cfg.plugin_dir)
        module_path = os.path.dirname(plugin_dir).replace("/", ".")
        __import__(module_path)
    model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"),
                        test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, checkpoint, map_location="cpu")
    model.cuda()
    model.eval()
    return model


def replay_records(native_path, native, model):
    """Replay one sequence with an already-loaded released model."""
    from Bench2DriveZoo.team_code.pid_controller_de import PIDController
    from team_code.minddrive_b2d_agent import custom_wrap_fp16_model
    records = []
    for native_row in native["records"]:
        raw = load_replay_payload(native_path, native_row["replay_payload"])
        if raw["controller_state"] != native_row["controller_state"]:
            raise ValueError("sidecar/controller-state mismatch at step %s" % native_row["step"])
        _move_batch_to_cuda(raw["model_input"], "cuda")
        custom_wrap_fp16_model(model)
        with torch.no_grad():
            model_output = model(raw["model_input"], return_loss=False)
        pidcontroller = PIDController()
        _restore_pid_state(pidcontroller, raw["controller_state"])
        control = _released_control(pidcontroller, model_output, raw["controller_input"])
        records.append(tick_record(
            native_row["step"],
            model_input=raw["model_input"],
            model_output=model_output,
            controller_input=raw["controller_input"],
            controller_state=raw["controller_state"],
            control=control,
            replay_payload=native_row["replay_payload"],
        ))
    return records


def replay(native_capture, config, checkpoint, output):
    native_path = Path(native_capture)
    native = json.loads(native_path.read_text(encoding="utf-8"))
    if native.get("schema_version") != SCHEMA_VERSION_V2:
        raise ValueError("L2 replay requires minddrive_l2_capture_v2")
    # Reuse the released setup's model construction and PID class, but never
    # construct AutonomousAgent: its constructor queries a live CARLA world.
    model = _build_released_agent_model(config, checkpoint)
    try:
        records = replay_records(native_path, native, model)
    finally:
        del model
    provenance = {
        "run_kind": "closed_loop_l2_open_loop_replay",
        "execution_mode": "open_loop_replay",
        "carla_server_started": False,
        "source_capture": native_path.name,
        "source_capture_sha256": _sha256(native_path),
        "forward": "released_MinddriveAgent_model_return_loss_false",
        "controller": "released_PIDController_control_pid",
    }
    return write_capture(output, provenance=provenance, records=records,
                         schema_version=SCHEMA_VERSION_V2,
                         capture_method=ADAPTER_CAPTURE_METHOD)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("native_capture")
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    digest = replay(args.native_capture, args.config, args.checkpoint, args.output)
    print("L2_REPLAY_OK records=%d sha256=%s" %
          (len(json.loads(Path(args.output).read_text())["records"]), digest))


if __name__ == "__main__":
    main()
