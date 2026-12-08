"""Hold an old MindDrive plan the way a tracking controller would, on CPU only.

A plan made at a source pose is moved into the current lidar frame, and its time-indexed
trajectory is resampled at the plan's age. This is the most favourable use of a stale plan:
any loss it shows comes from what the old frame could see, not from frame or clock errors.
"""
import math

import numpy as np

STEP_S = 0.5  # MindDrive ego_fut_preds: six points at 0.5 s spacing from the source time


def lidar_to_global(pos, compass, lidar2ego):
    """Same construction as the upstream agent's run_step (ego2world @ lidar2ego)."""
    if compass is None or math.isnan(compass):
        compass = 0.0
    theta = -compass + np.pi / 2
    c, s = math.cos(theta), math.sin(theta)
    ego2world = np.eye(4)
    ego2world[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    ego2world[0, 3], ego2world[1, 3] = pos[0], -pos[1]
    return ego2world @ np.asarray(lidar2ego, dtype=np.float64)


def to_current(points, source_pose, current_pose):
    points = np.asarray(points, dtype=np.float64)
    h = np.column_stack([points, np.zeros(len(points)), np.ones(len(points))])
    return (np.linalg.inv(current_pose) @ source_pose @ h.T).T[:, :2]


def shift_trajectory(traj, age_s, step=STEP_S):
    """Sample the plan at age+step*k (k=1..n); beyond the horizon, continue the last segment."""
    traj = np.asarray(traj, dtype=np.float64)
    assert traj.ndim == 2 and traj.shape[1] == 2 and len(traj) >= 2 and age_s >= 0
    times = np.arange(len(traj) + 1) * step
    points = np.vstack([np.zeros((1, 2)), traj])
    out = []
    for t in age_s + np.arange(1, len(traj) + 1) * step:
        if t <= times[-1]:
            out.append([np.interp(t, times, points[:, 0]), np.interp(t, times, points[:, 1])])
        else:
            out.append(points[-1] + (points[-1] - points[-2]) * (t - times[-1]) / step)
    return np.asarray(out)


def held_plan(path, traj, age_s, source_pose, current_pose):
    """Path is spatial (frame change only); the trajectory is also resampled at the plan's age."""
    return (to_current(path, source_pose, current_pose),
            to_current(shift_trajectory(traj, age_s), source_pose, current_pose))


def stop_plan(path_shape, traj_shape):
    """No result held yet: a straight path and a zero trajectory make the controller brake."""
    path = np.zeros(path_shape)
    path[:, 1] = np.arange(1, path_shape[0] + 1, dtype=np.float64)
    return path, np.zeros(traj_shape)
