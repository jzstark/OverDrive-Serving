"""Native MindDrive in closed loop, controlled by a plan of a fixed age.

The model still runs on every 50 ms tick, so its memory sees every frame. Only the plan handed
to the unchanged PID controller is old: the plan from OD_PLAN_AGE_MS earlier, moved into the
current frame and resampled at its age (stale_plan_math). Age 0 passes the fresh plan through
untouched, which is the released agent.
"""
import collections
import json
import os

import numpy as np
from adapters.minddrive.measurement.current_artifact_screen_agent import CurrentArtifactScreenAgent
from adapters.minddrive.measurement.stale_plan_math import held_plan, lidar_to_global, stop_plan


def get_entry_point():
    return 'StalePlanAgent'


class StalePlanAgent(CurrentArtifactScreenAgent):
    def setup(self, config):
        age_ms = int(os.environ['OD_PLAN_AGE_MS'])
        assert age_ms >= 0 and age_ms % 50 == 0, 'age must be a whole number of 50 ms ticks'
        self._age_ticks = age_ms // 50
        self._held = collections.deque()
        super().setup(config)
        assert not self._current_candidate, 'stale-plan study uses the native build'
        self._held_log = open('/out/held_plans.jsonl', 'x', buffering=1)
        identity = json.loads(open('/out/model_identity.json').read())
        identity.update(plan_age_ms=age_ms, plan_age_ticks=self._age_ticks,
                        held_plan='frame change to current lidar pose; trajectory resampled at the age')
        open('/out/model_identity.json', 'w').write(json.dumps(identity, indent=2))
        original_tick = self.tick

        def tick(input_data):
            data = original_tick(input_data)
            self._tick_pose = lidar_to_global(data['pos'], data['compass'], self.lidar2ego)
            return data

        self.tick = tick
        original_control = self.pidcontroller.control_pid

        def control_pid(path, traj, speed, target):
            path, traj = np.asarray(path, dtype=np.float64), np.asarray(traj, dtype=np.float64)
            pose = self._tick_pose
            self._held.append((self.step, pose, path, traj))
            while len(self._held) > self._age_ticks + 1:
                self._held.popleft()
            if self._age_ticks == 0:
                used, source = (path, traj), self.step
            elif len(self._held) <= self._age_ticks:
                used, source = stop_plan(path.shape, traj.shape), None
            else:
                step, source_pose, old_path, old_traj = self._held[0]
                used, source = held_plan(old_path, old_traj, self._age_ticks * .05, source_pose, pose), step
            result = original_control(used[0], used[1], speed, target)
            self._held_log.write(json.dumps(dict(step=self.step, source_step=source, age_ticks=self._age_ticks,
                fresh_traj=traj.tolist(), used_traj=np.asarray(used[1]).tolist(),
                used_path=np.asarray(used[0]).tolist(), control=[float(result[0]), float(result[1]), float(result[2])]),
                allow_nan=False) + '\n')
            return result

        self.pidcontroller.control_pid = control_pid

    def destroy(self):
        try:
            if hasattr(self, '_held_log'):
                self._held_log.close()
        finally:
            super().destroy()
