"""Small development trace, separate from frozen SDK messages and metrics."""
import math


def validate_scenarios(created, pending):
    assert created == ['DynamicObjectCrossing'] and pending == 0, (created, pending)


def make_record(step, timestamp, previous, before, after, control, plan, pose, frames):
    timestamp = float(timestamp)
    assert math.isfinite(timestamp) and after >= before
    if previous is not None:
        assert abs(timestamp - previous - .05) < 1e-5, 'not synchronous 20 Hz'
    assert all(math.isfinite(x) for x in control)
    assert -1 <= control[0] <= 1 and 0 <= control[1] <= 1 and 0 <= control[2] <= 1
    return dict(step=step, simulation_time_s=timestamp,
                run_step_wall_ns=after-before, control=control, plan=plan,
                pose=pose, sensor_frames=frames)
