"""One official Bench2Drive route with the stale-plan agent; route and scenario from the environment.

Same pinned evaluator, routes file, seeds and host redirect as current_artifact_screen_launcher.
"""
import hashlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

from adapters.minddrive.measurement.official_evaluator_full_launcher import (
    EVALUATOR_PATH, EVALUATOR_SHA256, _install_host_redirect)


def main():
    assert hashlib.sha256(Path(EVALUATOR_PATH).read_bytes()).hexdigest() == EVALUATOR_SHA256
    routes = Path('/opt/Bench2Drive/leaderboard/data/bench2drive220.xml')
    assert hashlib.sha256(routes.read_bytes()).hexdigest() == 'ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88'
    assert os.environ.get('SAVE_PATH')
    route_id, expected = os.environ['OD_ROUTE'], os.environ['OD_SCENARIO']
    import numpy as np
    import leaderboard.leaderboard_evaluator as le
    from leaderboard.utils.statistics_manager import StatisticsManager
    assert os.path.realpath(le.__file__) == EVALUATOR_PATH
    random.seed(0)
    np.random.seed(0)
    _install_host_redirect(le)
    original_route = le.RouteScenario

    def checked_route(*args, **kwargs):
        route = original_route(*args, **kwargs)
        created = [type(s).__name__ for s in route.list_scenarios]
        audit = dict(created=created, pending=len(route.missing_scenario_configurations), expected=expected)
        Path('/out/scenario_audit.json').write_text(json.dumps(audit, indent=2))
        assert created == [expected] and audit['pending'] == 0, audit
        return route

    le.RouteScenario = checked_route
    args = SimpleNamespace(
        host='localhost', port=2000, traffic_manager_port=8000,
        traffic_manager_seed=0, debug=0, record='', timeout=600., gpu_rank=0,
        routes=str(routes), routes_subset=route_id, repetitions=1,
        agent='/opt/OverDrive_src/adapters/minddrive/measurement/stale_plan_agent.py',
        agent_config='/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py+/opt/MindDrive/ckpts/minddrive_rltrain.pth',
        track='SENSORS', resume=False, checkpoint='/out/simulation_results.json',
        debug_checkpoint='/out/live_results.txt')
    Path('/out/arguments.json').write_text(json.dumps(vars(args), indent=2))
    stats = StatisticsManager(args.checkpoint, args.debug_checkpoint)
    evaluator = le.LeaderboardEvaluator(args, stats)
    crashed = evaluator.run(args)
    print('STALE_PLAN_FINISHED crashed=%s' % crashed, flush=True)
    if crashed:
        raise RuntimeError('simulation crashed')


if __name__ == '__main__':
    main()
