"""D53 phase-2 official Bench2Drive closed-loop run to DS/SR via host CARLA.

Same host-CARLA redirect as the D49 setup-only smoke, but instead of exiting
after setup it calls the pinned official ``LeaderboardEvaluator.run`` so the
official ``RouteScenario`` + ``StatisticsManager`` compute Driving Score /
Success Rate.  It never modifies any upstream file: it only neutralizes the
evaluator's forced CARLA spawn (and its crash-path ``kill -9 -graphicsadapter``,
which would otherwise kill the supervised host CARLA) and pins the evaluator
source SHA.  SAVE_PATH is set by the caller, i.e. the official 100m sensor
protocol (D53).  Routes are restricted to the frozen K=3 set; results are
``mini_closed_loop_golden_not_benchmark`` (not the full 220-route benchmark).
"""

import hashlib
import json
import os
from types import SimpleNamespace

EVALUATOR_PATH = "/opt/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py"
EVALUATOR_SHA256 = "40f7404b97cd2570e1d4cee733a232787f366fb7763510286d04c114dceb8bbd"
CARLA_HOST, CARLA_PORT, TM_PORT, CARLA_VERSION = "localhost", 2000, 8000, "0.9.15"
FROZEN_ROUTES = {"RouteScenario_1711", "RouteScenario_1773", "RouteScenario_1790"}
_FAKE_PGID = -424243


def _fail(message):
    raise RuntimeError("official_evaluator_full FAIL-CLOSED: " + message)


class _FakeServer:
    pid, returncode = _FAKE_PGID, None


class _Proxy:
    def __init__(self, real, overrides):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name):
        return object.__getattribute__(self, "_overrides").get(
            name, getattr(object.__getattribute__(self, "_real"), name))


def _install_host_redirect(evaluator):
    def free_port(port):
        if port in (CARLA_PORT, TM_PORT):
            return port
        _fail("unexpected find_free_port(%r)" % port)

    def popen(command, *args, **kwargs):
        text = command if isinstance(command, str) else " ".join(map(str, command))
        if "CarlaUE4.sh" in text and "-carla-rpc-port=2000" in text:
            print("OFFICIAL_REDIRECT_CARLA_SPAWN_NEUTRALIZED", flush=True)
            return _FakeServer()
        # crash path: ``ps ... -graphicsadapter=N ... | xargs kill -9`` would kill
        # the supervised host CARLA.  Neutralize it instead of running it.
        if "graphicsadapter" in text and "kill -9" in text:
            print("OFFICIAL_REDIRECT_CRASH_KILL_NEUTRALIZED", flush=True)
            return _FakeServer()
        _fail("unexpected evaluator Popen: %s" % text)

    real_killpg = evaluator.os.killpg
    def killpg(pgid, sig):
        if pgid == _FAKE_PGID:
            print("OFFICIAL_REDIRECT_FAKE_TEARDOWN_NEUTRALIZED", flush=True)
            return
        return real_killpg(pgid, sig)

    evaluator.find_free_port = free_port
    evaluator.subprocess = _Proxy(evaluator.subprocess, {"Popen": popen})
    evaluator.os = _Proxy(evaluator.os, {"killpg": killpg})


def main():
    if hashlib.sha256(open(EVALUATOR_PATH, "rb").read()).hexdigest() != EVALUATOR_SHA256:
        _fail("pinned evaluator source SHA mismatch")
    import carla
    import leaderboard.leaderboard_evaluator as le
    from leaderboard.utils.route_indexer import RouteIndexer
    from leaderboard.utils.statistics_manager import StatisticsManager

    if os.path.realpath(le.__file__).rstrip("c") != EVALUATOR_PATH:
        _fail("wrong evaluator module: %s" % le.__file__)
    if not os.environ.get("SAVE_PATH"):
        _fail("SAVE_PATH unset: official 100m sensor protocol requires it (D53)")
    _install_host_redirect(le)

    client = carla.Client(CARLA_HOST, CARLA_PORT)
    client.set_timeout(30.0)
    if not (client.get_server_version() == client.get_client_version() == CARLA_VERSION):
        _fail("host CARLA version mismatch")

    subset = os.environ.get("OFFICIAL_ROUTES_SUBSET", "")
    routes_path = os.environ["OFFICIAL_ROUTES"]
    args = SimpleNamespace(
        host=CARLA_HOST, port=CARLA_PORT, traffic_manager_port=TM_PORT,
        traffic_manager_seed=0, debug=0, record="",
        timeout=float(os.environ.get("OFFICIAL_TIMEOUT", "600")), gpu_rank=0,
        routes=routes_path, routes_subset=subset, repetitions=1,
        agent="/opt/MindDrive/Bench2DriveZoo/team_code/minddrive_b2d_agent.py",
        agent_config=os.environ.get(
            "OFFICIAL_AGENT_CONFIG",
            "/opt/MindDrive/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py+/opt/MindDrive/ckpts/minddrive_rltrain.pth"),
        track="SENSORS", resume=os.environ.get("OFFICIAL_RESUME", "0") == "1",
        checkpoint=os.environ["OFFICIAL_CHECKPOINT"],
        debug_checkpoint=os.environ["OFFICIAL_DEBUG_CHECKPOINT"])

    # Route provenance guard.  full-220 mode: pin the routes-file SHA-256 and
    # allow any route in it; otherwise restrict to the frozen K=3 set.
    routes_sha_expected = os.environ.get("OFFICIAL_ROUTES_SHA256", "")
    if routes_sha_expected:
        actual = hashlib.sha256(open(routes_path, "rb").read()).hexdigest()
        if actual != routes_sha_expected:
            _fail("routes file SHA mismatch: %s != %s" % (actual, routes_sha_expected))
    else:
        _idx = RouteIndexer(args.routes, 1, subset)
        ids = []
        while _idx.peek():
            ids.append(str(_idx.get_next_config().name))
        if not ids or not set(ids).issubset(FROZEN_ROUTES):
            _fail("routes not within frozen K=3 set: %s" % ids)
    print("OFFICIAL_EVALUATOR_FULL_START routes=%s subset=%r resume=%s save_path=%s" %
          (routes_path, subset, args.resume, os.environ["SAVE_PATH"]), flush=True)

    stats = StatisticsManager(args.checkpoint, args.debug_checkpoint)
    evaluator = le.LeaderboardEvaluator(args, stats)
    crashed = evaluator.run(args)

    result = json.load(open(args.checkpoint))
    gr = result.get("_checkpoint", {}).get("global_record", {})
    scores = gr.get("scores_mean", {}) if isinstance(gr, dict) else {}
    print("OFFICIAL_EVALUATOR_FULL_DONE crashed=%s driving_score=%s success_rate=%s" %
          (crashed, scores.get("score_composed"), gr.get("status") if isinstance(gr, dict) else None),
          flush=True)


if __name__ == "__main__":
    main()
