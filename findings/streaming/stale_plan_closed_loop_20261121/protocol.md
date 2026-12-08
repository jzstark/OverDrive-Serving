# Experiment C: stale plans in closed loop (MindDrive, CARLA)

**Claim it tests (paper §2.2, motivation for Challenge 2):** the age of the result the vehicle holds decides how well it drives. A plan that is only a few hundred milliseconds old, even when the controller moves it into the current frame and resamples it at its age, drives worse on routes with dynamic hazards.

**Authority:** user, 2026-11-21: "写进计划后实现并运行" after the review item that freshness had no closed-loop evidence.

## Setup

- Native MindDrive (released numerics), official Bench2Drive evaluator, CARLA 0.9.15, traffic seed 0, synchronous 20 Hz (50 ms ticks), fresh CARLA server per run. Same image, upstream copy and evaluator hash as the earlier closed-loop checks (`runs/streaming/interaction_20261103/minddrive_closed_loop`).
- The model runs on every tick, so its memory sees every frame. Only the plan handed to the unchanged PID controller is old: the plan from `age` earlier, moved from its source lidar pose into the current one, with its time-indexed trajectory resampled at its age (`adapters/minddrive/measurement/stale_plan_math.py`). Before the first plan of that age exists, the controller brakes. Age 0 passes the fresh plan through untouched (the released agent).
- This is the most favourable use of an old plan; the loss it shows is a lower bound on what staleness costs. Result age is isolated from the update interval: a new plan arrives every tick, only late.
- Ages: 0, 200, 500, 1000 ms.
- Routes (small towns, one dynamic hazard each): 24211 DynamicObjectCrossing (Town01), 24224 DynamicObjectCrossing (Town02), 24206 ParkingCrossingPedestrian (Town03), 27515 PedestrianCrossing (Town03), 24330 HardBreakRoute (Town10HD), 25358 StaticCutIn (Town06). Chosen by scenario type and map size before any run; no driving results used.
- Order: per route, the age order is rotated so no age always runs first.

## Measurements

Per run: official driving score, route completion, infraction penalty, infractions by type (collisions, red lights, stop signs, off-road, blocked, timeout), route status, ticks, ticks braked for lack of a held plan. Per-tick log of the fresh and the used plan and the control.

## Budget and stop rules

- 24 runs, one attempt each, no retries; at most 40 min per run and 5 h for the campaign. A failed run is recorded with its logs and counts as failed, not dropped.
- Starts only when the GPU is idle in two checks 30 s apart; disk reserve 25 GiB.
- A smoke run (24211 at 500 ms) precedes the campaign in a separate directory and does not enter the results.

## Analysis and use in the paper

Report all 24 runs. The paper figure plots driving score against age per route with the mean. If driving does not degrade with age, the paper states that result. Single seed per cell; the per-route spread is reported, not hidden.

## Code

`adapters/minddrive/measurement/stale_plan_agent.py`, `stale_plan_launcher.py`, `stale_plan_math.py` (+ CPU test `test_stale_plan_math.py`, 5 pass), runner `scripts/streaming/stale_plan_closed_loop.py`.
