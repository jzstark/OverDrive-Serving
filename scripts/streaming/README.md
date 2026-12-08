# Paper experiment drivers

For installation, start with the [reproduction walkthrough](../../REPRODUCING.md). The [hardware guide](../../artifact/HARDWARE.md) gives input preparation, execution order and output names. Run these drivers from the repository root in the environment for the selected program.

| Paper result | Collect new observations (GPU worker or GPU campaign) | Inspect the published observations (CPU) |
|---|---|---|
| Motivation, stale trajectories and batching | `stale_plan_closed_loop.py` (MindDrive and CARLA), `batching_freshness_worker.py` (Impromptu on vLLM) | `python artifact/replay.py motivation` |
| Q1, latency and stream throughput | `impromptu_trt_single.py`, `alpamayo_single_frame_pair.py`, and the paired `baseline_*` drivers named in the hardware guide | `python artifact/replay.py q1` |
| Q2, program rules and rewrites | The five descriptions and `test_frame_program.py` run on CPU. Measuring the 96 SimLingo configurations uses the GPU [gate](../../runs/streaming/simlingo_split_20261205/gate.py). | `python artifact/replay.py q2` |
| Q3, freshness and output agreement | `minddrive_history_service_worker.py`, `history_confirmation_worker.py` | `python artifact/replay.py q3` |
| Q4, configuration search | `g0_full_space.py` derives the declaration on CPU. The G3/H1–H4 campaigns execute proposals and retime frozen candidates on GPU. `structure_p2_live.py` measures plans at a new period. | `python artifact/replay.py q4` |
| Q5, offline cost and dispatch overhead | Timed search and paired serial/pipelined service runs from the preceding experiments | `python artifact/replay.py q5` |

The campaign controller can run in a CPU Python process while the worker it launches needs a GPU. The replay commands in the last column read timestamp and output records. The remaining modules support the workers, model bindings, search policies and analysis used by these entry points.
