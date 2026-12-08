# Experiment A: batching consecutive frames on one camera stream

**Claim it tests (paper §2.2, Challenge 2):** on a single camera stream, batching — the main tool of serving engines — can only be had by waiting for later frames. It raises throughput but makes the results the vehicle holds older, so a throughput-oriented engine optimizes the wrong quantity.

**Authority:** user, 2026-11-20: run after H4, before the pending H1/H2 recovery. Implemented as: start after the H1–H4 chain writes `runs/streaming/h_followups_20261116/chain/finished.json` (H4, confirmation, census) and the GPU is idle in two checks 30 s apart.

## Setup

- Program: Impromptu on its released vLLM deployment (bf16, no template prefill, no FP8), same engine settings as `baseline_impromptu_worker.py` except `max_num_seqs = 8` so every batch size runs on the same engine instance.
- Inputs: the 33 new images and upstream CPU canonicalizer used by the complete-path baseline (`impromptu_fresh_runtime/optimized.json`), source hashes checked.
- Periods: 500 ms (the 2 Hz dataset rate; one batch-1 call is longer than the period) and 1500 ms (batch-1 keeps up).
- Batch sizes k = 1, 2, 4, 8. The driver waits until k frames are prepared, submits them in one `generate` call and publishes all k results when it returns. k = 1 is the released synchronous loop.
- Prefix and multimodal caches are reset before every run.
- Before the streams: warm-up on an 8-image batch, a batch-1 fresh-cache reference for all 33 images, and isolated latency of one k-image batch (3 repetitions each).

## Measurements

Per run (period × k): throughput (frames/s over the run), mean and maximum age at publication, mean interval between results, drain time, age-budget coverage at 1000/1500/2000/3000/4000 ms, and exact token agreement with the batch-1 reference. Per k: isolated batch latency.

## Budget and stop rules

- One attempt, one process, at most one hour wall clock (expected under 20 minutes). No retries; a failure or timeout is recorded with its log and left for review.
- The queue refuses to start if any frozen file (`runs/streaming/batching_freshness_20261120/frozen.json`) changed.
- Disk reserve 25 GiB.

## Analysis and use in the paper

Report all eight runs. The paper figure plots throughput and coverage against k for both periods. Exact-agreement counts are reported as measured; batched numerics are not a gate. If coverage does not fall with k at either period, the paper states that result instead of the expected one.

## Code

`scripts/streaming/batching_freshness_worker.py` (driver), `batching_freshness_queue.py` (waiting launcher), CPU tests `test_batching_freshness.py` (3 pass in the impromptu-vllm environment).
