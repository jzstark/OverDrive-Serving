# Experiment B: MindDrive served with history updates on every frame and generation on demand

**Claim it tests (paper §4, Q3):** the stream runtime's split of a frame step into a history update U and output generation G is a property of the declared program, not of Alpamayo. On a second model with history, keeping every update and generating less often yields fresher results than full processing or latest-ready, with outputs equal to full-history processing.

**Authority:** user, 2026-11-21: "实验先写入计划，和实验A后面一起做". GPU order: H1–H4 chain → Experiment A → Experiment B → pending H1/H2 recovery.

## Why this split is licensed

The rules keep MindDrive's perception and memory update (writes `memory_*`, read by the next frame) and make the two language experts optional. The existing split probe (`scripts/streaming/minddrive_split_probe.py`, run `runs/streaming/tile_extended_minddrive_split_20261102`) cuts `simple_test_pts` at the expert boundary; with every frame ingested, outputs and all memory leaves equal the whole call exactly. Native costs there: ingest 98.8 ms, generation 54.5 ms; CPU preparation about 145 ms runs on parallel workers.

## Setup

- Program: the qualified MindDrive build of Table 3 (compute once, parallel preparation, half, compile), plus the native build as a second row.
- Inputs: the 200-frame online 20 Hz capture (`runs/streaming/minddrive_20hz_capture_v1/model_capture`) with its recorded metadata. A 10 Hz stream uses every second captured frame (100 inputs), so input spacing matches the recorded time; no timestamps are rewritten.
- Pilot (3 repetitions, before the streams): measure A (prepare-to-memory commit on GPU), G and CPU preparation P per build. Periods are then fixed and frozen: 10 Hz always; add 5 Hz if 10 Hz has A ≥ T for both builds. A period with A ≥ T is still run and reported as a capacity failure (Equation 3 names the update as the bottleneck).
- Rules: full processing, latest-ready, every-m for m ∈ {2, 3, 4} and m_min from Equation 3, ingestion-first.
- Two independent starts per (build, period, rule); fresh process per start.
- Reference: offline full-history replay of the same inputs on the same build (every frame U+G).

## Measurements

Per run: coverage at budgets 150/200/300/500/1000 ms, mean and maximum age at publication, backlog and drain time, published count. Fidelity on targets every rule publishes: exact equality with the full-history reference for outputs and memory leaves, maximum trajectory difference; deviation events (any waypoint > 0.5 m away). Task error against the recorded ego path for all rules.

## Budget and stop rules

- At most 2 GPU hours wall clock for the pilot plus all streams; one attempt per run, no retries. A failure or timeout is recorded with its log.
- Launch only after Experiment A writes a terminal state (`complete`, `failed`, `timeout` or `blocked` in `runs/streaming/batching_freshness_20261120/state.json`) and the GPU is idle in two checks 30 s apart.
- Frozen code hashes checked before launch; disk reserve 25 GiB.

## Analysis and use in the paper

Report all runs. Q3 gains a MindDrive row next to Alpamayo (coverage gain over latest-ready at each budget, fidelity). If every-m outputs differ from the full-history reference, the paper reports the difference and the analyzer premise it violates. If the split does not raise coverage at any frozen period, the paper states that result.

## Code (to be written before launch)

Worker that reuses the split probe's generator boundary inside the history-service loop of `history_service_worker.py`; waiting launcher chained on Experiment A's state; CPU tests for rule scheduling and coverage on synthetic traces.

## Amendment before launch (2026-11-21)

The smoke run (12 inputs, `runs/streaming/minddrive_history_service_smoke_20261121`) measured the qualified build at U = 106–108 ms, G = 55–57 ms and a whole call of 162–166 ms. At 10 Hz updates alone exceed the period, and at 5 Hz a whole call fits, so neither frozen period lies in the range A < T < A + G where the split decides freshness. The formal run therefore serves three periods for every build: 100 ms and 200 ms as frozen, plus 150 ms. Each period T takes every (T/50)-th captured frame (strides 2, 3, 4; 100, 67 and 50 inputs), so input spacing still equals recorded time, and each period has its own full-history reference. Every-m with the period's m_min is added when 4 < m_min ≤ 16. Everything else is unchanged. CPU preparation is outside this measurement: inputs are the prepared model-boundary tensors.
