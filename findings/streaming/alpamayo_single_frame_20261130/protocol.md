# Alpamayo single-frame search, 2026-11-30

Test whether OverDrive can shorten synchronized, full-output calls on the released FlashDrive backend. Reuse the frozen development clip of the 312 ms B1 comparison. Compile and model loading are outside the call. Every measured input updates history and publishes a trajectory before the next input is prepared. Include decoded-frame assembly, CPU formatting, transfer, model, and CPU-ready output in the paired wall clock. Report call-only time separately.

Candidate family: process the whole input window or push the released streaming image-block selection before independent image preprocessing. The first window always uses the full processor. Describe the discarded output and bind the rewrite; use the package's existing DeleteUnused, Space.build, StructureSearch and qualifier. No trajectory skipping, pipelining or change to model arithmetic, diffusion, speculative decoding or sampling. Require exact processor tensors on the development preflight. No claim that the system generated backend source autonomously.

Ordered 10 Hz raw-window indices sampled at stride two. Search targets 6–28, qualification 86–108, confirmation 142–172. Prepend three untimed warm windows immediately before each segment. Splits have no overlapping input frames; they are different time segments of one recorded drive. Use the standard 5 cm and identical text contract, zero permitted events in the held-out population. Freeze before qualification. Use the selected theta for confirmations; report any lack of exact equality. For pure preparation attribution check text, XYZ, rotation and valid final KV exactly within each paired engine. Measure original FlashDrive on identical inputs and keep the repaired default backend comparison separate. Alternate order in independent process starts. Seek at least two independent paired starts and a decrease in each. If no qualified or faster candidate, report that outcome. CPU preflight/recovery and up to one hour of GPU confirmation; persist search and qualifier ledgers before launching confirmation.

Additional clip replication (declared before qualification): attempt to retrieve the raw decoded views for archive clip e807dad0-2092-48ec-955b-6a0cf5ae9392, development-input entry 1 of the older campaign, unused in this search. Warm indices 0,2,4, score 6 through 36 at stride two. Apply the already selected theta with no tuning. Report clip and restart counts separately.

Integration replication (added after the first upstream confirmation, before the second clip was scored): run the production optimize and serve entries with the released full-call backend, with its phase repairs disabled and only the full-call operation advertised. Use two development queries on the original clip and apply the same zero-event contract on the entire 16-target second-clip segment. Request T=500 ms, B=1000 ms, run the delivered artifact and record the selected setting, installed state and the number of published trajectories. Service replay verifies the artifact; compare serial latencies only on the two full-call paths above.

Full benchmark reproduction (added after both short primary upstream confirmations): run both orders on all 89 original B1 targets (indices 6--182, preceding warm-up 0,2,4) using the released engine. Report this matched-workload timing separately from held-out evidence because part of that drive was used in search. Keep all output, timing and history comparisons, including any failed checks.

## Reproduction

Run the following from the repository root with the released FlashDrive source, weights, original B1 raw frames and warmed compilation cache available. The second-clip materializer needs access to the pinned NVIDIA dataset. Use one GPU process at a time.

```bash
fd_python=runs/streaming/flashdrive_source_26265174/.venv/bin/python
"$fd_python" scripts/streaming/alpamayo_single_frame_clip.py
"$fd_python" scripts/streaming/alpamayo_single_frame_search.py preflight
python scripts/streaming/alpamayo_single_frame_search.py search
for order in 0 1; do
  for engine in released repaired; do
    "$fd_python" scripts/streaming/alpamayo_single_frame_pair.py "$order" "$engine"
    "$fd_python" scripts/streaming/alpamayo_single_frame_pair.py "$order" "$engine" --second-clip
  done
done
python scripts/streaming/alpamayo_single_frame_search.py delivery
for order in 0 1; do
  "$fd_python" scripts/streaming/alpamayo_single_frame_pair.py "$order" released --full-benchmark
done
python scripts/streaming/analyze_alpamayo_single_frame.py
```
