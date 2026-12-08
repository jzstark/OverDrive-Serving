# G4: independent delivery confirmation and finite-pool certification

Registered before G3 finishes and before selecting or drawing certification inputs. This stage tests the automatic output of each search method. It does not repair candidates or feed new measurements back into search.

## Inputs, freeze, and ordering

Wait for the original G3 queue and its bounded recovery campaign to finish. For each of OverDrive, coordinate-forward, random and SMAC, take the final paid, development-qualified `selected` observation from the completed recovery result when present, otherwise its original search result. A missing qualified selection remains a method failure. Save every result's identity, the selected declaration and observation, and method ownership. Deduplicate identical declarations only; a semantic alias does not substitute a different declaration. Freeze this candidate family before drawing inputs or running confirmation. No later result changes this family.

Use the G2 v2 frozen GPU worker, specification, source, model, seed and artifacts. Freeze G4's controller separately. Verify worker/input/model identities after the upstream jobs finish. Keep the original 32 development groups for timing confirmation; these are independent processes, not an independent quality dataset.

The reserved quality population is `g0_data_20261113/certification_pool.json`, SHA256 `8d97d461f78fd490f7a3b20f79cc6b43659f50c148779eff29403387ebb3a7ab`: 360 distinct target-video groups, each represented by its preselected minimum-ID request and original fixed RAG inputs. Recheck the original exposure ledger, its source identities, current request specifications, and the actual search inputs. Reserved targets may share fixed RAG inputs; development must not have consumed a reserved target. No model outputs from this pool are read during preparation or selection.

## Independent timing confirmation

Run three new blocks. Each block has a fresh native process followed by every frozen candidate in a seeded shuffled order (`12568622458616934799 + block`). Every process performs the frozen warm-all procedure and two measured repeats on the same 32 targets. Compare each candidate to that block's native reference under the same development event definition. Report all three complete-request latencies and paired ratios, with median and range. Do not extend replication or switch candidates based on the ranking. Every candidate's three blocks must pass the execution and replay gates for final delivery.

## Certification experiment

After freezing the candidate family, sample **239 of 360 groups** uniformly without replacement from group-sorted entries using `random.Random(12568622458616934799).sample(entries, 239)`. Use the same sample and order for every candidate. The fixed sample size is sufficient for a zero-event 1% finite-pool certificate with up to four distinct candidates. Deduplication fixes the actual family size K before sampling; use one-sided error probability 0.05/K. At K=4, the exact hypergeometric upper count is 3/360 after 239 zero-event targets; 238 zero-event targets would give 4/360.

Run one fresh native process and one process per frozen candidate on this sample. The event unit is a target group, taking the union across all three answers and both measured repeats: any pixel/RNG mismatch, Q1/Q2 token mismatch, unparseable control, or maximum absolute Speed/Course discrepancy above 0.5 is an event. Count every sampled target once. Invert the exact hypergeometric lower tail using `finite_population_certificate.upper_count` to obtain one simultaneous upper bound for the frozen family. Compare that same bound with 1%, 2.5% and 5%; these are three decisions from one bound, not three separately tuned tests. The certificate concerns this frozen finite target population and execution contract.

Native strict self-replay is required in every process; failure stops the stage. Candidate strict self-replay is an additional G4 reproducibility gate: a mismatch is recorded as `reproducibility_failed`, receives no certificate, and does not change the numerical event threshold. Build failures, incomplete execution or missing outputs receive no bound. Candidate failure never becomes a zero-event observation. Other frozen candidates continue unless the fault is shared infrastructure. The candidate family and K remain fixed, including failed candidates. Numerical events can yield a valid upper bound that rejects one or more risk budgets. Rejection is a normal experiment outcome.

## Budget and supervision

The plan did not specify a numeric G4 cap. Root approved an independent **8-hour execution wall budget**, including preparation, identity checks, failures and controller work, with **25 GiB** disk reserve. It does not consume or enlarge any G3 method's 14-hour search allowance. Timing processes have 600-second limits; certification processes have 3600-second limits and are further limited by remaining G4 time. Waiting for G3 is bounded at 72 hours and reported separately. The outer aftercare supervisor enforces the service deadline and cleanup; each oracle owns its worker process group and persistent receipts.

The planning estimate uses 180 seconds per 32-target process: at most 15 timing processes cost 2700 seconds; five 239-target certification processes cost approximately 6722 seconds; total about 2.6 hours. These are planning estimates, not measured G4 costs. Save actual process cost, execution wall time, waiting time, stop reason and every failed receipt.

`prepare` freezes code/protocol and performs no GPU work. `run` requires a matching root authorization, waits for both upstream completion markers, freezes selections and samples, then runs the fixed sequence. Final outputs include method-to-candidate provenance, timing pairs, target-level events, finite-pool bounds, delivery decisions at all three risk budgets, and machine-readable completion status. G4 never repairs candidates, retries to improve a score, or overwrites G3 observations.
