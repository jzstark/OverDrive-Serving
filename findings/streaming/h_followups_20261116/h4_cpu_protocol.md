# H4: strict-risk search and complete finite-pool evaluation

CPU proposal, 2026-11-16. No GPU work or downloads started. This package tests whether a tighter output-fidelity requirement changes the combinations that the search proposes, repairs and delivers. The original G4 result remains an independently recorded experiment.

## Decision

Use the same output-deviation event at 1%, 2.5% and 5%. Search under 1% and 2.5% using an enlarged, shared development set; retain the completed 5% result as the existing point. Freeze every candidate before evaluating the reserved pool. A complete census can answer the finite-pool question directly: count events on every group, without estimating an unobserved remainder.

Two executable data options are prepared:

| Option | Population | Interpretation | Allowed event counts: 1% / 2.5% / 5% |
|---|---:|---|---:|
| A: newly reserved residual pool | 107 | Complete result on these 107 targets, whose prior target/RAG use was not found in the metadata audit | 1 / 2 / 5 |
| B: original fixed pool | 360 | Exact result on the original 360 targets; development can have used some of these targets | 3 / 9 / 18 |

Prefer A for a new evaluation separated from search feedback. B gives a larger, directly comparable finite population and remains valid if A becomes exposed during subsequent work. B is a **new execution of every frozen candidate over all 360 groups**; it does not splice old 239 outputs with 121 new outputs. Neither option estimates arbitrary future driving performance.

The population is the predeclared set of target groups with fixed RAG, prompts, seeds and execution identity. Shared RAG between evaluation requests does not require an independence assumption for a complete census. If a candidate cannot finish the census or the native/self-replay execution gate fails, report incomplete/failed execution rather than a certified rate.

## Input-use audit and what it establishes

The nominal 121 targets left after G4's 239-target draw are not all unexposed. Seven were consumed as RAG inputs by the G4 sample. Seven more were used by older M6 online retrieval runs stored outside the repository. The remaining original-pool set is 107.

The seven additionally exposed M6 groups are:

`09ae89e4-9ef1aaa8`, `0b9c4f05-d59b8eec`, `14df900d-bdfe5ec0`, `190aeadf-778449d8`, `198b38c6-ccb3915d`, `19cdf432-562dbd6c`, `218c9694-cc5847ef`.

The reproducible audit scans current launched worker specs, the original G0 exposure receipts, and 29 unique SafeAuto adapter logs spanning the repository, M6 formal/observed/quarantine storage, and catalogued acquisition roots. It reads 22,411 retrieval events' input IDs. It maps each ID back to its source-video group and checks every video input, including RAG inputs, of the development set against reserved targets. It does not read generated answers, trajectories, logits or prediction checks on reserved groups.

The original 456 development groups plus 253 now-exposed original-pool groups provide 709 development groups. The proposed nested development lists contain 32, 128 and 256 groups. They retain the original paid 32-group intervention set and order the remainder by a fixed SHA256 key on group ID, without outcome-based selection. The original 32 were deliberately stratified on earlier failures; their event fraction is a screening statistic, not a population-risk estimate.

All 3,532 training target groups have complete local video inputs. The same 107 targets are the only locally complete training groups left after retaining both the current logs and older frozen exposure receipts; `h4_other_local_unexposed.json` reproduces this crosscheck. Two apparent extra groups disappear when previously recorded retrieval input use is preserved even though the old logs are no longer found in the current scan. No new data were downloaded. The scope of the audit and any unresolved IDs are in `h4_input_audit.json`; the current proposal has no unresolved IDs.

**Separate statistical questions.** Earlier input/RAG use is evidence relevant to a claim of new-input independence. It does not by itself invalidate the original G4 hypergeometric certificate. That certificate depends on a candidate family fixed before a uniform random target draw, its stated population, and the fixed evaluation procedure. Reusing the original 239 results to tune H4 candidates would not create a fresh G4-style holdout; options A and B above state exactly what the new evaluation establishes.

## Risk requirements change the search

Keep the existing event definition: the same pixels and RNG states; exact first-two-answer token sequences; a parseable third answer whose Speed and Course each differ by at most 0.5; count a target once if either repeat has any event. A fully bitwise/token-exact contract is a separate contract and is not implied by a 1% event-rate requirement.

Proposed shared screening protocol, frozen before H4 searches:

1. Evaluate the existing 32 groups, then the next 96, then the last 128. These are disjoint segments of one fixed 256-group development set, with segment-specific paid native references.
2. The final 256-group budgets are 2 events for 1% and 6 events for 2.5%. At either prefix, reject early **only if the cumulative observed count already exceeds the final budget**. Otherwise continue. Because the event count can only increase, this early rejection has exactly the same admission set as checking all 256 groups. In particular, 32 groups with one event must not be rejected from the 1% track merely for being nonzero.
3. An unmeasured suffix remains unknown. Store every observed event ID and the checked/unchecked IDs. Only a complete 256-group evaluation meeting the final count and execution gates can replace the incumbent. All G2 32-group qualifications remain proposal evidence, never a qualification under this expanded gate.
4. Alpha also changes proposal risk weighting: scale the existing event-union ranking weights by 0.05/alpha. Joint execution is still required. Project observed event IDs to the known 32-group layer-profile domain for attribution, retain every additional event separately, and explicitly mark the other 224 groups' layer attribution as unknown. Do not fill unknown sensitivity cells with zero.
5. Record proposal/repair ancestry, actual event count, final threshold, checked segment and paid cost. A candidate with 3–6 events on the complete development set can be admitted at 2.5% while being rejected/repaired at 1%. Whether this occurs is an experimental result, not a success condition.
6. Freeze the whole predeclared SafeAuto family before opening the fresh107 census: H1a/H1b, six H2 selections, and two H4 strict-track selections. H3 uses another model and is not a member. The old G4 OD winner stays in its original report and is not added to this new family. Deduplicate identical execution identities. No candidate may be added after any reserved output is observed.

All methods receive the same raw domain, stage lists, thresholds and quality outcomes. OD alone uses its paid sensitivity information and transformations; baselines build their own search observations. G2's existing 32-group observations retain their old context and cost. They are not re-labelled as 128/256 observations. Any additional sensitivity acquisition is charged to the relevant strict track.

The current worker accepts arbitrary sample IDs, so prepare three disjoint specs (32/96/128). Every segment process is charged in full. The runner must reconstruct the exact 256-group union and restore the matching paid native reference for each segment; a restarted successful segment must not be rerun for free or relabelled as a new observation.

## Budget and stopping

Keep the registered bounds: a development wiring pilot of at most 2 hours, then each strict-risk search at most 200 paid evaluations and 14 hours, including setup, warmup, sensitivity acquisition, failed queries, expanded checks, cleanup and control overhead. Stage extensions are paid evaluations, not free checks. Stop issuing work when either cap is reached; retain the best fully screened candidate or native fallback. Infrastructure/identity/native-reference failures stop the affected campaign for explicit recovery; ordinary candidate quality failures are search observations.

A conservative planning rate from the slowest G4 239-target certification process is 1,382.16 / 239 = 5.783 seconds per target, including two replay repeats and full process setup. Linear estimates are about 185 s for 32, 555 s for the next 96, and 740 s for the last 128. A complete three-segment candidate is about 1,480 s before extra process setup, fitting roughly 34 such paths into 14 h before native references, preparation, inherited sensitivity costs and other overhead. Consequently, the 200-query limit is a ceiling, not a promised number of complete checks. The 2-hour pilot must validate actual strict-search stage costs and set job timeouts before the full search freezes; do not silently spend 14 h solely repeating the original 32-group screen.

For final evaluation, G4's measured 239-target process times were 1,359.16 s (native), 791.77 s (OD), 1,302.14 s (greedy), 1,382.16 s (native-key candidate), and 1,278.96 s (SMAC). Conservatively charging each of three executions at the slowest rate gives:

| Census | Native plus two strict winners | With 50% planning margin |
|---|---:|---:|
| 107 groups | 1,856.38 s (0.52 h) | 2,784.57 s (0.77 h) |
| 360 groups | 6,245.76 s (1.74 h) | 9,368.64 s (2.60 h) |

These are estimates, not measured H4 costs. An 8-hour evaluation cap leaves room for source/weight verification, three-block timing confirmation and slower new candidates. Before execution, freeze per-job timeout, candidate family, disk reservation and cumulative cap. Preserve original G4 records and all H4 failure costs.

## Executable CPU interface and artifacts

Rebuild the data audit and exact specs:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts/streaming python scripts/streaming/h4_safeauto_data.py --out findings/streaming/h_followups_20261116
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts/streaming python -m unittest test_h4_safeauto_data -v
```

- `h4_input_audit.json`: source hashes, retrieval input IDs, launched spec receipts, exposure counts and unresolved identities.
- `h4_fresh_pool_proposal.json` / `h4_fresh_census_spec.json`: the proposed 107 targets and all input-byte identities.
- `h4_fixed360_census.json` / `h4_fixed360_census_spec.json`: unchanged original population, evaluated in full with newly frozen candidates.
- `h4_expanded_development.json`: 709 exposed development groups, nested-prefix order.
- `h4_dev32_spec.json`, `h4_dev128_spec.json`, `h4_dev256_spec.json`: actual worker-compatible specs, exact IDs and video hashes.
- `h4_cost_plan.json`: recorded G4 process costs and the calculations above.

The shared worker can consume these specs through its existing `--spec` argument. The current G4 campaign's final reporting hardcodes its 239/360 sampling design; it must not be pointed at a census spec without a new evaluator/reporting wrapper. The H4 wrapper should compute `events/N` after exactly N groups and apply integer event-count limits, retaining the common execution gate. This package only creates CPU protocol/data proposals; final candidate and execution freezes belong to the H4 campaign preparation after H1–H4 searches finish.

## CPU wiring checkpoint

`h4_census_campaign.py` now implements the separate full-census runner. `prepare` takes `--out --family --spec --pool --audit --campaign --protocol`; `run --out` requires the existing H supervisor's attempt-clock environment and a matching root authorization receipt. Preparation checks all named family results, exact audited pool membership, newly launched input specs, byte identities and candidate declarations. It never starts a worker or reads reserved outputs. A family declaration contains `required_members` and `members: [{name, result}]`; an unavailable terminal member needs explicit `include: false` and a reason. The frozen family cannot subsequently grow.

The census restores completed paid native output on continuation, skips successful completed candidate measurements, preserves infrastructure-attempt cost and enforces the original eight-hour cumulative cap. It deduplicates a native-key candidate against the new native reference execution. It emits complete-population event counts and `events/N`, with no sampling bound. This runner performs census qualification only; independent repeated timing remains a separate package.

`h4_staged_quality.screen(candidate, alpha, specs, call, remaining, prior=())` implements the development gate. `call(stage, candidate, remaining_seconds)` is the shared paid-oracle boundary; its caller provides each segment's own native reference, execution identity and cumulative budget. Three real specs are in `h4_segments/`: 32, 96 and 128 disjoint targets. The result retains every measured event ID, unchecked ID, weighted full-256 latency when complete, the 32-group attribution projection and explicit unknown attribution outside that domain. An exhausted budget or incomplete suffix never produces a qualified candidate.

`h4_strict_policy.py` and `h4_strict_campaign.py` now implement the proposal adapter and 14-hour driver. G2 remains paid proposal evidence; a separate incumbent table accepts only complete256 results. The original bounded beam membership is retained and alpha changes its risk ordering. The driver counts actual segment processes against the query cap. No GPU search has started in this CPU package.

Validation command:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts/streaming python -m unittest test_h4_census_campaign test_h4_staged_quality -v
```

Eleven tests pass, including exact census limits, complete-family preparation without oracle construction, paid-reference continuation, infrastructure costs, budget exhaustion, safe prefix rejection and unknown extra-domain attribution.

## Strict-search runner and automatic continuation

Prepare each alpha exactly once, from the same frozen G2 acquisition and expanded development data:

```sh
python scripts/streaming/h4_strict_campaign.py prepare --out RUN_DIR --alpha 0.01 --protocol findings/streaming/h_followups_20261116/h4_cpu_protocol.md --data findings/streaming/h_followups_20261116 --campaign runs/streaming/g3_full_space_20261113_v2
python RUN_DIR/controller/h4_strict_campaign.py run --out RUN_DIR --phase pilot
python RUN_DIR/controller/h4_strict_campaign.py run --out RUN_DIR --phase search
```

The `run` commands are supervisor tasks, not unsupervised shell launches. Repeat preparation with alpha `0.025` and a different directory. Both tracks use seed 2026111604. Each pilot has at most one hour of new execution, stops as soon as its new native256 reference passes, and cannot start a long optimisation query at the end of the pilot window. The two pilots together consume at most two hours. A native pilot that cannot complete within its bound blocks that track rather than creating a qualified partial reference.

The later search task reads the completed pilot and its wrapper exit receipts, restores the three paid native references, replays accepted/rejected decisions to rebuild strategy/RNG state, and continues the same ledger. There is no manual post-pilot parameter selection. The full cap remains 200 actual paid processes and 14 hours **including** the inherited 77 G2 observations (14,656.60 s), preparation, pilot, recovery and search. Per-segment timeout is fixed at 1,800 s and further limited by remaining method budget. Only completed segment results are reused; interrupted attempts remain charged.

Queue configuration uses the same experiment `root` but separate `state_path` values: `RUN_DIR/pilot_state.json` and `RUN_DIR/search_state.json`. The corresponding terminals are `pilot_finished.json` and `finished.json`. This prevents the pilot checkpoint from being overwritten by subsequent search progress. Both checkpoint streams include every inherited/new paid observation ID. Candidate workers are registered below `oracle/attempt_*` for supervisor cleanup.

Final confirmation and census share one 8-hour envelope. `h4_census_campaign.py prepare --prior-confirmation CONFIRMATION_FINISHED_JSON` requires the same path-independent candidate-family identity, imports the actual confirmation cost (including its preparation), and charges census preparation/execution against the remainder. The candidate family is never changed in response to confirmation or census results. The family has ten predeclared search members and at most ten distinct candidate identities. With one native reference, a census contains at most eleven executions; an automatic selection identical to native reuses that execution.

CPU validation now includes actual G2 preparation: 77 inherited observations, 14,656.60 s inherited cost, empty expanded incumbent, native-first proposal, and exact 32/96/128 development segments. The full test command is:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts/streaming python -m unittest test_h4_safeauto_data test_h4_census_campaign test_h4_staged_quality test_h4_strict_policy test_h4_strict_campaign -v
```

Twenty-one tests pass. The controller recovery test covers pilot-to-search transition, preservation of the pilot checkpoint, resuming a partial candidate without repeating its completed segment, restoring paid native references, charging the interrupted attempt and deterministic next proposals.


## Common final-family timing confirmation and census contract

After H1a/H1b, the six fresh H2 tasks and the two strict H4 tasks reach their
registered terminal states, freeze their automatic selections as one family.
A blocked task, or a completed task without a qualified selection, is recorded
as an explicit exclusion with its terminal source and reason. A chain-level
blocked stage can supply a frozen evidence snapshot when no task terminal was
produced. No missing result is interpreted as successful completion. Identical
candidate identities are measured once; a family with no candidate selections
can report the native reference but cannot claim method deliveries.

Timing confirmation uses the original 32 development targets, three independent
blocks, a newly executed native reference in each block, and seed 2026111604 for
the order of the remaining unique candidates. Each process uses two repeats.
`execution_confirmed` requires three complete process/ledger measurements,
successful self-replay for each candidate, and finite positive timing. The
original native-relative checks, qualified flags and per-block event counts are
preserved. `original_32_zero_event_gate` separately reports whether all three
blocks had zero events under the original development contract.

The 32-target zero-event field does not gate strict H4 candidates: their
registered expanded-development contracts permit up to 2 or 6 events among 256
targets. Their 32-target subset can therefore contain events. Native-relative
pixel/RNG, text and control differences remain part of the existing event
contract; timing confirmation does not assert an additional native-relative
pixel/RNG equality property. Candidate quality failures remain in the fixed
family and do not halt other candidates. Native-reference failure or an
infrastructure fault stops the confirmation task with its paid receipts.

Final quality qualification comes from the full frozen 107-target census at the
registered 1%, 2.5% and 5% event budgets (at most 1, 2 and 5 events respectively),
reported alongside execution confirmation. Neither stage changes the candidate
family in response to observed outputs. The path-independent candidate-set hash
must match between confirmation and census. Their shared eight-hour allowance
includes CPU preparation, failed preparation attempts, wrapper execution and
recovery; census imports the actual confirmation cost before using the remainder.
