# Collecting new measurements

Start with the [environment setup and smoke checks](../REPRODUCING.md). The PDF in `appendix/` defines each measurement and its expected result. The commands below start at the repository root. `make replay` works from the distributed records without upstream accounts. Hardware collection uses separate model environments. Put fresh results in a separate checkout or output directory, and retain every failed block with its elapsed time. Some historical supervisors resume only from an exact, hash-checked predecessor. Their command lines are documented as continuations, with the required predecessor named below.

## 1. Prepare the host and upstream inputs

Use one idle RTX 4090 (24 GiB) for timings. Record GPU/driver, package versions, checkpoint hashes, CPU thread counts, cache policy and upstream revisions. A CUDA 12.8 FlashDrive environment and a CUDA 11.8 SafeAuto environment were used on the same host. MindDrive uses its own Docker image and NVIDIA Container Toolkit. Separate processes avoid loading incompatible PyTorch versions into one interpreter.

| Program | Starting source | Inputs and environment |
|---|---|---|
| Impromptu | [Impromptu-VLA](https://github.com/ahydchh/Impromptu-VLA/tree/84f0f8516ea78f6dc0325c373fd90b7fdb07d029) | nuScenes front camera. The included manifest lists 171 JPEGs, relative paths, hashes, prompt IDs and labels. Preparation used LlamaFactory 0.9.3, transformers 4.52.3 and PyTorch 2.7.1. The vLLM environment used vLLM 0.10.0, transformers 4.55.4 and PyTorch 2.7.1. |
| Alpamayo | [FlashDrive](https://github.com/z-lab/flashdrive/tree/26265174f0413db77c8a16d99993dbeecacf458f) | z-lab/Alpamayo-1.5-10B revision 03637f1f3acac01d8bf5a094147d6352570e6c46. PhysicalAI-AV revision 39414de6f0ab867238ad6a0299fcd18b26081b42. PyTorch 2.9.1+cu128. |
| SimLingo | [SimLingo](https://github.com/RenzKa/simlingo/tree/743b243afd6cf5ff51b9fa1f8cac86f22d569684) | RenzKa/simlingo weights, CARLA camera frames and speed/route metadata. PyTorch 2.2.0, transformers 4.46.3 and PEFT 0.13.2. |
| MindDrive | [MindDrive](https://github.com/xiaomi-mlab/MindDrive/tree/1a4085dab1c20895a0c8d2b67b4f8e65712fa8de) and [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive/tree/2645714eb1f3a100217928dd113093cae0779f36) | Official MindDrive and Bench2DriveZoo checkpoints, CARLA 0.9.15 and its maps. `overdrive/examples/minddrive/container.json` records the measured image identity and host/container mounts. |
| SafeAuto | [SafeAuto](https://github.com/AI-secure/SafeAuto/tree/a77e172be571fb656b29704b28b5fd21a2bc154b) | The upstream `scripts/download_base.sh` and `scripts/download_datasets.sh` obtain the base and BDD-X data. Install its driving checkpoint as well. PyTorch 2.0.1+cu118, transformers 4.31.0, bitsandbytes 0.41.0, PEFT 0.4.0. |

The upstream checkout revisions identify the development trees. Individual campaign builds, patches, runtime options and hashes additionally identify the measured implementations. The full TensorRT-LLM package inventory is in `findings/streaming/impromptu_trt_single_20261204/trt-environment.txt`. The paper's historical launchers retain original mount names. For a different machine, rebind host paths before freezing a new campaign. Scripts that validate an old frozen run also validate its absolute paths; use a new registration for new measurements.

## 2. Run the Impromptu engine comparison from JPEGs

1. Obtain the JPEGs identified in `evidence/impromptu_manifest.json` and the separate warm-up image from [nuScenes](https://www.nuscenes.org/nuscenes). Set `NUSCENES_ROOT` to the directory containing `samples/CAM_FRONT/`. The five scenes are 0061, 0655, 0757, 1094 and 1100. Verify the input bytes before starting an engine.
2. Download the released fine-tuned 3B model and base processor. Make a separate model view with the exact processor configuration supplied alongside the measurements. The two shard hashes for the fine-tuned checkpoint appear in the experiment's `source_hashes.json`.

```bash
export NUSCENES_ROOT=/path/to/nuscenes
python3 artifact/verify_images.py "$NUSCENES_ROOT"
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir inputs/qwen-base
hf download aaaaaap/ImpromptuVLAModel --include '3B_AD_finetune/*' --local-dir inputs/impromptu
export OVERDRIVE_QWEN_PROCESSOR="$PWD/inputs/qwen-base"
export OVERDRIVE_IMPROMPTU_MODEL="$PWD/inputs/impromptu-model"
mkdir -p "$OVERDRIVE_IMPROMPTU_MODEL"
cp -as "$PWD/inputs/impromptu/3B_AD_finetune/." "$OVERDRIVE_IMPROMPTU_MODEL/"
cp --remove-destination evidence/impromptu_preprocessor_config.json "$OVERDRIVE_IMPROMPTU_MODEL/preprocessor_config.json"
```

3. In the upstream Impromptu preparation environment install its LlamaFactory dependencies. Use separate vLLM and TensorRT-LLM interpreters as specified above. Set the three executable paths below to these environments. The TRT deployment used its official multimodal PyTorch backend with one process. It loads the checkpoint at its released precision. Each output path must be new.

```bash
# Set these in step 3 of REPRODUCING.md.
: "${OVERDRIVE_PREP_PYTHON:?set the preparer interpreter}" "${VLLM_PY:?set the vLLM interpreter}" "${TRT_PY:?set the TensorRT launcher}"
export PYTHONPATH="$PWD/overdrive:$PWD"
export TLLM_WORKER_USE_SINGLE_PROCESS=1
out=outputs/impromptu
mkdir -p "$out"
"$VLLM_PY" scripts/streaming/impromptu_trt_single.py overdrive "$out/overdrive0"
"$TRT_PY"  scripts/streaming/impromptu_trt_single.py trt   "$out/trt0"
"$TRT_PY"  scripts/streaming/impromptu_trt_single.py trt   "$out/trt1"
"$VLLM_PY" scripts/streaming/impromptu_trt_single.py overdrive "$out/overdrive1"
python3 scripts/streaming/analyze_impromptu_trt_single.py "$out" "$out/summary.json" overdrive0 trt0 trt1 overdrive1
```

4. Check 171 rows per block, stable ordering, two passes, parse failures, mean error against HF and the prepared-input and JPEG timings. To exercise the original analyzer immediately on the included rows, substitute `runs/streaming/impromptu_trt_single_20261204` for the input directory and pass the historical block names `overdrive0 trt0r1 trt1 overdrive1`. The official-mode MPI attempt produced zero timed requests. The separate tuned n-gram comparison resets prefix and multimodal caches between blocks. Its collector is `scripts/streaming/impromptu_fresh_batch.py`; its result is `evidence/impromptu_vllm.json`.

## 3. Rebuild the expert comparison on Alpamayo

1. Obtain access to the pinned NVIDIA driving data and model. Prepare the official checkout and environment. The historical source download record is supplied for the analysis script. The package uses the checkpoint cache below for both workers. Populate other upstream dependencies required by FlashDrive's own inference script before starting offline timing.

```bash
FD=runs/streaming/flashdrive_source_26265174
git clone https://github.com/z-lab/flashdrive "$FD"
git -C "$FD" checkout 26265174f0413db77c8a16d99993dbeecacf458f
(cd "$FD" && uv venv --python 3.12 && uv sync)
cp artifact/metadata/flashdrive_source_download.json "$FD/source_download.json"
export HF_HUB_CACHE="$PWD/runs/streaming/flashdrive_weights_20261027"
hf download z-lab/Alpamayo-1.5-10B --revision 03637f1f3acac01d8bf5a094147d6352570e6c46 --cache-dir "$HF_HUB_CACHE"
FD_PY="$PWD/$FD/.venv/bin/python"
export PYTHONPATH="$PWD/overdrive:$PWD"
s=scripts/streaming
"$FD_PY" "$s/alpamayo_single_frame_clip.py" --primary
"$FD_PY" "$s/alpamayo_single_frame_clip.py"
"$FD_PY" "$s/alpamayo_single_frame_search.py" preflight
python3 "$s/alpamayo_single_frame_search.py" search
```

2. The two materializations use four cameras, ego history/future, four images per view, windows 100 ms apart beginning at 1.7 s. Primary clip `888196c0-4a08-4097-a7d1-de94bfe84fa9` supplies 184 windows; clip `e807dad0-2092-48ec-955b-6a0cf5ae9392` supplies 37. Preflight checks prepared tensors. Keep the two paid queries, frozen shortlist and qualification record. Initial compilation on a different host can be substantially slower; subsequent paired blocks must share the same warm-cache policy.

3. Run both orders on both short segments. Run the packaged delivery workflow, then the full matched benchmark. The released arm keeps expert decoding unchanged. The repaired arm evaluates the additional history fixes; report the arms separately.

```bash
for order in 0 1; do
  for engine in released repaired; do
    "$FD_PY" "$s/alpamayo_single_frame_pair.py" "$order" "$engine"
    "$FD_PY" "$s/alpamayo_single_frame_pair.py" "$order" "$engine" --second-clip
  done
done
python3 "$s/alpamayo_single_frame_search.py" delivery
for order in 0 1; do
  "$FD_PY" "$s/alpamayo_single_frame_pair.py" "$order" released --full-benchmark
done
python3 "$s/analyze_alpamayo_single_frame.py"
```

4. Read `pairs.full_benchmark.released` in the summary, verify 89/89 paired outputs and matching valid final history in each order. The three warm-up windows and initial compile time are outside the 89-target mean. Keep the second clip's 16 scored targets separate.

## 4. Run the rule and stream experiments

**Q2.** Run `make check` and `python3 artifact/replay.py q2` first. The five original descriptions are under `scripts/streaming/program_descriptions/`. The packaged split SimLingo space lives in `overdrive/examples/simlingo` and `overdrive/overdrive/backends/pytorch_graph.py`. Set `OVERDRIVE_SIMLINGO_UPSTREAM` and `OVERDRIVE_SIMLINGO_PYTHON` to the released checkout and environment. Rebind the CARLA Python API and the checkpoint paths in the program's loader. Place the capture at `research/feature_urgency/artifacts/event_probe_v2/capture/town05_v2_03_normal/` with its `frames.json`, frames and route metadata. From an empty campaign output history run:

```bash
sim=runs/streaming/simlingo_split_20261205
python3 "$sim/gate.py"
python3 "$sim/search.py" 0
python3 "$sim/search.py" 1
```

Read `gate.jsonl` for per-setting outcomes and `search_{0,1}.json` for query and confirmation costs. The original 96-row gate is in `evidence/simlingo_gate.jsonl`. For the Agent fault, see the paired development report `findings/streaming/agent_pilot_pair_20261101.md` and the first-divergence trace `figure_scripts/data/fig08_repair.json`. Running the Agent loop anew additionally needs a model provider and a task workspace; analyzer perturbation tests are fully local.

**MindDrive and motivation.** Build or restore the MindDrive image from its deployment and the included `adapters/minddrive/measurement/Dockerfile`. Restore CARLA and the two checkpoint mounts in `overdrive/examples/minddrive/container.json`. Bind the same upstream build, controller, town and traffic-manager seed. From the configured research workspace the capture and replay entry points are:

```bash
cap=minddrive_20hz_capture_v1
OD_STATE_CAPTURE_COUNT=200 bash scripts/streaming/run_minddrive_precision_screen.sh service_capture "$PWD/runs/streaming/$cap"
bash scripts/streaming/run_minddrive_state_replay.sh "$cap" minddrive_20hz_replay_v1 200
python3 scripts/streaming/stale_plan_closed_loop.py --out outputs/stale-plan
```

Compare six matched routes at each delay in the returned `rows.json`. For the Q3 stream study, mount the prepared capture at `/capture`, the model binding at `/work`, the qualified build's compile cache at `/artifact_seed` and a fresh output directory at `/out` for each process. The exact Docker command builder and environment appear in `minddrive_history_service_batch.py`, with recorded mount schema in `runs/streaming/interaction_20261103/minddrive_artifact/build_task.json`. Run the following in each configured container, once per build and start (substitute `native|qualified` and `0|1`):

```bash
/opt/conda/envs/md/bin/python /repo/scripts/streaming/minddrive_history_service_worker.py --build qualified --start 0
```

The measured capture has 200 ticks at 50 ms; use strides 2, 3 and 4 for periods of 100, 150 and 200 ms. Each period gets its own full-history reference. For Alpamayo the counterpart is `history_confirmation_worker.py` with `--source` the configured FlashDrive checkout, `--raw` the primary file `inputs/alpamayo-primary/raw.pt` and `--order 0` or `1`. Inspect its `--help` and use a distinct `--out` directory per order. See `findings/streaming/history_confirmation_protocol_20261107.md` for cache initialization, numerical gates and own/common target checks. Set `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` to the warmed directories in `runs/streaming/alpamayo_single_frame_20261130/cache/` before invoking the confirmation worker. For the 33-frame Impromptu batch sweep, with the interpreters and variables from step 2, run `"$VLLM_PY" scripts/streaming/batching_freshness_worker.py --out outputs/batching`. The worker joins the registered 33-frame order to the distributed JPEG manifest by source-row ID. Original outputs for the two periods and four batch sizes are in `evidence/batching.json`.

**Q1 and Q5 paired service runs.** Use `baseline_simlingo_retry.py` for direct and description modes, `baseline_minddrive_clock_live.py` for the shared-clock MindDrive runs, `baseline_impromptu_retry.py` for Impromptu (final retry-v2 records), and `baseline_flashdrive_live.py` for Alpamayo. The per-campaign `baseline_*.md` in `findings/streaming/` record the stream, deployment, qualification and retry conditions. Run the released serial path, optimized serial path and optimized pipelined path on the same input IDs. For the four-program release comparison test five paired blocks; the Alpamayo dispatch estimate is based on one paired block. Original Fig. 12 per-block timing fields and Fig. 17 timestamp pairs are exported in `evidence/q1_blocks.json` and `evidence/dispatch_timestamps.json`. The 89-input Alpamayo stream publishes 45 trajectories in every-second-frame mode; its stream rate is per offered input.

## 5. SafeAuto full-space campaigns and transfer

1. Install the upstream SafeAuto checkpoint stack and BDD-X conversations/videos. The packaged program accepts `OVERDRIVE_SAFEAUTO_SPEC` pointing to a copy of `runs/streaming/g4_delivery_20261116/certificate_spec.json` with your `upstream`, `model_path` and `conversation` paths. Use a separate controller environment with SMAC 2.3.1. Preserve exact video group membership. The development and original certification pools are in `findings/streaming/g0_data_20261113/`; the independent follow-up census is in `evidence/safeauto_holdout_manifest.json`.
2. Run `python3 scripts/streaming/g0_full_space.py --out outputs/g0` and inspect `counts.json` and `information_contract.json`. Validate the executable binding in `g1_delivery_pilot.py`: graph capture, reduced precision, precomputed scales and stream bridge; record worker identity and build failures. The bridge and prefetch CUDA sources are in `scripts/streaming/`. Confirm the native replay first. Use the same input order and budget across methods.
3. For each retained layer intervention record parent and altered program, total latency and failing input IDs. `g2_sensitivity_pilot.py` and `g2_sensitivity_v3.py` implement the paid selection and profile. Their v3 historical recovery consumes the recorded v2 failed-parent result. The original full-space controller uses a prepared worker tree and hashes its snapshots. From a configured workspace, with `G2` the completed v3b profile, `WORKER` the prepared v2 worker directory, and `SAFE_PY` and `CONTROL_PY` the respective executable paths, the primary campaign entry points are:

```bash
s=scripts/streaming
python3 "$s/g3_search_campaign.py" prepare --out outputs/g3 --g2 "$G2" --worker "$WORKER" --worker-python "$SAFE_PY" --controller-python "$CONTROL_PY"
python3 "$s/g3_search_campaign.py" run --out outputs/g3
```

4. Keep each method's observations, failures and cumulative costs. Use the same common original-program anchor, charged to each method. The SMAC default-stop curve and its later restart-to-200 result have distinct endpoints. For the independent seeds 2026111601 and 2026111602 use `h2_followup_campaign.py prepare|run`, selecting `--method` and `--seed` at preparation. The H3 Impromptu follow-up uses `h3_search_campaign.py` with its own development objective. The 1% and 2.5% target follow-ups use `h4_strict_campaign.py` on their registered development set. G3, H1–H4 and delivery protocols supplied in `findings/streaming/` specify the comparisons. The historical campaign directories recorded compiler caches, serialized workers, file modification times and original host paths. They are **additional prerequisites for resuming a historical job**. The public bundle supplies source and outcome records; it does not contain a ready-to-resume G2 worker tree.
5. Freeze the family by hash. Use `h_followup_confirmation.py` for three independent timing blocks and `h4_census_campaign.py` for the complete 107-group census. Inspect each script's `prepare --help` for the family, pool, audit and worker manifests it consumes. The initial independent G4 used `g4_delivery_campaign.py` with a separate 360-group pool. Its one-sided simultaneous upper bound and the later census are separate qualification procedures. Approximate costs from the archived runs are 9.2 h for one initial OverDrive search, 10.1 h for revisiting greedy, 71 min for all follow-up independent timings and 143 min for the follow-up census. The 14 h limit is per method.
6. For period transfer, acquire the source 200 ms stage profile once, then switch to 300 ms. `structure_p2_live.py` and `structure_p2_worker.py` implement the live comparison; the v2 protocol records the restart point and separation between backend repeatability and candidate fidelity. On the included records `python3 artifact/replay.py q4` returns the cost of the first qualifying 29/29 publication for every method. Final coverage at independent confirmation is a separate endpoint.

## What to retain from a fresh run

Save the source revision, program description, build and environment identity, exact input IDs, warm-up exclusions, wall-clock timestamp units, per-frame outputs or hashes, candidate decisions and failures, paid query ledger, frozen candidate IDs and their independent checks. Report numbers at the timing boundary and population in the corresponding section of the PDF. The local CPU checks exercise the analyzer and recompute the findings from existing records. Absolute timings from a different host require a fresh paired baseline.

## Additional comparisons behind the figures

| Experiment | Reproduction procedure | Included evidence |
|---|---|---|
| SafeAuto sampled qualification (Fig. 4) | Freeze the FP4 and FP16 candidates, draw the same 299 of 337 groups uniformly, compare both repeated executions with native, and invert the hypergeometric tail simultaneously across the two candidates. The executable bound is `scripts/streaming/finite_population_certificate.py`. | `runs/streaming/interaction_20261103/numeric_certificate/certificate.json` contains per-request checks, 49 vs 0 events and both upper bounds. The separate 119-group earlier study is in `findings/streaming/safeauto_certificate_20261103.json`. |
| Factor interactions | Fix the other factors and read the four corners for SafeAuto (scales and graph) and Impromptu (FP8 and template). Compare measured joint latency with the additive prediction used by the catalog controller. | `runs/streaming/interaction_20261103/{safeauto,impromptu,minddrive}_table.json`. |
| Layer-profile locality | Profile one configuration at several layers at once, fit the unary and neighbor-conditioned models, then score independently measured mixed assignments. The chain solver's optimum is for the fitted cost model. | `findings/streaming/layer_precision_profile_20261112/report.md` and `results.json`. |
| Medium-space controller experiment | Sweep all 128 executable MindDrive settings in two independent blocks. Query one block, score the selected configurations on the other, and compare with its measured optimum. | `findings/streaming/medium_search_20261112/report.md` and `summary.json`. |
| Coding Agent feedback | Start both edits from the injected processor-cache fault, expose either ordinary or first-divergence feedback, then run an independent confirmation against the original. | `runs/streaming/agent_followup_20261101/feedback_ablation/{protocol.md,confirmation/complete.json}` and the Fig. 8 input. |
