# OverDrive

Source code, proofs and experiments for **OverDrive: Fast and Fresh Serving of Vision-Language Driving Programs on Camera Streams**.

**[Paper appendix: proofs (PDF)](appendix/proofs.pdf)** · **[Proofs and reproduction guide (PDF)](appendix/appendix.pdf)** · **[LaTeX source](appendix/appendix.tex)** · **[Collect new GPU measurements](artifact/HARDWARE.md)**

## Where to start

| Goal | Start here | Hardware |
|---|---|---|
| Install OverDrive, run tests and reproduce the reported numbers and plots | [Step-by-step setup](REPRODUCING.md) | CPU |
| Understand the optimizer and runtime or integrate a program | [Source guide](overdrive/README.md) | CPU for analysis, model backend for live inference |
| Measure single-frame latency, stream freshness or search cost on new runs | [Environment setup](REPRODUCING.md#3-set-up-a-gpu-experiment), then [experiment commands](artifact/HARDWARE.md) | CUDA GPU; CARLA for closed-loop experiments |
| Read or rebuild the proofs and experiment guide | [Standalone appendix (PDF)](appendix/appendix.pdf) · [LaTeX source](appendix/appendix.tex) | CPU |

## Results by research question

| Question | What the command does | Where to inspect the evidence |
|---|---|---|
| Motivation | Aggregates six paired closed-loop routes and the 33-frame batching sweep | [Route records](findings/streaming/stale_plan_closed_loop_20261121/results.json), [batch records](evidence/batching.json) |
| Q1. Performance | Reduces original/optimized timing blocks, pairs the 171-image engine runs, checks the expert comparison | [Frame timing blocks](evidence/q1_blocks.json), [TRT and OverDrive request rows](runs/streaming/impromptu_trt_single_20261204), [FlashDrive results](findings/streaming/alpamayo_single_frame_20261130/summary.json) |
| Q2. Generality | Executes the analyzer on five programs; verifies the 96-setting SimLingo record | [Program descriptions](scripts/streaming/program_descriptions), [perturbation tests](scripts/streaming/test_frame_program.py) |
| Q3. Freshness | Integrates MindDrive publications over time and checks Alpamayo history and fidelity by start | [Stream timestamps](evidence/minddrive_streams.json), [Alpamayo records](findings/streaming/history_confirmation_20261107.json) |
| Q4. Search | Counts the full declaration, reads the paid query history, joins independent timings and census by candidate hash, computes period-transfer medians | [Query ledger](findings/streaming/h0_search_curves_20261116/queries.csv), [107-group census](evidence/safeauto_census.json), [transfer records](findings/streaming/p2_first_delivery_20261111/results.json) |
| Q5. Overhead | Adds search and confirmation times and recomputes paired dispatch delays | [Serial and pipelined timestamps](evidence/dispatch_timestamps.json) |

## Use the implementation

- [OverDrive package](overdrive/README.md) contains the analyzer, search, evaluator, qualifier, planner, runtime and backend implementations. [Five examples](overdrive/examples) bind real driving programs to their backends. Entry points are `overdrive optimize --help` and `overdrive serve --help`.
- [Experiment drivers by research question](scripts/streaming/README.md), [adapters](adapters), [measurement harness](harness) and [patches](patches) provide the research implementations used to collect the paper's data. The GPU guide identifies the specific driver for each experiment and the upstream assets it requires.
- [Editable plots](figure_scripts) include the quantitative evaluation figures and motivation plots with their numeric inputs. Run `python -m pip install numpy matplotlib` and `make plots` with `pdfcrop` and `pdftoppm` on PATH. The figure PDFs are written to `figures/`.
- Run `make proofs` to build the paper appendix or `make appendix` to build the full reproduction guide with pdfLaTeX. Its sources do not require the main manuscript or its bibliography.

## Provenance

This release includes path and input-loading changes for portability, the standalone document, a CPU replay entry and compact exports of measurement records. This repository contains the program, measurement code and evidence used in the paper. Obtain model weights, driving datasets and simulator assets through their upstream projects.
