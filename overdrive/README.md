# OverDrive source guide

OverDrive takes a description of a driving program, searches for a faster implementation on development inputs and checks the shortlisted implementations on unseen inputs. Its runtime serves the selected implementation at a specified camera period and age budget.

## Follow one request through the system

| Step | Where to read | What happens |
|---|---|---|
| Describe the program | [Program](overdrive/program.py), [Impromptu example](examples/impromptu/impromptu.py), [its spec](examples/impromptu/spec.json) | The binding constructs a request and interprets a model output. The spec declares stages, values, effects and consumers. |
| Derive the choices | [Analyzer](overdrive/analyzer.py), [space](overdrive/space.py), [backend interface](overdrive/backend.py) | Rules derive legal changes. The space combines these decisions with the operations and settings the backend implements. |
| Search and measure | [Structure-guided search](overdrive/structure.py), [evaluator](overdrive/evaluator.py), [worker](overdrive/worker.py) | Search selects a configuration. The evaluator runs it through a worker in the model's environment, records its latency and checks the outputs. |
| Qualify and plan | [Qualifier](overdrive/qualifier.py), [planner](overdrive/planner.py), [delivery](overdrive/delivery.py) | The qualifier compares the frozen shortlist against the original on unseen inputs. The planner uses stage costs and stream replay to choose a service plan. The delivery records the implementation, plan and evidence. |
| Serve a stream | [CLI](overdrive/cli.py), [runtime](overdrive/runtime.py), [executor](overdrive/executor.py) | The worker checks the delivery identity and the runtime applies the plan. It records source and publication times for each delivered result. |

## Run the code

From the repository root, activate the environment in the [setup guide](../REPRODUCING.md) and run:

```sh
overdrive optimize --help
overdrive serve --help
python -m pytest -q overdrive/tests/test_core.py -k optimize_flow
```

The test exercises the search and qualification path on a deterministic CPU backend. For a real model, select one of the [five bindings](examples/) and prepare its weights, inputs and worker environment. The [GPU guide](../artifact/HARDWARE.md) describes the measured deployments. Impromptu uses [vLLM](overdrive/backends/vllm.py); the program supplies 63 fixed output-format tokens and the backend can move them into prefill. The Alpamayo binding uses a backend with separate history update and generation operations.

The [CLI implementation](overdrive/cli.py) shows the two entry points together. `overdrive optimize` writes a delivery and its search, fidelity and service records. `overdrive serve` consumes that delivery and writes per-publication timestamps and a stream report. To inspect the measurements published in the paper, start with the [CPU replay](../artifact/replay.py).
