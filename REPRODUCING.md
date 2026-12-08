# Reproduce the OverDrive paper

Start with steps 1 and 2. They exercise the optimizer, reproduce the reported numbers from the published observations, and rebuild the plots on a CPU. Step 3 sets up a model environment to collect **new** measurements. The camera datasets and weights are needed only for that step.

## 1. Install and check the CPU environment

On Ubuntu, install Git, Make, Python 3.10 or later and its venv package. For example, on Ubuntu 22.04:

```sh
sudo apt-get update
sudo apt-get install git make python3 python3-venv
git clone https://github.com/jzstark/OverDrive-Serving.git
cd OverDrive-Serving
sha256sum --quiet -c SHA256SUMS
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ./overdrive pytest
overdrive --help
make check
```

The checksum command prints nothing on success. The CLI lists `optimize` and `serve`. The test suite runs 37 checks, including a complete optimizer test with a CPU model substitute and rule changes across the five program descriptions. Keep the environment active and run the following commands at the repository root.

## 2. Reproduce the numbers, plots and appendix

```sh
mkdir -p outputs
python artifact/replay.py > outputs/replay.txt
diff -u artifact/expected.txt outputs/replay.txt
python artifact/replay.py q1
```

An empty diff means the numerical transcript matches. Select `motivation` or `q1` through `q5` to print one part. For example, Q1 reads the two pairs of Impromptu engine runs on 171 JPEGs; it verifies image ordering and trajectory checks and reports 1385 versus 640 ms from JPEG to trajectory. These times were measured on the GPU host. Running replay on another CPU reads those observations.

To rebuild the figures and the two-column proofs and experiment guide:

```sh
sudo apt-get install poppler-utils texlive-latex-extra texlive-fonts-recommended texlive-extra-utils
python -m pip install numpy matplotlib
make plots
make appendix
pdfinfo appendix/appendix.pdf
```

The ten plot scripts write eleven PDFs under `figures/`. The standalone appendix is [appendix/appendix.pdf](appendix/appendix.pdf); its source and USENIX style are in the same directory.

## 3. Set up a GPU experiment

The paper used one RTX 4090 with 24 GiB. First run `nvidia-smi` and check the device, available memory and driver. Use a separate worker environment for each model or engine and keep the CPU environment for replay. Select the experiment you want:

| Measurement | Environment and input to prepare | Instructions after setup |
|---|---|---|
| Impromptu single-frame engine latency and batching | nuScenes JPEGs, released Qwen weights, CPU image preparer, vLLM and/or TensorRT-LLM | [JPEG engine comparison](artifact/HARDWARE.md#2-run-the-impromptu-engine-comparison-from-jpegs) |
| Alpamayo expert latency and trajectory freshness | FlashDrive checkout, its CUDA 12.8 environment, gated weights and two pinned PhysicalAI-AV clips | [Expert comparison](artifact/HARDWARE.md#3-rebuild-the-expert-comparison-on-alpamayo), [stream measurements](artifact/HARDWARE.md#4-run-the-rule-and-stream-experiments) |
| SimLingo configurations and dispatch | SimLingo environment, checkpoint, CARLA 0.9.15 and a recorded Town05 capture | [Rule and stream experiments](artifact/HARDWARE.md#4-run-the-rule-and-stream-experiments) |
| MindDrive closed loop and stream service | MindDrive Docker image, CARLA 0.9.15, Bench2Drive maps, routes and checkpoints | [Capture and stream replay](artifact/HARDWARE.md#4-run-the-rule-and-stream-experiments) |
| SafeAuto search, latency and fidelity | SafeAuto CUDA 11.8 environment, BDD-X clips, driving checkpoint and a separate SMAC 2.3.1 controller | [Search and census](artifact/HARDWARE.md#5-safeauto-full-space-campaigns-and-transfer) |

**Impromptu is the shortest path from public inputs to a new paired latency measurement.** On Linux with Conda, create the CPU image preparer and the vLLM worker using the versions recorded in the experiment:

```sh
conda create -y -n od-prep python=3.10
conda run -n od-prep python -m pip install torch==2.7.1 torchvision==0.22.1
conda run -n od-prep python -m pip install llamafactory==0.9.3 transformers==4.52.3 Pillow==11.2.1 pyarrow PyYAML
conda create -y -n od-vllm python=3.11
conda run -n od-vllm python -m pip install vllm==0.10.0 transformers==4.55.4
export OVERDRIVE_PREP_PYTHON="$(conda run -n od-prep python -c 'import sys; print(sys.executable)')"
VLLM_PY="$(conda run -n od-vllm python -c 'import sys; print(sys.executable)')"
"$OVERDRIVE_PREP_PYTHON" -c 'from adapters.impromptu.golden import UpstreamInputContract; from llamafactory.data import get_template_and_fix_tokenizer'
"$VLLM_PY" -c 'import torch,vllm; print(vllm.__version__,torch.cuda.get_device_name(0))'
```

For the TensorRT comparison use a third environment with Python 3.12 and the CUDA 13 build. Install the recorded package inventory, which includes PyTorch 2.9.1+cu130, TensorRT-LLM 1.2.1, Open MPI and PyArrow. The launcher sets the library search path used in the measured run.

```sh
conda create -y -n od-trt python=3.12
conda run -n od-trt python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.nvidia.com -r findings/streaming/impromptu_trt_single_20261204/trt-environment.txt
export OVERDRIVE_TRT_ENV="$(conda run -n od-trt python -c 'import sys; print(sys.prefix)')"
TRT_PY="$PWD/artifact/trt-python"
"$TRT_PY" -c 'import tensorrt_llm,torch; print(tensorrt_llm.__version__,torch.cuda.get_device_name(0))'
```

Obtain nuScenes and install the Hugging Face CLI (`hf`) in a download environment. Follow [steps 1–4 for Impromptu](artifact/HARDWARE.md#2-run-the-impromptu-engine-comparison-from-jpegs) to verify the JPEG hashes, construct the processor/model view and run the two engine orders. Keep the interpreter paths you set above. Each completed timing block has 171 rows.

**Alpamayo.** Install `uv` and the Hugging Face CLI, obtain access to the pinned model and driving clips, then follow the [FlashDrive checkout and environment commands](artifact/HARDWARE.md#3-rebuild-the-expert-comparison-on-alpamayo). Its pinned checkout supplies the dependencies for `uv sync`. Check the resulting interpreter with `"$FD_PY" -c 'import torch; print(torch.__version__,torch.cuda.get_device_name(0))'`. The first experiment preflight compares the prepared tensors before measuring the candidate.

**SimLingo.** Clone the [pinned upstream source](https://github.com/RenzKa/simlingo/tree/743b243afd6cf5ff51b9fa1f8cac86f22d569684) and run its `setup_carla.sh` and `conda env create -f environment.yaml`. In that environment install `torch==2.2.0` and `flash-attn==2.7.0.post2` as in the upstream installation. Set `OVERDRIVE_SIMLINGO_UPSTREAM` and `OVERDRIVE_SIMLINGO_PYTHON` to the checkout and interpreter. Set the checkpoint, InternVL base and CARLA Python API paths in the loader to the downloaded assets. The 96-setting gate requires the Town05 camera capture and route metadata described in the [stream guide](artifact/HARDWARE.md#4-run-the-rule-and-stream-experiments); the gate's saved outcomes can also be inspected on the CPU.

**MindDrive.** Install Docker with NVIDIA Container Toolkit, the [pinned MindDrive and Bench2Drive sources](artifact/HARDWARE.md#1-prepare-the-host-and-upstream-inputs) and CARLA 0.9.15. Set `MINDDRIVE_ROOT` to the MindDrive checkout and `CARLA_PYTHONAPI_ROOT` to CARLA's `PythonAPI/carla`. Build from a clean checkout with `IMAGE=overdrive-minddrive:paper bash adapters/minddrive/measurement/rebuild_measurement_image.sh`. Verify with `docker run --rm --gpus all overdrive-minddrive:paper /opt/conda/envs/md/bin/python -c 'import carla,torch; print(torch.cuda.get_device_name(0))'`. Bind your image and checkpoint, capture and route paths using the [recorded mount layout](overdrive/examples/minddrive/container.json). The stream guide distinguishes the closed-loop simulator run from the replay of a prepared sensor capture.

**SafeAuto.** Clone the [pinned SafeAuto release](https://github.com/AI-secure/SafeAuto/tree/a77e172be571fb656b29704b28b5fd21a2bc154b). Create a Python 3.10 environment and follow its `requirements.txt` and `flash-attn` installation instructions using CUDA 11.8. The measured worker used torch 2.0.1, transformers 4.31.0, bitsandbytes 0.41.0 and peft 0.4.0. Fetch the driving checkpoint and datasets with the upstream instructions. In a separate controller environment install `smac==2.3.1`. Copy the [input spec](runs/streaming/g4_delivery_20261116/certificate_spec.json), edit the dataset and checkpoint paths, and set `OVERDRIVE_SAFEAUTO_SPEC` to that copy. The [campaign guide](artifact/HARDWARE.md#5-safeauto-full-space-campaigns-and-transfer) lists the registered splits and the predecessor receipts, worker snapshots and compiled assets required by historical continuations. The published Q4 results can be reproduced from the included query ledger and census in step 2.
