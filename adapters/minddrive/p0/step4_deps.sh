#!/usr/bin/env bash
# M4b-MindDrive P0 step 4a — install model runtime deps for load smoke.
# flash-attn 2.7.0.post2 already installed (D42-corrected; was 2.6.3) -> bare `flash_attn` won't upgrade. Uses pinned
# versions from requirements where declared; opencv already headless-installed.
set -euxo pipefail
PIP=/opt/conda/envs/md/bin/pip
$PIP install -q \
  transformers==4.45.2 peft==0.12.0 diffusers==0.32.0 numpy==1.23.0 \
  safetensors==0.4.5 einops timm sentencepiece tokenizers==0.20.3 accelerate ftfy \
  addict yapf==0.40.1 prettytable terminaltables pyquaternion \
  "shapely==1.8.5.post1" transforms3d "scipy==1.10.1" "scikit-image==0.21.0" Pillow tqdm regex \
  "numba==0.56.4" "llvmlite==0.39.1"
echo "===DEPS DONE==="
/opt/conda/envs/md/bin/python -c "import transformers,peft,diffusers,safetensors,einops,timm; print('DEPS_IMPORT_OK transformers',transformers.__version__,'peft',peft.__version__)"
