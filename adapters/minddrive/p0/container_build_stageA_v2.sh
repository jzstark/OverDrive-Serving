#!/usr/bin/env bash
# M4b-MindDrive P0 stage A v2 (inside CUDA 11.8 container) — D37-1 steps 2 & 3.
# v2 fix: create py3.8 env via conda-forge (--override-channels) to bypass Anaconda
# defaults-channel ToS gate that no-op'd v1; add `set -e` so failures stop + surface.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
CONDA=${CONDA:-/opt/conda}
ENVP=$CONDA/envs/md
PY=$ENVP/bin/python
PIP=$ENVP/bin/pip
MINDDRIVE_ROOT=${MINDDRIVE_ROOT:-/workspace/MindDrive}
MINDDRIVE_GPU_SMOKE=${MINDDRIVE_GPU_SMOKE:-1}
MINDDRIVE_BUILD_EXTENSIONS=${MINDDRIVE_BUILD_EXTENSIONS:-1}
# CORRECTED 2026-08-03 per D42: 2.6.3's bert_padding.unpad_input returns 4 values, but released
# attention.py:88 unpacks 5 -> model forward fails. unpad_input returns 5 (used_seqlens_in_batch,
# via unused_mask) from v2.7.0 source. 2.7.0.post2 = pinned full-model-API-compatible wheel for
# py38/torch2.4/cu11/abiFALSE (Requires-Python >=3.8). Old 2.6.3 kept only as superseded in provenance.
FA_WHL="flash_attn-2.7.0.post2+cu11torch2.4cxx11abiFALSE-cp38-cp38-linux_x86_64.whl"
FA_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.0.post2/$FA_WHL"
FA_SHA="6537c130b4dd476fcc2202ed9b68708d745182046eb196fb0374392512240c73"   # expected wheel sha256 (D42)

echo "===STEP py3.8 env via conda-forge (no ToS gate)==="
rm -rf "$ENVP"
"$CONDA/bin/conda" create -y -p "$ENVP" -c conda-forge --override-channels python=3.8
"$PY" --version

echo "===STEP torch 2.4.1+cu118==="
$PIP install -q torch==2.4.1+cu118 torchvision==0.19.1+cu118 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu118
$PY -c "import torch; print('TORCH', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available())"

echo "===STEP flash-attn 2.7.0.post2 (pinned wheel; D42-corrected)==="
cd /tmp && wget -q "$FA_URL" -O "$FA_WHL"
# HARD GATE (D42): verify wheel sha256 against expected BEFORE install; mismatch stops (set -e). No install of an unverified wheel.
echo "${FA_SHA}  /tmp/${FA_WHL}" | sha256sum -c -
$PIP install -q "/tmp/$FA_WHL"
$PY -c "import flash_attn;print('FLASH_ATTN', flash_attn.__version__)"

if [[ "$MINDDRIVE_GPU_SMOKE" == 1 ]]; then
echo "===STEP flash-attn Ada/4090 KERNEL SMOKE (constraint 5; NECESSARY-not-sufficient — authoritative full-model API validation incl. unpad_input is step6_open_loop_smoke.sh)==="
$PY - <<'PYEOF'
import torch
from flash_attn.flash_attn_interface import flash_attn_varlen_kvpacked_func
from flash_attn.bert_padding import unpad_input, pad_input, index_first_axis
print("SYMBOLS_OK: varlen_kvpacked + bert_padding imported")
torch.manual_seed(0)
b,s,h,d = 2,4,2,16
q  = torch.randn(b*s, h, d, device='cuda', dtype=torch.float16)
kv = torch.randn(b*s, 2, h, d, device='cuda', dtype=torch.float16)
cu = torch.arange(0,(b+1)*s,s,device='cuda',dtype=torch.int32)
out = flash_attn_varlen_kvpacked_func(q, kv, cu, cu, s, s, 0.0, causal=True)
ok = tuple(out.shape)==(b*s,h,d) and torch.isfinite(out).all().item()
print("KERNEL_SMOKE", "PASS" if ok else "FAIL", "shape", tuple(out.shape), "dtype", out.dtype, "sm", torch.cuda.get_device_capability(0))
assert ok
PYEOF
else
  echo "KERNEL_SMOKE_DEFERRED: Docker build has no NVIDIA driver; validate in a clean docker run --gpus all"
fi

if [[ "$MINDDRIVE_BUILD_EXTENSIONS" == 1 ]]; then
  CONDA="$CONDA" MINDDRIVE_ROOT="$MINDDRIVE_ROOT" \
    bash "$(dirname "$0")/build_mmcv_extensions.sh"
else
  echo "MMCV_BUILD_DEFERRED: Docker build has no NVIDIA driver; compile in clean docker run --gpus all"
fi
echo "===STAGE A DONE==="
