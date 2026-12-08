#!/usr/bin/env bash
# Compile released MindDrive MMCV extensions only in a GPU-visible container.
# The released setup.py selects CUDAExtension from torch.cuda.is_available(); a
# Docker build has no driver and would falsely choose CppExtension for sources
# that include cuda.h.
set -euo pipefail

CONDA=${CONDA:-/opt/conda}
MINDDRIVE_ROOT=${MINDDRIVE_ROOT:-/workspace/MindDrive}
PY=$CONDA/envs/md/bin/python
PIP=$CONDA/envs/md/bin/pip
MMCV_LOG=${MMCV_LOG:-/tmp/minddrive_mmcv_build.log}

$PY - <<'PY'
import torch
assert torch.cuda.is_available(), "MMCV CUDA build requires docker run --gpus all"
print("MMCV_BUILD_GPU", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY
echo "===STEP 3: build MindDrive OWN mmcv CUDA extensions (independent, no-deps)==="
cd "$MINDDRIVE_ROOT"
if ! TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS="${MAX_JOBS:-8}" \
    $PIP install -v -e . --no-build-isolation --no-deps >"$MMCV_LOG" 2>&1; then
  echo "MMCV_BUILD_FAIL: last 200 lines from $MMCV_LOG" >&2
  tail -200 "$MMCV_LOG" >&2
  exit 1
fi
tail -25 "$MMCV_LOG"
echo "===STEP verify built extensions import==="
$PY - <<'PY'
import mmcv
from mmcv.ops.iou3d_det import iou3d_cuda
print("IMPORT_OK mmcv", getattr(mmcv, "__version__", "?"))
print("IMPORT_OK mmcv.ops.iou3d_det.iou3d_cuda (CUDA ext)")
PY
