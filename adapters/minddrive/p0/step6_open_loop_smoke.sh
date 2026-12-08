#!/usr/bin/env bash
# M4b-1 / D42: durable FULL-MODEL flash-attn validation (authoritative口径).
# Runs the released open-loop adzoo/minddrive/test.py on the 8-frame Bench2Drive-Mini smoke subset
# inside the minddrive_p0 CUDA-11.8 container (env md, RTX 4090). Unlike the stageA Ada KERNEL smoke
# (necessary-not-sufficient), this exercises the real model forward incl. flash_attn.bert_padding.
# unpad_input (attention.py:88 unpacks 5) — the exact path where flash-attn 2.6.3 fails and 2.7.0.post2
# passes. Failure propagation (D42): the flash-attn assert hard-fails; test.py's exit code is captured,
# printed as TEST_EXIT=..., AND re-exited as this script's final status. Caller persists stdout + sha256.
set -uo pipefail
CT=minddrive_p0
PY=/opt/conda/envs/md/bin/python
REPO=/workspace/MindDrive
CFG=adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py
CKPT=ckpts/minddrive_rltrain.pth
SUB=data/infos/b2d_infos_val_smoke8.pkl
PP="$REPO:$REPO/rl_projects:$REPO/rl_projects/scenario_runner:/workspace/carla_pythonapi"

echo "RUN_ID open_loop_smoke_$(date -u +%Y%m%dT%H%M%SZ)"
docker exec "$CT" bash -lc "
set -uo pipefail
cd $REPO
export PYTHONPATH=$PP
echo '=== flash-attn assert (frozen_version 2.7.0.post2 + unpad_input 5-return signature) ==='
$PY - <<'PYE'
import flash_attn, inspect
from flash_attn.bert_padding import unpad_input
assert flash_attn.__version__ == '2.7.0.post2', ('WRONG_FLASH_ATTN', flash_attn.__version__)
sig = str(inspect.signature(unpad_input))
assert 'unused_mask' in sig, ('WRONG_SIGNATURE', sig)  # unused_mask => 5-tuple return (v2.7.0 source+)
print('FLASH_ATTN_OK', flash_attn.__version__, '| unpad_input', sig)
PYE
fa_rc=\$?
if [ \"\$fa_rc\" -ne 0 ]; then echo \"FLASH_ATTN_ASSERT_FAIL rc=\$fa_rc\"; exit \"\$fa_rc\"; fi
echo '=== full-model open-loop smoke: released test.py, 8 frames ==='
$PY $REPO/adzoo/minddrive/test.py $CFG $CKPT \
  --out $REPO/smoke8_out.pkl \
  --cfg-options data.workers_per_gpu=0 data.test.ann_file=$SUB
rc=\$?
echo \"TEST_EXIT=\$rc\"
exit \"\$rc\"          # propagate test.py's status as this script's final exit code
"
