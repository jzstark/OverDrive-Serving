#!/usr/bin/env bash
# One preregistered development route, fresh simulator for each precision.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MD=/home/stark/Code/overdrive_upstream/MindDrive
B2D=/home/stark/Code/overdrive_upstream/Bench2Drive
CARLA=/home/stark/software/carla0915
IMAGE=overdrive-minddrive-closedloop:20261020-deps
MODE=${1:?native, fp16_vision, compile_cache, native_capture or service_capture}
OUT=$(realpath -m "${2:?new output directory}")
[[ "$MODE" == native || "$MODE" == fp16_vision || "$MODE" == compile_cache || "$MODE" == native_capture || "$MODE" == service_capture ]]
CAPTURE_COUNT=${OD_STATE_CAPTURE_COUNT:-20}
[[ "$CAPTURE_COUNT" == 20 || "$CAPTURE_COUNT" == 200 ]]
PRECISION="$MODE"
CAPTURE=0
RAW_CAPTURE=0
COMPILE=0
if [[ "$MODE" == compile_cache ]]; then
  PRECISION=native
  COMPILE=1
fi
if [[ "$MODE" == native_capture || "$MODE" == service_capture ]]; then
  PRECISION=native
  CAPTURE=1
fi
if [[ "$MODE" == service_capture ]]; then RAW_CAPTURE=1; fi
[[ ! -e "$OUT" ]]
git -C "$ROOT" diff --quiet
git -C "$ROOT" diff --cached --quiet
[[ $(git -C "$MD" rev-parse HEAD) == 1a4085dab1c20895a0c8d2b67b4f8e65712fa8de ]]
[[ $(git -C "$B2D" rev-parse HEAD) == 2645714eb1f3a100217928dd113093cae0779f36 ]]
mkdir -p "$OUT/upstream/team_code"
git -C "$MD" show HEAD:team_code/minddrive_b2d_agent.py > "$OUT/upstream/team_code/minddrive_b2d_agent.py"
patch --batch --fuzz=0 -p1 -d "$OUT/upstream" < "$ROOT/patches/minddrive/0001-agent-simulation-timestamp.patch"
git -C "$ROOT" rev-parse HEAD > "$OUT/repo_head.txt"
git -C "$ROOT" status --porcelain > "$OUT/repo_status.txt"
[[ ! -s "$OUT/repo_status.txt" ]]
docker image inspect "$IMAGE" --format '{{.Id}}' > "$OUT/image_id.txt"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$OUT/gpu.csv"
sha256sum "$MD/ckpts/minddrive_rltrain.pth" \
  "$MD/adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py" \
  "$ROOT/patches/minddrive/0001-agent-simulation-timestamp.patch" \
  "$OUT/upstream/team_code/minddrive_b2d_agent.py" > "$OUT/materials.sha256"
CARLA_PID=''
CONTAINER="od-precision-$MODE-$$"
cleanup() {
  rc=$?
  trap - EXIT INT TERM
  docker stop -t 5 "$CONTAINER" >/dev/null 2>&1 || true
  if [[ -n "$CARLA_PID" ]]; then
    kill -TERM -- "-$CARLA_PID" 2>/dev/null || true
    for i in $(seq 1 10); do
      pgrep -g "$CARLA_PID" >/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$CARLA_PID" 2>/dev/null || true
    wait "$CARLA_PID" 2>/dev/null || true
  fi
  printf 'RUN_EXIT=%s\n' "$rc" > "$OUT/status.txt"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
setsid "$CARLA/CarlaUE4.sh" -RenderOffScreen -carla-rpc-port=2000 -nosound > "$OUT/carla.log" 2>&1 &
CARLA_PID=$!
printf '%s\n' "$CARLA_PID" > "$OUT/carla_pgid.txt"
for i in $(seq 1 45); do
  if docker run --rm --net=host "$IMAGE" /opt/conda/envs/md/bin/python -c \
    'import carla;c=carla.Client("localhost",2000);c.set_timeout(5);assert c.get_server_version()==c.get_client_version()=="0.9.15"' \
    > "$OUT/preflight.log" 2>&1; then break; fi
  [[ "$i" -lt 45 ]] || exit 1
  sleep 2
done
docker run --rm --name "$CONTAINER" --gpus all --net=host \
  -e OD_STATE_CAPTURE_COUNT="$CAPTURE_COUNT" -e OD_PRECISION="$PRECISION" -e OD_STATE_CAPTURE="$CAPTURE" -e OD_RAW_CAPTURE="$RAW_CAPTURE" -e OD_COMPILE_SCREEN="$COMPILE" \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor -e TRITON_CACHE_DIR=/tmp/triton -e TORCH_LOGS=recompiles \
  -v "$ROOT/runs/streaming/minddrive_service_pair_a_v2:/compile_seed:ro" \
  -v "$ROOT/runs/streaming/minddrive_service_capture_v1:/identity_capture:ro" \
  -v "$ROOT:/opt/OverDrive_src:ro" -v "$B2D:/opt/Bench2Drive:ro" \
  -v "$MD/data:/opt/MindDrive/data:ro" -v "$MD/ckpts:/opt/MindDrive/ckpts:ro" \
  -v "$MD/Bench2DriveZoo/ckpts:/opt/MindDrive/Bench2DriveZoo/ckpts:ro" \
  -v "$MD/team_code:/opt/MindDrive/Bench2DriveZoo/team_code:ro" \
  -v "$OUT/upstream/team_code/minddrive_b2d_agent.py:/opt/MindDrive/team_code/minddrive_b2d_agent.py:ro" \
  -v "$OUT:/out" "$IMAGE" bash -lc '
set -euo pipefail
cd /opt/MindDrive
ln -s /opt/Bench2Drive/leaderboard leaderboard
export SAVE_PATH=/out/visualize CARLA_ROOT=/host/carla IS_BENCH2DRIVE=1
export SCENARIO_RUNNER_ROOT=/opt/Bench2Drive/scenario_runner
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/opt/OverDrive_src/scripts/streaming:/opt/OverDrive_src/research/feature_urgency/inference_overlap:/opt/OverDrive_src:/opt/MindDrive:/opt/Bench2Drive/leaderboard:/opt/Bench2Drive/scenario_runner:/opt/carla_pythonapi
timeout --signal=TERM --kill-after=15s 2400s /opt/conda/envs/md/bin/python -m adapters.minddrive.measurement.precision_screen_launcher
' 2>&1 | tee "$OUT/run.log"
