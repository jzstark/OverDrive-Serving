#!/usr/bin/env bash
set -euo pipefail
task_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
capture=${1:?capture run name}
name=${2:?new replay run name}
frames=${3:-20}
[[ "$frames" == 20 || "$frames" == 200 ]]
[[ "$capture" =~ ^[a-z0-9_]+$ && "$name" =~ ^[a-z0-9_]+$ ]]
[[ -f "$task_root/runs/streaming/$capture/capture_complete.json" ]]
[[ ! -e "$task_root/runs/streaming/$name" ]]
[[ -z $(git -C "$task_root" status --porcelain) ]]
git -C "$task_root" rev-parse HEAD > "$task_root/runs/streaming/${name}_head.txt"
image=overdrive-minddrive-closedloop:20261020-deps
docker image inspect "$image" --format '{{.Id}}' > "$task_root/runs/streaming/${name}_image.txt"
docker run --rm --name overdrive-minddrive-state-replay --network none --gpus all \
  --user 1000:1000 --read-only --tmpfs /tmp:rw,exec,size=4g --shm-size=1g \
  -v "$task_root:/opt/OverDrive_src:ro" -v "$task_root/runs/streaming:/results:rw" \
  -v /home/stark/Code/overdrive_upstream/Bench2Drive:/opt/Bench2Drive:ro \
  -v /home/stark/Code/overdrive_upstream/MindDrive/data:/opt/MindDrive/data:ro \
  -v /home/stark/Code/overdrive_upstream/MindDrive/ckpts:/opt/MindDrive/ckpts:ro \
  -v /home/stark/Code/overdrive_upstream/MindDrive/Bench2DriveZoo/ckpts:/opt/MindDrive/Bench2DriveZoo/ckpts:ro \
  -v /home/stark/Code/overdrive_upstream/MindDrive/team_code:/opt/MindDrive/Bench2DriveZoo/team_code:ro \
  -v "$task_root/runs/streaming/$capture/upstream/team_code/minddrive_b2d_agent.py:/opt/MindDrive/team_code/minddrive_b2d_agent.py:ro" \
  -w /opt/MindDrive \
  -e PYTHONDONTWRITEBYTECODE=1 -e XDG_CACHE_HOME=/tmp/cache -e HF_HOME=/tmp/hf \
  -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
  -e TORCH_HOME=/tmp/torch -e MPLCONFIGDIR=/tmp/matplotlib \
  -e PYTHONPATH=/opt/OverDrive_src/scripts/streaming:/opt/OverDrive_src/research/feature_urgency/inference_overlap:/opt/OverDrive_src:/opt/MindDrive:/opt/Bench2Drive/leaderboard:/opt/Bench2Drive/scenario_runner:/opt/carla_pythonapi \
  "$image" /opt/conda/envs/md/bin/python /opt/OverDrive_src/scripts/streaming/replay_minddrive_state_capture.py \
  --capture "/results/$capture/model_capture" --out "/results/$name" --expected-frames "$frames"
