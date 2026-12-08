#!/usr/bin/env bash
# D44 container-native wiring run.  It is deliberately not a formal M4b
# measurement until the D42 clean rebuild log and this run's provenance pass
# review.  Core (py311) and adapter (released py38) share this container's PID
# namespace and AF_UNIX sockets.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
MINDDRIVE_ROOT=${MINDDRIVE_ROOT:-/home/stark/Code/overdrive_upstream/MindDrive}
IMAGE=${IMAGE:?set IMAGE to the digest-qualified D44 image}
RUNS_ROOT=${RUNS_ROOT:-$ROOT/runs}
MANIFEST=${MANIFEST:-manifests/m4b_minddrive_open_loop_l1_wiring.yaml}
TAG=${TAG:-m4b_minddrive_d44_wiring}
mkdir -p "$RUNS_ROOT"

docker run --rm --gpus all \
  -v "$MINDDRIVE_ROOT/data:/opt/MindDrive/data:ro" \
  -v "$MINDDRIVE_ROOT/ckpts:/opt/MindDrive/ckpts:ro" \
  -v "$MINDDRIVE_ROOT/Bench2DriveZoo:/opt/MindDrive/Bench2DriveZoo:ro" \
  -v "$ROOT/manifests:/opt/OverDrive/manifests:ro" \
  ${MOUNT_ADAPTERS:+-v "$ROOT/adapters:/opt/OverDrive/adapters:ro"} \
  -v "$RUNS_ROOT:/runs" \
  "$IMAGE" bash -lc '
set -euo pipefail
cd /opt/OverDrive
STREAM=/runs/streams/minddrive_open_loop_l1_smoke8
[[ ! -e "$STREAM" ]] || { echo "refusing to overwrite stream: $STREAM" >&2; exit 2; }
/opt/conda/envs/avh/bin/python adapters/minddrive/measurement/build_l1_stream.py \
  --infos /opt/MindDrive/data/infos/b2d_infos_val_smoke8.pkl --output "$STREAM"
/opt/conda/envs/avh/bin/python -m avh.cli stream validate "$STREAM"
echo "D44_WIRING_ONLY: no formal M4b conclusion; D42 rebuild evidence required"
/opt/conda/envs/avh/bin/avh run "'"$MANIFEST"'" \
  --runs-root /runs --repo-root /opt/OverDrive --tag "'"$TAG"'"
'
