#!/usr/bin/env bash
# D42 + D44 clean rebuild.  Builds from two clean Git snapshots, never from a
# mutable bind-mounted checkout.  Runtime data/checkpoints are intentionally
# excluded and must be supplied readonly by run_open_loop_wiring.sh.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
MINDDRIVE_ROOT=${MINDDRIVE_ROOT:-/home/stark/Code/overdrive_upstream/MindDrive}
CARLA_PYTHONAPI_ROOT=${CARLA_PYTHONAPI_ROOT:-/home/stark/software/carla0915/PythonAPI/carla}
CARLA_AGENTS_TREE_SHA256=39402c5ba537750318d35c576612e752c08110e2f3a948ea69a4b780faa96bef
IMAGE=${IMAGE:-overdrive-minddrive-measurement:$(git -C "$ROOT" rev-parse --short=12 HEAD)}
CONTEXT=$(mktemp -d /tmp/minddrive-measurement-context.XXXXXX)
cleanup() { rm -rf "$CONTEXT"; }
trap cleanup EXIT

OVERDRIVE_COMMIT=$(git -C "$ROOT" rev-parse HEAD)
MINDDRIVE_COMMIT=$(git -C "$MINDDRIVE_ROOT" rev-parse HEAD)
# ``git archive`` includes tracked committed paths only.  Runtime data, weights,
# build products and Python caches are intentionally untracked in MindDrive, so
# reject only tracked staged/unstaged edits that could make HEAD an unfaithful
# source snapshot.
git -C "$ROOT" diff --quiet && git -C "$ROOT" diff --cached --quiet || {
  echo "OverDrive has tracked edits; commit or stash before snapshot build" >&2; exit 2; }
git -C "$MINDDRIVE_ROOT" diff --quiet && git -C "$MINDDRIVE_ROOT" diff --cached --quiet || {
  echo "MindDrive has tracked edits; commit or stash before snapshot build" >&2; exit 2; }
[ -f "$CARLA_PYTHONAPI_ROOT/agents/__init__.py" ] || {
  echo "CARLA PythonAPI agents source is missing: $CARLA_PYTHONAPI_ROOT" >&2; exit 2; }
CARLA_AGENTS_ACTUAL_SHA256=$(cd "$CARLA_PYTHONAPI_ROOT" && \
  LC_ALL=C find agents -type f -name '*.py' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')
[ "$CARLA_AGENTS_ACTUAL_SHA256" = "$CARLA_AGENTS_TREE_SHA256" ] || {
  echo "CARLA agents source tree SHA-256 mismatch: $CARLA_AGENTS_ACTUAL_SHA256" >&2; exit 2; }

mkdir -p "$CONTEXT/overdrive" "$CONTEXT/minddrive" "$CONTEXT/carla_pythonapi"
git -C "$ROOT" archive "$OVERDRIVE_COMMIT" | tar -x -C "$CONTEXT/overdrive"
git -C "$MINDDRIVE_ROOT" archive "$MINDDRIVE_COMMIT" | tar -x -C "$CONTEXT/minddrive"
tar --exclude='__pycache__' --exclude='*.pyc' -C "$CARLA_PYTHONAPI_ROOT" -cf - agents | \
  tar -xf - -C "$CONTEXT/carla_pythonapi"
chmod -R u+w "$CONTEXT/carla_pythonapi"
docker build --pull -f "$CONTEXT/overdrive/adapters/minddrive/measurement/Dockerfile" \
  --label "org.overdrive.overdrive_commit=$OVERDRIVE_COMMIT" \
  --label "org.overdrive.minddrive_commit=$MINDDRIVE_COMMIT" \
  --label "org.overdrive.carla_agents_tree_sha256=$CARLA_AGENTS_TREE_SHA256" \
  -t "$IMAGE" "$CONTEXT"
# Locally built images have an immutable image ID but no registry RepoDigest
# until pushed.  Do not turn a successful clean build into a false failure by
# indexing an empty RepoDigests list.
docker image inspect "$IMAGE" --format '{{.Id}} {{json .Config.Labels}}'
