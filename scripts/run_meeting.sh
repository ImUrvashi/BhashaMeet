#!/usr/bin/env bash
# Run the full BhashaMeet pipeline on one recording, on the 2 GPUs with the most free memory.
#
#   ./scripts/run_meeting.sh meeting.wav --lang hi [--id NAME] [--force]
#
# On a machine without GPUs (e.g. the cluster head node) it re-runs itself on GPU_HOST over ssh.
# Settings: BHASHAMEET_DATA (required; may live in .env), GPU_HOST (default: compute),
#           MIN_FREE_MB per GPU (default 30000; the 27B LLM needs ~2 x 28 GB).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[ -f .env ] && set -a && . ./.env && set +a
: "${BHASHAMEET_DATA:?set BHASHAMEET_DATA (e.g. in $ROOT/.env)}"
GPU_HOST="${GPU_HOST:-compute}"
MIN_FREE_MB="${MIN_FREE_MB:-30000}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  args=""
  for a in "$@"; do args+=" $(printf '%q' "$a")"; done
  exec ssh -o BatchMode=yes "$GPU_HOST" "bash $(printf '%q' "$ROOT/scripts/run_meeting.sh")$args"
fi

export BHASHAMEET_DATA PATH="$HOME/.local/bin:$PATH"
export HF_HOME="${HF_HOME:-$BHASHAMEET_DATA/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
  | sort -t, -k2 -nr | awk -F', ' -v m="$MIN_FREE_MB" '$2 >= m {print $1}' | head -2 | paste -sd,)"
if [ "$(echo "$GPUS" | tr ',' '\n' | grep -c .)" -lt 2 ]; then
  echo "[run] need 2 GPUs with >= ${MIN_FREE_MB} MB free; none available now:" >&2
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader >&2
  exit 2
fi
echo "[run] host $(hostname -s), GPUs $GPUS"
CUDA_VISIBLE_DEVICES="$GPUS" exec .venv/bin/bhashameet run "$@"
