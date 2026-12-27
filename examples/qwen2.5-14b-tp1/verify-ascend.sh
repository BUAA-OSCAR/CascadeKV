#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo "Usage: $0 MODEL_DIR CONNECTOR_JSON NEW_OUTPUT_DIR" >&2
  exit 2
fi

root=$(cd "$(dirname "$0")/../.." && pwd)
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0}
export PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
exec python "$root/tests/ascend_vllm.py" "$1" --tp 1 --sync --connector "$2" --out "$3"
