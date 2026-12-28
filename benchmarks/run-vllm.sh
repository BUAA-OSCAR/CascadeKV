#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
if [[ -n "${CKV_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="$CKV_PREFIX/cascadekv${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONPATH="$CKV_PREFIX${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ -n "${VLLM_PYTHON:-}" ]]; then
  export PYTHONPATH="$VLLM_PYTHON${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
exec python3 -B "$here/benchmark.py" "$@"
