#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
export CKV_PREFIX=${CKV_PREFIX:-"$root/build/uring/install"}
export CUDA_HOME=${CUDA_HOME:-"$root/.toolkit/nvidia/cu13"}
export PATH="$root/.venv/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CKV_PREFIX/cascadekv${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The test host has a separate, instrumented vLLM installation.
export PYTHONPATH="$CKV_PREFIX:${VLLM_PYTHON:-$root/fig8/python}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
exec python3 -B "$here/benchmark.py" "$@"
