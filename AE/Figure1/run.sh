#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 spdk|buffered|direct|mooncake RESULTS" >&2
  exit 2
fi
SUITE_ROOT=$(cd -- "$(dirname -- "$0")" && pwd -P)
export SUITE_ROOT
export PYTHON_BIN=${PYTHON_BIN:-python3}
export MODEL_ROOT=${MODEL_ROOT:-$HOME/models}
export ENV_DIR=${ENV_DIR:-$("$PYTHON_BIN" -c 'import sys;print(sys.prefix)')}
export GPU=${AE_GPUS:-0,1} TP_SIZE=2 PROMPT_LEN=16384
export RAID_MOUNT=${RAID_MOUNT:-/mnt/lmcache-raid0}
WORKSPACE_ROOT=$(realpath -m "$2")
export WORKSPACE_ROOT
export RESULT_DIR="$WORKSPACE_ROOT/$1"
case "$1" in
  spdk) exec "$PYTHON_BIN" "$SUITE_ROOT/spdk.py" "$RESULT_DIR" ;;
  buffered | direct) script=run_single_prompt_vllm_lmcache_disk.sh ;;
  mooncake) script=run_single_prompt_sglang_mooncake_disk.sh ;;
  *)
    echo "Unknown case" >&2
    exit 2
    ;;
esac
export IO_MODE=odirect MOONCAKE_URING_READ_METRICS=1
if [[ $1 == buffered ]]; then export IO_MODE=buffered; fi
source "$SUITE_ROOT/single_prompt_raid0_common.sh"
verify_four_ssd_raid0
mkdir -p "$WORKSPACE_ROOT"
mkdir "$RESULT_DIR"
SINGLE_PROMPT_CACHE_DIR=$(mktemp -d "$RAID_MOUNT/fig01.XXXXXXXX")
export SINGLE_PROMPT_CACHE_DIR
trap 'rmdir -- "$SINGLE_PROMPT_CACHE_DIR" 2>/dev/null || true' EXIT
bash "$SUITE_ROOT/$script"
