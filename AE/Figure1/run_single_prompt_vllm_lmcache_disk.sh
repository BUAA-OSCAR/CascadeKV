#!/usr/bin/env bash

set -euo pipefail

: "${SUITE_ROOT:?Start this driver with AE/Figure1/run.sh}"
PYTHON=${PYTHON:-$PYTHON_BIN}
MODEL=${MODEL:-$MODEL_ROOT/Qwen2.5-14B}
GPU=${GPU:-0,1}
TP_SIZE=${TP_SIZE:-2}
IO_MODE=${IO_MODE:-odirect}
PROMPT_LEN=${PROMPT_LEN:-16384}
COLD_SETTLE_SECONDS=${COLD_SETTLE_SECONDS:-15}
RESULT_DIR=${RESULT_DIR:-$SUITE_ROOT/results/single-prompt-ssd-gpu/vllm-lmcache}
case "$IO_MODE" in
  odirect)
    LMCACHE_CONFIG=$SUITE_ROOT/single_prompt_vllm_lmcache_disk_odirect_tp2.yaml

    ;;
  buffered)
    LMCACHE_CONFIG=$SUITE_ROOT/single_prompt_vllm_lmcache_disk_buffered.yaml

    ;;
  *)
    printf 'IO_MODE must be odirect or buffered\n' >&2
    exit 2
    ;;
esac
CACHE_DIR=${SINGLE_PROMPT_CACHE_DIR:?}
CACHE_PREPARED=0

# shellcheck source=single_prompt_raid0_common.sh
source "$SUITE_ROOT/single_prompt_raid0_common.sh"

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if [[ "$CACHE_PREPARED" == 1 ]]; then
    clear_cache_dir "$CACHE_DIR" || status=1
  fi
  exit "$status"
}
trap cleanup EXIT INT TERM

[[ "$TP_SIZE" == 1 || "$TP_SIZE" == 2 ]] || {
  printf 'TP_SIZE must be 1 or 2\n' >&2
  exit 2
}
verify_four_ssd_raid0
assert_target_gpus_idle
[[ -d "$MODEL" ]] || {
  printf 'model directory is missing: %s\n' "$MODEL" >&2
  exit 1
}

mkdir -p "$RESULT_DIR" "$WORKSPACE_ROOT/.cache" "$WORKSPACE_ROOT/.config"
clear_cache_dir "$CACHE_DIR"
CACHE_PREPARED=1
"$PYTHON" "$SUITE_ROOT/make_single_prompt_trace.py" \
  --length "$PROMPT_LEN" --output "$RESULT_DIR/prompt-trace.json"
sed "s|^local_disk:.*|local_disk: file://$CACHE_DIR|" "$LMCACHE_CONFIG" >"$RESULT_DIR/lmcache-config.yaml"
LMCACHE_CONFIG=$RESULT_DIR/lmcache-config.yaml
{
  printf 'engine: vllm\nbackend: lmcache_disk_%s\n' "$IO_MODE"
  printf 'model: %s\ngpu: %s\ntp_size: %s\nprompt_len: %s\n' \
    "$MODEL" "$GPU" "$TP_SIZE" "$PROMPT_LEN"
  printf 'unique_measured_prompts: 1\ncold_population_requests: 1\nssd_replay_requests: 1\n'
  printf 'gpu_prefix_cache: false\nlocal_cpu_cache: false\n'
  printf 'raid_device: %s\nraid_members: %s\n' "$RAID_MD_REAL" "${RAID_MEMBERS[*]}"
  printf 'bandwidth_window: LMCache retrieve start to GPU KV placement complete\n'
} >"$RESULT_DIR/manifest.yaml"

capture_raid_stats "$RESULT_DIR/block-stat-before.txt"
set +e
CUDA_VISIBLE_DEVICES="$GPU" \
  PYTHONHASHSEED=0 \
  PYTHONPATH="${LMCACHE_ROOT:-}:${VLLM_ROOT:-}:${PYTHONPATH:-}" \
  VLLM_ALLOW_INSECURE_SERIALIZATION=1 \
  VLLM_NO_USAGE_STATS=1 \
  XDG_CACHE_HOME="$WORKSPACE_ROOT/.cache" \
  XDG_CONFIG_HOME="$WORKSPACE_ROOT/.config" \
  LMCACHE_USE_EXPERIMENTAL=True \
  LMCACHE_TRACK_USAGE=false \
  LMCACHE_LOG_LEVEL=INFO \
  LMCACHE_TRACE_REQUESTS=1 \
  LMCACHE_CONFIG_FILE="$LMCACHE_CONFIG" \
  LMCACHE_BENCH_COLD_SETTLE_SECONDS="$COLD_SETTLE_SECONDS" \
  LMCACHE_BENCH_DROP_FILE_CACHE_DIR="$([[ "$IO_MODE" == buffered ]] && printf '%s' "$CACHE_DIR")" \
  "$PYTHON" "$SUITE_ROOT/vllm_replay.py" "$MODEL" "$RESULT_DIR" \
  >"$RESULT_DIR/server.log" 2>&1
status=$?
set -e
capture_raid_stats "$RESULT_DIR/block-stat-after.txt"
calculate_raid_delta "$RESULT_DIR/block-stat-before.txt" \
  "$RESULT_DIR/block-stat-after.txt" "$RESULT_DIR/block-stat-delta.txt"
if ((status != 0)); then
  tail -120 "$RESULT_DIR/server.log" >&2
  exit "$status"
fi

jq -e --argjson prompt_len "$PROMPT_LEN" '
  .num_unique_prompts == 1 and .repeat_count == 2 and
  (.requests | length) == 2 and .requests[0].phase == "cold" and
  .requests[1].phase == "hit" and
  .requests[1].num_cached_tokens >= ($prompt_len - 256)
' "$RESULT_DIR/request-results.json" >/dev/null
if [[ "$IO_MODE" == odirect ]]; then
  rg -q 'Using O_DIRECT for disk I/O: True' "$RESULT_DIR/server.log"
else
  rg -q 'Using O_DIRECT for disk I/O: False' "$RESULT_DIR/server.log"
  rg -q '\[FILE_PAGE_CACHE_DROP\].*"bytes":[1-9][0-9]*' "$RESULT_DIR/server.log"
fi
"$PYTHON" "$SUITE_ROOT/summarize_single_prompt_ssd_gpu.py" \
  --run-dir "$RESULT_DIR" --engine vllm-lmcache --tp-size "$TP_SIZE" \
  --io-mode "$IO_MODE" \
  --output "$RESULT_DIR/bandwidth-summary.json"
printf 'SINGLE_PROMPT_OK engine=vllm-lmcache result=%s\n' "$RESULT_DIR"
