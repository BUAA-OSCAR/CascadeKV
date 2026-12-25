#!/usr/bin/env bash

set -euo pipefail

: "${SUITE_ROOT:?Start this driver with AE/Figure1/run.sh}"
ENV_DIR=${ENV_DIR:-$CONDA_ENV_DIR}
PYTHON=${PYTHON:-$ENV_DIR/bin/python}
MOONCAKE_CLIENT_BIN=${MOONCAKE_CLIENT_BIN:-$ENV_DIR/bin/mooncake_client}
MODEL=${MODEL:-$MODEL_ROOT/Qwen2.5-14B}
GPU=${GPU:-0,1}
TP_SIZE=${TP_SIZE:-2}
IO_MODE=${IO_MODE:-odirect}
PROMPT_LEN=${PROMPT_LEN:-16384}
EVICTION_PROMPTS=${EVICTION_PROMPTS:-4}
HICACHE_SIZE_GIB=${HICACHE_SIZE_GIB:-$((4 / TP_SIZE))}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-$((PROMPT_LEN + 1024))}
MOONCAKE_LOCAL_BUFFER_BYTES=${MOONCAKE_LOCAL_BUFFER_BYTES:-4294967296}
MOONCAKE_BUCKET_SIZE_LIMIT_BYTES=${MOONCAKE_BUCKET_SIZE_LIMIT_BYTES:-268435456}
MOONCAKE_BUCKET_KEYS_LIMIT=${MOONCAKE_BUCKET_KEYS_LIMIT:-64}
MOONCAKE_LOCAL_HOST_COPY=${MOONCAKE_LOCAL_HOST_COPY:-0}
MOONCAKE_GLOBAL_SEGMENT_SIZE=${MOONCAKE_GLOBAL_SEGMENT_SIZE:-8 GB}
MOONCAKE_EVICTION_HIGH_WATERMARK=${MOONCAKE_EVICTION_HIGH_WATERMARK:-0.25}
MOONCAKE_EVICTION_RATIO=${MOONCAKE_EVICTION_RATIO:-0.75}
STORAGE_SETTLE_SECONDS=${STORAGE_SETTLE_SECONDS:-15}
RESULT_DIR=${RESULT_DIR:-$SUITE_ROOT/results/single-prompt-ssd-gpu/sglang-mooncake}
OFFLOAD_DIR=${SINGLE_PROMPT_CACHE_DIR:?}
MASTER_PID=
CLIENT_PID=
CACHE_PREPARED=0

# shellcheck source=single_prompt_raid0_common.sh
source "$SUITE_ROOT/single_prompt_raid0_common.sh"

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  stop_pid "$CLIENT_PID"
  stop_pid "$MASTER_PID"
  if [[ "$CACHE_PREPARED" == 1 ]]; then
    clear_cache_dir "$OFFLOAD_DIR" || status=1
  fi
  exit "$status"
}
trap cleanup EXIT INT TERM

port_ready() {
  local port=$1
  (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null
}

[[ "$TP_SIZE" == 1 || "$TP_SIZE" == 2 ]] || {
  printf 'TP_SIZE must be 1 or 2\n' >&2
  exit 2
}
[[ "$IO_MODE" == odirect ]] || {
  printf 'Mooncake requires IO_MODE=odirect\n' >&2
  exit 2
}
verify_four_ssd_raid0
assert_target_gpus_idle
[[ -d "$MODEL" ]] || {
  printf 'model directory is missing: %s\n' "$MODEL" >&2
  exit 1
}

mkdir -p "$RESULT_DIR"
clear_cache_dir "$OFFLOAD_DIR"
CACHE_PREPARED=1
"$PYTHON" "$SUITE_ROOT/make_single_prompt_trace.py" \
  --length "$PROMPT_LEN" --output "$RESULT_DIR/prompt-trace.json"
{
  printf 'engine: sglang\nbackend: mooncake_disk_%s\n' "$IO_MODE"
  printf 'model: %s\ngpu: %s\ntp_size: %s\nprompt_len: %s\n' \
    "$MODEL" "$GPU" "$TP_SIZE" "$PROMPT_LEN"
  printf 'unique_measured_prompts: 1\ncold_population_requests: 1\nssd_replay_requests: 1\n'
  printf 'eviction_prompts_excluded: %s\nhicache_size_gib_per_rank: %s\n' \
    "$EVICTION_PROMPTS" "$HICACHE_SIZE_GIB"
  printf 'max_total_tokens: %s\n' "$MAX_TOTAL_TOKENS"
  printf 'mooncake_local_buffer_bytes: %s\n' "$MOONCAKE_LOCAL_BUFFER_BYTES"
  printf 'mooncake_bucket_size_limit_bytes: %s\n' \
    "$MOONCAKE_BUCKET_SIZE_LIMIT_BYTES"
  printf 'mooncake_bucket_keys_limit: %s\n' "$MOONCAKE_BUCKET_KEYS_LIMIT"
  printf 'mooncake_local_host_copy: %s\n' "$MOONCAKE_LOCAL_HOST_COPY"
  printf 'mooncake_global_segment_size: %s\n' "$MOONCAKE_GLOBAL_SEGMENT_SIZE"
  printf 'mooncake_client_bin: %s\n' "$MOONCAKE_CLIENT_BIN"
  printf 'mooncake_eviction_high_watermark: %s\n' \
    "$MOONCAKE_EVICTION_HIGH_WATERMARK"
  printf 'mooncake_eviction_ratio: %s\n' "$MOONCAKE_EVICTION_RATIO"
  printf 'raid_device: %s\nraid_members: %s\n' "$RAID_MD_REAL" "${RAID_MEMBERS[*]}"
  printf 'bandwidth_window: first Mooncake SSD get start to final GPU H2D completion\n'
} >"$RESULT_DIR/manifest.yaml"

for port in 25151 25152 19003; do
  if port_ready "$port"; then
    echo "Port $port is already in use" >&2
    exit 1
  fi
done
"$ENV_DIR/bin/mooncake_master" --rpc_port=25151 --metrics_port=19003 \
  --enable_offload=true --offload_on_evict=true \
  --eviction_high_watermark_ratio="$MOONCAKE_EVICTION_HIGH_WATERMARK" \
  --eviction_ratio="$MOONCAKE_EVICTION_RATIO" \
  --logtostderr=true >"$RESULT_DIR/master.log" 2>&1 &
MASTER_PID=$!
for _ in $(seq 1 60); do
  port_ready 25151 && break
  kill -0 "$MASTER_PID" 2>/dev/null || {
    tail -100 "$RESULT_DIR/master.log" >&2
    exit 1
  }
  sleep 1
done
port_ready 25151 || {
  printf 'Mooncake master timeout\n' >&2
  exit 1
}

MOONCAKE_OFFLOAD_FILE_STORAGE_PATH="$OFFLOAD_DIR" \
  MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=bucket_storage_backend \
  MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES="$MOONCAKE_LOCAL_BUFFER_BYTES" \
  MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=68719476736 \
  MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=68719476736 \
  MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES=68719476736 \
  MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES="$MOONCAKE_BUCKET_SIZE_LIMIT_BYTES" \
  MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT="$MOONCAKE_BUCKET_KEYS_LIMIT" \
  MOONCAKE_OFFLOAD_LOCAL_STAGING=1 \
  MOONCAKE_OFFLOAD_LOCAL_HOST_COPY="$MOONCAKE_LOCAL_HOST_COPY" \
  MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=1 \
  MOONCAKE_OFFLOAD_USE_URING=true \
  MC_STORE_CLIENT_METRIC=1 MC_STORE_CLIENT_METRIC_INTERVAL=1 \
  MC_STORE_CLIENT_METRIC_BANDWIDTH=1 \
  "$MOONCAKE_CLIENT_BIN" --master_server_address=127.0.0.1:25151 \
  --host=127.0.0.1 --protocol=tcp --port=25152 \
  --global_segment_size="$MOONCAKE_GLOBAL_SEGMENT_SIZE" --enable_offload=true \
  --metadata_server=P2PHANDSHAKE --threads=4 --logtostderr=true \
  >"$RESULT_DIR/client.log" 2>&1 &
CLIENT_PID=$!
for _ in $(seq 1 60); do
  port_ready 25152 && break
  kill -0 "$CLIENT_PID" 2>/dev/null || {
    tail -100 "$RESULT_DIR/client.log" >&2
    exit 1
  }
  sleep 1
done
port_ready 25152 || {
  printf 'Mooncake client timeout\n' >&2
  exit 1
}

capture_raid_stats "$RESULT_DIR/block-stat-before.txt"
set +e
CUDA_VISIBLE_DEVICES="$GPU" PYTHONHASHSEED=0 \
  SGLANG_ALLOW_SMALLER_HOST_KV_CACHE=1 \
  SGLANG_BENCHMARK_TRANSFER_METRICS=1 \
  PYTHONPATH="${SGLANG_ROOT:?}/python:${LMCACHE_ROOT:-}:${PYTHONPATH:-}" \
  "$PYTHON" "$SUITE_ROOT/benchmark_sglang_prefix_caching_metrics.py" \
  "$MODEL" "$RESULT_DIR" "$SUITE_ROOT/mooncake_tp2.json" \
  "$HICACHE_SIZE_GIB" "$MAX_TOTAL_TOKENS" "$EVICTION_PROMPTS" "$STORAGE_SETTLE_SECONDS" \
  >"$RESULT_DIR/server.log" 2>&1
status=$?
set -e
capture_raid_stats "$RESULT_DIR/block-stat-after.txt"
calculate_raid_delta "$RESULT_DIR/block-stat-before.txt" \
  "$RESULT_DIR/block-stat-after.txt" "$RESULT_DIR/block-stat-delta.txt"
stop_pid "$CLIENT_PID"
CLIENT_PID=
stop_pid "$MASTER_PID"
MASTER_PID=
if ((status != 0)); then
  tail -120 "$RESULT_DIR/server.log" >&2
  exit "$status"
fi

jq -e --argjson prompt_len "$PROMPT_LEN" '
  .num_unique_prompts == 1 and .repeat_count == 2 and
  (.requests | length) == 2 and
  .requests[1].cached_tokens_details.storage >= ($prompt_len - 64) and
  ((.requests[1].cached_tokens_details.device // 0) == 0) and
  ((.requests[1].cached_tokens_details.host // 0) == 0)
' "$RESULT_DIR/request-results.json" >/dev/null
if rg -qi 'INVALID_KEY|load failure|insufficient space|BUFFER_OVERFLOW|(mooncake|hicache|offload|uring|o_direct).*fallback' \
  "$RESULT_DIR/server.log" "$RESULT_DIR/client.log" "$RESULT_DIR/master.log"; then
  printf 'Mooncake logs contain a cache failure or fallback\n' >&2
  exit 1
fi
"$PYTHON" "$SUITE_ROOT/summarize_single_prompt_ssd_gpu.py" \
  --run-dir "$RESULT_DIR" --engine sglang-mooncake --tp-size "$TP_SIZE" \
  --io-mode "$IO_MODE" \
  --output "$RESULT_DIR/bandwidth-summary.json"
printf 'SINGLE_PROMPT_OK engine=sglang-mooncake result=%s\n' "$RESULT_DIR"
