#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
exec bash "$root/benchmarks/run-vllm.sh" --model qwen2.5 "$@"
