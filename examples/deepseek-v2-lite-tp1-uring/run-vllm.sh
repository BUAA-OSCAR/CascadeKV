#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# Both examples use the same benchmark launcher and bandwidth accounting.
exec "$here/../qwen2.5-14b-tp1-uring/run-vllm.sh" "$@" --model deepseek
