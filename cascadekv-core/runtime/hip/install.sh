#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build with the selected interpreter, never install into its site-packages.
set -euo pipefail
if [[ $# -lt 1 || $1 != /* ]]; then
  echo "Usage: $0 /absolute/new-prefix [extra CMake arguments]" >&2
  exit 2
fi
prefix=$1
shift
root=$(cd "$(dirname "$0")/../../.." && pwd)
python_bin=${PYTHON:-python3}
rocm=${ROCM_PATH:-/opt/rocm}
arch=${PYTORCH_ROCM_ARCH:-gfx90a}
"$python_bin" - <<'PY'
import pybind11, torch
if not torch.version.hip:
    raise SystemExit("Select a ROCm PyTorch interpreter before building")
print("PyTorch", torch.__version__, "HIP", torch.version.hip, "pybind11", pybind11.__version__)
PY
mkdir -m 700 -- "$prefix"
build="$prefix/build"
cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES="$arch" -DCMAKE_HIP_COMPILER="$rocm/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$rocm" -DCMAKE_PREFIX_PATH="$rocm" \
  -DPython_EXECUTABLE="$(command -v "$python_bin")" -DBUILD_TESTING=ON \
  -DCKV_STORAGE_BACKEND=io_uring "$@" -DCASCADEKV_HIP=ON -DCASCADEKV_VLLM=ON
cmake --build "$build" --parallel "${JOBS:-8}"
cmake --install "$build" --prefix "$prefix"
cp "$root"/cascadekv-connector/cascadekv/*.py "$prefix/cascadekv/"
PYTHONPATH="$prefix${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" - "$prefix" <<'PY'
import sys
from pathlib import Path
from cascadekv import _cascadekv
if Path(_cascadekv.__file__).resolve().parent != Path(sys.argv[1]).resolve() / "cascadekv":
    raise SystemExit("Different CascadeKV package shadows the install prefix")
print(_cascadekv.__file__)
PY
"$prefix/bin/ckv-calibrate" --help
printf 'CascadeKV HIP installed under %s\n' "$prefix"
