# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point for benchmarks.vllm_benchmark.runner."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.vllm_benchmark.runner import main

if __name__ == "__main__":
    main()
