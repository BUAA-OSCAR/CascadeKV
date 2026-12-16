#!/usr/bin/env python3
"""Measure incremental prefill reductions across CascadeKV stages."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prefill import main

if __name__ == "__main__":
    main("9")
