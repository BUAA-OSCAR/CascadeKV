#!/usr/bin/env python3
"""Compare CascadeKV with each storage backend."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prefill import main

if __name__ == "__main__":
    main("7-8")
