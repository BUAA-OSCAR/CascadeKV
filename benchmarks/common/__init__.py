"""Paths and JSON files shared by the benchmark workloads."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")
