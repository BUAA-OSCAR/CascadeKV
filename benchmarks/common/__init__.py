"""Paths and JSON files shared by the benchmark workloads."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30


def read(path):
    return json.loads(Path(path).read_text())


def calibration_files(profile):
    """Keep the optional measurements beside the generated io.json."""
    if profile is None:
        return {}
    path = Path(profile).with_name("calibration.json")
    if not path.exists():
        return {}
    if not path.is_file() or path.stat().st_size > 8192:
        raise ValueError(f"Expected a small calibration file at {path}")
    record = read(path)
    required = {"ssd_gib_s", "h2d_gib_s", "control_us", "dseq_kib"}
    if not isinstance(record, dict) or not required <= record.keys():
        raise ValueError(f"Expected offline measurements in {path}")
    return {path.name: record}


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")
