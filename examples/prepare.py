#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate a persistent service profile without starting a service or opening a disk."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.profiles import SPDK_READ_QD, validate_tp


def prepare(example, tp, model_dir, output, storage_path=None):
    """Use the same model, TP and memory settings as the benchmark."""
    validate_tp(tp)
    model = model_dir.resolve() / "config.json"
    if not model.is_file():
        raise ValueError(f"missing local model configuration: {model}")
    template = "benchmark.json" if tp == 1 else f"benchmark-tp{tp}.json"
    io = json.loads((example / template).read_text())["io"]
    if io["ranks"] != tp:
        raise ValueError("template and requested TP differ")
    # Derive the block size from the live model, including when TP changes.
    io["model_config"] = str(model)
    if storage_path is None:
        # Only produce a disabled profile. Raw access and creation are separate
        # explicit steps, even when the user has edited the device template.
        devices = Path(__file__).with_name("spdk.json")
        raw = json.loads(devices.read_text())
        io.update(backend="spdk", pool_name=example.resolve().name,
                  devices=raw["devices"], offset_mib=raw["offset_mib"],
                  shm_id=raw["shm_id"], allow_raw_nvme=False, read_qd=SPDK_READ_QD,
                  read_priority=raw["read_priority"])
    else:
        io.update(backend="io_uring", storage_path=str(storage_path.resolve()))

    output = output.resolve()
    connector = json.loads((example / "connector.json").read_text())
    connector["kv_connector_extra_config"].update(
        io_config=str(output / "io.json"), metadata_socket=str(output / "metadata.sock")
    )
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a new or empty configuration directory")
    for name, data in (("io.json", io), ("connector.json", connector)):
        with (output / name).open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path, help="model directory under examples/")
    parser.add_argument("--model-dir", required=True, type=Path, help="local model weights")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    storage = parser.add_mutually_exclusive_group(required=True)
    storage.add_argument("--storage-path", type=Path, help="persistent io_uring pool")
    storage.add_argument("--spdk", action="store_true", help="generate a disabled raw-device profile")
    args = parser.parse_args()
    try:
        prepare(args.example, args.tp, args.model_dir, args.output, args.storage_path)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Configuration directory: {args.output.resolve()}")


if __name__ == "__main__":
    main()
