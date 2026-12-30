# SPDX-License-Identifier: Apache-2.0
"""Exercise TP=1 workers with a real accelerator and a private SPDK malloc bdev."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def run(build):
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    if "CASCADEKV_TEST_STORAGE:STRING=MALLOC" not in cache:
        raise RuntimeError("Requires a dedicated -DCASCADEKV_TEST_STORAGE=MALLOC build")
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) < 2:
        raise RuntimeError("Two CPU cores are required")
    layouts = {
        "GQA": dict(num_hidden_layers=48, num_attention_heads=40,
                    num_key_value_heads=8, head_dim=128),
        "MLA": dict(num_hidden_layers=27, kv_lora_rank=512, qk_rope_head_dim=64),
    }
    for name, geometry in layouts.items():
        for flags in ([], ["--async"]):
            with tempfile.TemporaryDirectory(prefix="ckv-malloc-") as tmp:
                root = Path(tmp)
                model, profile, sock = root / "model.json", root / "io.json", root / "m.sock"
                model.write_text(json.dumps(geometry))
                # memory_io.cpp only accepts this sentinel. The bdev opens no PCI devices.
                cfg = dict(backend="spdk", devices=["ffff:ff:1f.7"], allow_raw_nvme=True,
                           ranks=1, cores=cores[:1], snapshot_core=cores[1], shm_id=1,
                           capacity=20, offset_mib=1, model_config=str(model),
                           read_priority=False, read_qd=16, pool_name="test")
                profile.write_text(json.dumps(cfg))
                print(name, "async" if flags else "sync", flush=True)
                owner = subprocess.Popen([build / "ckv-meta-test", profile, sock])
                try:
                    deadline = time.monotonic() + 10
                    while not sock.is_socket():
                        if owner.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError("SPDK test metadata service failed to start")
                        time.sleep(0.02)
                    subprocess.run([build / "ckv-roundtrip", *flags, profile, sock],
                                   timeout=130, check=True)
                finally:
                    owner.terminate()
                    owner.wait(timeout=15)
                if owner.returncode:
                    raise RuntimeError(f"Metadata service exited with {owner.returncode}")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
