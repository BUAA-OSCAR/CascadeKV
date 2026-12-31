# SPDX-License-Identifier: Apache-2.0
"""Run on one idle CUDA or HIP GPU with TMPDIR on a private O_DIRECT filesystem."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def run(build, layout):
    cores = sorted(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory(prefix="ckv-portable-") as tmp:
        root = Path(tmp)
        pool = root / "pool"
        path = root / "io.json"
        mla = layout == "mla"
        heads = 4 if layout == "replica" else 8
        model = root / "config.json"
        shape = (
            dict(num_hidden_layers=27, kv_lora_rank=512, qk_rope_head_dim=64)
            if mla
            else dict(
                num_hidden_layers=48,
                num_attention_heads=40,
                num_key_value_heads=heads,
                head_dim=128,
            )
        )
        model.write_text(json.dumps(shape))

        def session(tp, phase, key, calibrated=False, batch_dma=False):
            config = dict(
                backend="io_uring",
                storage_path=str(pool),
                capacity=4,
                ranks=tp,
                model_config=str(model),
                cores=cores[:tp],
                snapshot_core=cores[tp],
                read_priority=True,
            )
            if nic := os.getenv("CKV_TEST_H2D_NIC"):
                config["h2d_nics"] = [nic] * tp
                if mla:
                    config["h2d_rdma_qd"] = 4
            elif batch_dma:
                config["mla_batch_dma"] = True
            if mla and tp == 2 and phase not in ("async", "multi"):
                config["mla_read_pool_mib"] = 8  # force reuse of one slot
            if phase in ("bounded", "async", "multi") or (layout == "page" and tp == 2):
                config["staging_gib"] = 1
            calibration = root / "calibration.json"
            if calibrated:
                measurements = dict(
                    ssd_gib_s=8,
                    h2d_gib_s=16,
                    control_us=0.25,
                    dseq_kib=128,
                    ssd_count=2,
                    stripe_kib=128,
                )
                calibration.write_text(json.dumps(measurements))
            else:
                calibration.unlink(missing_ok=True)
            path.write_text(json.dumps(config))
            sock = root / f"{phase}-{key}-{tp}.sock"
            owner = subprocess.Popen([build / "ckv-meta", path, sock])
            try:
                for _ in range(500):
                    if sock.exists() or owner.poll() is not None:
                        break
                    time.sleep(0.01)
                assert sock.exists()
                command = [build / "portable_gpu_test", path, sock, phase, key]
                subprocess.run(command, check=True, timeout=60)
                if (mla and tp == 2 or tp > heads) and phase == "write":
                    # Reuse all published shards before a restart.
                    subprocess.run(
                        [*command[:-2], "staged", key], check=True, timeout=60
                    )
                if (
                    layout == "page"
                    and (phase, key, tp) == ("read", "1", 2)
                    or mla
                    and (phase, key, tp) == ("read", "a", 2)
                ):
                    # With no owner restart, the next lookup must claim new
                    # fences and read the block again after both GPUs retire.
                    subprocess.run(command, check=True, timeout=60)
                assert sum(p.stat().st_size for p in (pool / "data").glob("*.dat")) == (
                    4 * (7962624 if mla else (6 * heads) << 20)
                )
            finally:
                owner.terminate()
                assert owner.wait(timeout=10) == 0

        print(layout, flush=True)
        if layout == "replica":
            # Four distinct KV heads, each replicated on two workers at TP8.
            session(2, "write", "a")
            session(8, "read", "a")
            session(8, "skip", "a", True)
            session(8, "write", "b", True)
            session(8, "multi", "b")
            session(8, "async", "b")
            session(4, "read", "b")
            session(2, "read", "b")
            return
        if layout == "page":
            # Store four writer layouts in the same pool. Each run restarts
            # ckv-meta, so restoring a stage hit cannot mask bad SSD bytes.
            sizes = [int(t) for t in os.getenv("CKV_TEST_TPS", "1,2,4,8").split(",")]
            for writer in sizes:
                session(writer, "write", str(writer))
            for reader in sizes:
                for writer in sizes:
                    session(reader, "read", str(writer))
                    session(reader, "skip", str(writer), True)
            return
        session(1, "write", "a")
        session(1, "read", "a", True)
        session(2, "read", "a", True)
        session(2, "skip", "a")
        session(2, "write", "b", True)
        session(1, "read", "b")
        session(2, "read", "b")
        session(2, "overflow", "b")
        session(2, "bounded", "b")
        session(2, "partial", "c")
        # Only the primary is required to complete an MLA write.
        session(1, "read", "c")
        session(2, "multi", "b")
        session(2, "async", "b")
        # Opt in to batch DMA for one read, then return to the device default.
        session(1, "read", "b", batch_dma=True)
        session(1, "read", "a")


if __name__ == "__main__":
    for mode in ("page", "mla", "replica"):
        run(Path(sys.argv[1]).resolve(), mode)
