"""Temporary metadata service for the volatile Ascend build."""

from contextlib import contextmanager
import json
import os
import subprocess
import time
from uuid import uuid4

from cascadekv import _cascadekv as native
from vllm.config import KVTransferConfig


@contextmanager
def storage(root, block_bytes, capacity, ranks=1, **options):
    if native.DEVICE != "npu" or not getattr(native, "TEST_STORAGE", False):
        raise RuntimeError("Build with CASCADEKV_ASCEND and CASCADEKV_TEST_STORAGE")
    profile, socket = root / "io.json", root / "meta.sock"
    profile.write_text(
        json.dumps(
            dict(
                allow_raw_nvme=True,
                devices=["ffff:ff:1f.7"],
                cores=list(range(ranks)),
                snapshot_core=ranks,
                ranks=ranks,
                capacity=capacity,
                offset_mib=1,
                shm_id=1,
                block_bytes=block_bytes,
                read_priority=False,
                replicated_mla=False,
            )
        )
    )
    service = subprocess.Popen([os.environ["CKV_TEST_META"], profile, socket])
    try:
        deadline = time.monotonic() + 10
        while not socket.is_socket():
            if service.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("metadata service failed to start")
            time.sleep(0.01)
        yield KVTransferConfig(
            kv_connector="CascadeKVConnector",
            kv_connector_module_path="cascadekv.connector",
            kv_role="kv_both",
            engine_id=uuid4().hex,
            kv_connector_extra_config=dict(
                capacity=capacity,
                staging_gib=1,
                io_config=str(profile),
                metadata_socket=str(socket),
                cache_namespace="ascend-test",
                **options,
            ),
        )
    finally:
        service.terminate()
        service.wait(timeout=10)
