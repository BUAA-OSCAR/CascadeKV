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
def storage(root, model_config, capacity, **options):
    if native.DEVICE != "npu" or not getattr(native, "TEST_STORAGE", False):
        raise RuntimeError("Build with CASCADEKV_ASCEND and CASCADEKV_TEST_STORAGE")
    profile, socket = root / "io.json", root / "meta.sock"
    model = root / "config.json"
    model.write_text(json.dumps(model_config))
    profile.write_text(
        json.dumps(
            dict(
                allow_raw_nvme=True,
                pool_name="test",
                devices=["ffff:ff:1f.7"],
                cores=[0],
                snapshot_core=1,
                ranks=1,
                capacity=capacity,
                offset_mib=1,
                shm_id=1,
                model_config=str(model),
                staging_gib=1,
                read_priority=False,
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
                io_config=str(profile),
                metadata_socket=str(socket),
                cache_namespace="ascend-test",
                **options,
            ),
        )
    finally:
        service.terminate()
        service.wait(timeout=10)
