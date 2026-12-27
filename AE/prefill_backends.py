"""Storage profiles for the TP2 prefill experiments."""

import socket
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ckv_service import scratch_pool
from common import process, read, wait_for, write
from devices import AE, disk_device, spdk_profile

GIB = 1 << 30
SSD_HOST_GIB = 50
MOONCAKE_SEGMENT_GIB = 38
MOONCAKE_CLIENT_GIB = 1
MOONCAKE_OFFLOAD_GIB = 1
MODELS = {
    "qwen2.5": ("Qwen2.5-14B", 24576),
    "deepseek": ("deepseek-V2-Lite-16b", 7776),
    "qwen3": ("Qwen3-30B-A3B", 12288),
}
BASELINES = ("cpu", "disk", "gds", "mooncake", "cascadekv")
STAGES = ("base", "cc", "cc_scheduler", "full")
NATIVE_CASES = (*STAGES, "cascadekv")


def snapshot_core(env, mask):
    core = int(env.get("AE_SNAPSHOT_CORE", mask.bit_length()))
    if not 0 <= core < 1024 or mask & (1 << core):
        raise ValueError("choose AE_SNAPSHOT_CORE outside AE_IO_MASK")
    return core


def native(root, model, backend, mask, bdev, core):
    stage = "full" if backend == "cascadekv" else backend
    ops = bdev["subsystems"][0]["config"]
    devices = [
        op["params"]["traddr"]
        for op in ops
        if op["method"] == "bdev_nvme_attach_controller"
    ]
    cores = [i for i in range(mask.bit_length()) if mask & 1 << i]
    if len(devices) != 4 or len(set(devices)) != 4 or mask <= 0 or len(cores) != 2:
        raise ValueError("expected four SSDs and two I/O cores")
    size = MODELS[model][1] * 1024
    capacity = 512 * GIB // size
    profile = root / "io.json"
    write(
        profile,
        dict(
            allow_raw_nvme=True,
            snapshot_core=core,
            devices=devices,
            cores=cores,
            ranks=2,
            shm_id=7142,
            offset_mib=1024,
            capacity=capacity,
            block_bytes=size,
            auto_calibrate=stage == "full",
            read_priority=stage in ("cc_scheduler", "full"),
            replicated_mla=False,
        ),
    )
    return dict(
        kv_connector="CascadeKVConnector",
        kv_connector_module_path="cascadekv.connector",
        kv_role="kv_both",
        kv_connector_extra_config=dict(
            stage=stage,
            capacity=capacity,
            staging_gib=25,
            io_config=str(profile.resolve()),
            cache_namespace=f"ae-{model}",
            metadata_socket=str(root.resolve() / "meta.sock"),
            async_restore=False,
        ),
    )


def lmcache(root, model, backend, env, cache):
    config = dict(
        chunk_size=256,
        local_cpu=backend in ("cpu", "disk"),
        max_local_cpu_size={
            # DeepSeek MLA keeps a single copy on rank 0.
            "cpu": 200 if model == "deepseek" else 100,
            "disk": SSD_HOST_GIB,
            "gds": 0,
            "mooncake": SSD_HOST_GIB
            - MOONCAKE_SEGMENT_GIB
            - MOONCAKE_CLIENT_GIB
            - MOONCAKE_OFFLOAD_GIB,
        }[backend],
        use_layerwise=False,
        enable_async_loading=False,
        save_unfull_chunk=True,
        py_enable_gc=False,
    )
    if backend == "cpu" and model == "deepseek":
        config["extra_config"] = dict(save_only_first_rank=True)
    elif backend == "disk":
        config.update(
            local_disk=f"file://{cache}",
            max_local_disk_size=512,
            extra_config={"use_odirect": True},
        )
    elif backend == "gds":
        config.update(
            gds_path=str(cache),
            gds_path_sharding="by_gpu",
            cufile_buffer_size=12 * 1024,
            extra_config=dict(
                save_only_first_rank=False, use_cufile=True, use_direct_io=True
            ),
        )
        write(
            root / "cufile.json",
            dict(
                properties=dict(allow_compat_mode=False, rdma_dynamic_routing=False),
                fs={"generic": {"posix_unaligned_writes": False}},
            ),
        )
        env["CUFILE_ENV_PATH_JSON"] = str(root / "cufile.json")
    elif backend == "mooncake":
        config.update(
            remote_url="mooncakestore://127.0.0.1:50051/",
            remote_serde="naive",
            blocking_timeout_secs=900,
            extra_config=dict(
                save_chunk_meta=False,
                local_hostname="127.0.0.1",
                metadata_server="http://127.0.0.1:8005/metadata",
                protocol="tcp",
                master_server_address="127.0.0.1:50051",
                global_segment_size=MOONCAKE_SEGMENT_GIB * GIB,
                local_buffer_size=MOONCAKE_CLIENT_GIB * GIB,
                transfer_timeout=900,
                mooncake_prefer_local_alloc=True,
                mooncake_ssd_offload_path=str(cache),
            ),
        )
        env.update(
            MOONCAKE_OFFLOAD_USE_URING="true",
            MOONCAKE_OFFLOAD_FILE_STORAGE_PATH=str(cache),
            MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR="bucket_storage_backend",
            MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=str(MOONCAKE_OFFLOAD_GIB * GIB),
            MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=str(512 * GIB),
            MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT="1",
            MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE=str(512 * GIB),
            MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES=str(512 * GIB),
            MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS="1",
            MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="10000",
        )
    if backend in ("disk", "mooncake"):
        # MLA otherwise creates the storage pool only on rank 0.
        config["extra_config"]["save_only_first_rank"] = False
        config["lookup_server_worker_ids"] = [0, 1]
    write(root / "lmcache.yaml", config)
    env.update(
        LMCACHE_CONFIG_FILE=str(root / "lmcache.yaml"),
        LMCACHE_USE_EXPERIMENTAL="True",
        LMCACHE_TRACK_USAGE="false",
    )
    return dict(kv_connector="LMCacheConnectorV1", kv_role="kv_both")


def port_open(port):
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


@contextmanager
def storage(root, model, backend, env, dry_run):
    with ExitStack() as stack:
        if backend in NATIVE_CASES:
            mask = int(env.get("AE_IO_MASK", "0x3"), 0)
            bdev = read(AE / "bdev.json") if dry_run else spdk_profile()[1]
            connector = native(
                root, model, backend, mask, bdev, snapshot_core(env, mask)
            )
            if not dry_run:
                args = connector["kv_connector_extra_config"]
                args["metadata_socket"] = stack.enter_context(
                    scratch_pool(
                        "ckv-meta", args["io_config"], root / "ckv-meta.log", env
                    )
                )
        else:
            cache = None
            if backend != "cpu":
                raid = Path(env["RAID_MOUNT"]).resolve()
                if dry_run:
                    cache = raid / "preview"
                else:
                    disk_device(raid)
                    if root.is_relative_to(raid):
                        raise ValueError("keep OUT outside the cache array")
                    cache = Path(
                        stack.enter_context(
                            tempfile.TemporaryDirectory(prefix="ae-", dir=raid)
                        )
                    )
            connector = lmcache(root, model, backend, env, cache)
            if backend == "mooncake" and not dry_run:
                if any(port_open(p) for p in (50051, 8005, 9003)):
                    raise RuntimeError(
                        "Mooncake ports 50051, 8005 and 9003 must be free"
                    )
                commands = {
                    8005: [
                        "mooncake_http_metadata_server",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "8005",
                    ],
                    50051: [
                        "mooncake_master",
                        "--rpc_port=50051",
                        "--metrics_port=9003",
                        "--rpc_thread_num=16",
                        "--enable_offload=true",
                        "--offload_on_evict=false",
                        "--eviction_high_watermark_ratio=0.90",
                        "--eviction_ratio=0.05",
                        "--logtostderr=true",
                    ],
                }
                for port, cmd in commands.items():
                    proc = stack.enter_context(
                        process(cmd, root / f"{cmd[0]}.log", env)
                    )
                    wait_for(proc, lambda: port_open(port), 90)
        yield connector
