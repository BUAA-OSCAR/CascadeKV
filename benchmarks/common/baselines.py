"""LMCache Disk and Mooncake Store through LMCacheConnectorV1."""

from . import GIB
from .config import capacity_gib
from .processes import port_open, process, wait_for

SSD_HOST_GIB = 50
MOONCAKE_SEGMENT_GIB = 38
MOONCAKE_CLIENT_GIB = 1
MOONCAKE_OFFLOAD_GIB = 1
MOONCAKE_DISK_LIMITS = (
    "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES",
    "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE",
    "MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES",
)


def profile(system, cache, io):
    mooncake = system == "mooncake"
    ranks = io["ranks"]
    disk_bytes = capacity_gib(io) * GIB // ranks
    config = dict(
        chunk_size=256,
        local_cpu=not mooncake,
        max_local_cpu_size=SSD_HOST_GIB,
        use_layerwise=False,
        enable_async_loading=False,
        save_unfull_chunk=True,
        py_enable_gc=False,
        lookup_server_worker_ids=list(range(ranks)),
    )
    env = {}
    if not mooncake:
        config.update(
            local_disk=f"file://{cache}",
            max_local_disk_size=disk_bytes / GIB,
            extra_config={"use_odirect": True},
        )
    else:
        config["max_local_cpu_size"] -= (
            MOONCAKE_SEGMENT_GIB + MOONCAKE_CLIENT_GIB + MOONCAKE_OFFLOAD_GIB
        )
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
            MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT="1",
            MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS="1",
            MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS="10000",
        )
        env.update(dict.fromkeys(MOONCAKE_DISK_LIMITS, str(disk_bytes)))
        env["MOONCAKE_URING_READ_METRICS"] = "1"
    config["extra_config"]["save_only_first_rank"] = False
    return config, env


def start_mooncake(stack, root, env):
    if any(port_open(p) for p in (50051, 8005, 9003)):
        raise RuntimeError("Mooncake ports 50051, 8005 and 9003 must be free")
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
            "--rpc_address=127.0.0.1",
            "--metrics_port=9003",
            "--metrics_host=127.0.0.1",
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
