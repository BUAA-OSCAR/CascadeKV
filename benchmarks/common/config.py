"""Resolve storage, model placement and vLLM configuration."""

import os
import re
import shutil
from pathlib import Path

from examples.profiles import SPDK_READ_QD, validate_tp

from . import GIB, ROOT, read
from .accelerator import select_devices

EXAMPLES = {
    "qwen2.5": ROOT / "examples/qwen2.5-14b",
    "deepseek": ROOT / "examples/deepseek-v2-lite",
}


def select_storage(cfg, spdk=None, *, model="qwen2.5", workload="vllm_benchmark"):
    """Resolve storage without changing the workload or staging budget."""
    io = cfg["io"].copy()
    if "chunk_sizing" in io or "auto_calibrate" in io:
        raise ValueError("put offline measurements in calibration.json beside the profile")
    if spdk is not None:
        required = {"devices", "offset_mib", "shm_id", "allow_raw_nvme", "read_priority"}
        optional = {"pool_name", "store_gib"}
        if not required <= spdk.keys() or spdk.keys() - required - optional:
            raise ValueError("use the device settings in examples/spdk.json")
        for key in ("storage_path", "mla_read_pool_mib"):
            io.pop(key, None)
        io.update(spdk, backend="spdk")
    if io["backend"] not in ("spdk", "io_uring"):
        raise ValueError("expected spdk or io_uring")
    if "create_blobstore" in io or "create_pool" in io:
        raise ValueError("pool creation is never a profile setting")
    resolved = dict(cfg, io=io)
    if io["backend"] == "spdk":
        weights = Path(io["model_config"]).parent if model in EXAMPLES else Path(model)
        name = io.setdefault("pool_name", f"benchmark-{weights.name}-{workload}")
        if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,95}", name)
                or name in (".", "..")):
            raise ValueError("set a valid SPDK pool_name in the device profile")
        io["read_qd"] = SPDK_READ_QD
        resolved.pop("scratch_mount", None)
        resolved.pop("scratch_subdir", None)
    return resolved


def validate_raw(io):
    devices = io.get("devices")
    if (io.get("allow_raw_nvme") is not True or not isinstance(devices, list)
            or not 1 <= len(devices) <= 32 or not all(isinstance(d, str) for d in devices)
            or len(set(devices)) != len(devices)
            or any(not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", d)
                   for d in devices)):
        raise ValueError("verify the dedicated SPDK PCI addresses and allow_raw_nvme")


def meta_command(meta, profile, socket, io):
    if io["backend"] == "spdk":
        validate_raw(io)
        if not io.get("pool_name"):
            raise ValueError("SPDK benchmarks require a named pool")
    return [meta, profile, socket]


def capacity_gib(io):
    """Validate the total SSD budget shared by all ranks."""
    gib = io.get("capacity_gib")
    if "capacity" in io or type(gib) is not int or not 0 < gib < 1 << 34:
        raise ValueError("set io.capacity_gib to the storage budget in GiB")
    ranks = io.get("ranks")
    if type(ranks) is not int or ranks < 1 or gib * GIB % ranks:
        raise ValueError("io.capacity_gib must split into whole bytes across io.ranks")
    return gib


def file_scratch(cfg, io=None):
    mount = Path(cfg["scratch_mount"]).resolve()
    scratch = (mount / cfg.get("scratch_subdir", ".")).resolve()
    if io is not None:
        if not mount.is_mount() or mount == Path("/"):
            raise RuntimeError(f"expected a dedicated scratch mount at {mount}")
        if (not scratch.is_relative_to(mount) or not scratch.is_dir()
                or scratch.stat().st_dev != mount.stat().st_dev
                or not os.access(scratch, os.W_OK)):
            raise RuntimeError(f"expected writable scratch directory on {mount}: {scratch}")
        need = (capacity_gib(io) + 4) * GIB
        if shutil.disk_usage(mount).free < need:
            raise RuntimeError("insufficient free space for the cache budget")
    return scratch


def configure(cfg, out, pool, socket, model="qwen2.5", system="cascadekv", workload="vllm_benchmark", *, rocm=False):
    io = cfg["io"].copy()
    if io["backend"] == "io_uring":
        io["storage_path"] = str(pool)
    elif io["backend"] != "spdk" or "storage_path" in io:
        raise ValueError("invalid storage backend or file path")
    devices = [str(i) for i in cfg["gpus"]] if "gpus" in cfg else [str(cfg["gpu"])]
    tp = io["ranks"]
    if system == "cascadekv":
        validate_tp(tp)
    if (
        not devices
        or len(devices) != tp
        or len(set(devices)) != tp
        or any(not i.isdigit() for i in devices)
        or len(io["cores"]) != tp
        or len(set(io["cores"])) != tp
        or io["snapshot_core"] in io["cores"]
    ):
        raise ValueError("expected one distinct GPU and I/O core per rank")
    capacity_gib(io)
    weights = Path(io["model_config"]).parent if model in EXAMPLES else Path(model)
    if model in EXAMPLES and Path(io["model_config"]).name != "config.json":
        raise ValueError("io.model_config must point to the model config.json")
    env = dict(os.environ, AE_BANDWIDTH_DIR=str(out))
    select_devices(env, ",".join(devices), rocm)
    for key in ("CASCADEKV_IO_TRACE", "LMCACHE_CONFIG_FILE", "LMCACHE_MAX_LOCAL_DISK_SIZE",
                "MOONCAKE_CONFIG_PATH", "MOONCAKE_URING_READ_METRICS",
                "MOONCAKE_OFFLOAD_LOCAL_STAGING", "MOONCAKE_OFFLOAD_LOCAL_HOST_COPY"):
        env.pop(key, None)
    connector = dict(
        kv_connector="CascadeKVConnector",
        kv_connector_module_path="cascadekv.connector",
        kv_role="kv_both",
        kv_connector_extra_config=dict(
            io_config=str(out / "io.json"),
            metadata_socket=str(socket),
            cache_namespace=f"benchmark-{weights.name}-{workload}",
            async_restore=True,
        ),
    )
    if "model" in cfg["engine"]:
        raise ValueError("set the weights path with io.model_config or --model")
    if "kv_transfer_config" in cfg["engine"]:
        raise ValueError("the benchmark manages kv_transfer_config")
    if "staging_gib" in cfg:
        raise ValueError("Set io.staging_gib to the instance budget in GiB")
    if system != "cascadekv":
        connector = dict(kv_connector="LMCacheConnectorV1", kv_role="kv_both")
    engine = dict(
        dtype="bfloat16",
        tensor_parallel_size=tp,
        enforce_eager=True,
        trust_remote_code=True,
        gpu_memory_utilization=0.90,
        max_num_seqs=64,
        max_model_len=100256,
        enable_prefix_caching=True,
        async_scheduling=False,
        hf_overrides={},
        kv_transfer_config=connector,
    )
    engine.update(cfg["engine"])
    if rocm and not engine.get("attention_backend") and not (engine.get("attention_config") or {}).get("backend"):
        if model in EXAMPLES:
            engine["attention_backend"] = "TRITON_MLA" if model == "deepseek" else "TRITON_ATTN"
        elif (weights / "config.json").is_file():
            engine["attention_backend"] = (
                "TRITON_MLA" if read(weights / "config.json").get("kv_lora_rank") else "TRITON_ATTN"
            )
    engine["model"] = str(weights.resolve())
    if engine["async_scheduling"] is not False or engine["enable_prefix_caching"] is not True:
        raise ValueError("use synchronous scheduling and enable prefix caching for comparisons")
    if engine["dtype"] != "bfloat16":
        raise ValueError("These examples require BF16")
    if engine["tensor_parallel_size"] != tp or engine["cpu_offload_gb"] != 0:
        raise ValueError("expected matching TP and no parameter offload")
    if workload == "vllm_benchmark" and not 0 < cfg["prompt_tokens"] <= engine["max_model_len"] - 16:
        raise ValueError("leave room for 16 generated tokens")
    io["model_config"] = str((Path(engine["model"]) / "config.json").resolve())
    return io, engine, env


def cpu_binding(cfg):
    node = str(cfg["numa_node"])
    cpu_root = Path(f"/sys/devices/system/node/node{node}")
    cpus = {int(p.name[3:]) for p in cpu_root.glob("cpu[0-9]*")} & os.sched_getaffinity(
        0
    )
    reserved = {*cfg["io"]["cores"], cfg["io"]["snapshot_core"]}
    if not reserved < cpus:
        raise ValueError("Check numa_node, cores and snapshot_core")
    return node, ",".join(map(str, sorted(cpus - reserved)))
