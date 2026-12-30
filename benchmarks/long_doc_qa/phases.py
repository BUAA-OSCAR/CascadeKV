# SPDX-License-Identifier: Apache-2.0
"""LongQA workload identity and offline CascadeKV pool checks."""

import hashlib
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

from examples.profiles import SPDK_READ_QD

from ..common import GIB, calibration_files

DOCUMENTS = {"qwen": 16, "deepseek": 100}
DOCUMENT_LENGTH = 32768
TOKEN_BYTES = {"qwen": 196608, "deepseek": 31104}
DEFAULT_POOL_GIB = 512


def checkpoint_blocks(count, length):
    return count * (length // 256 - 1)


def needs_checkpoint(phase, devices):
    return phase == "fill" or (phase == "full" and not devices)


def block_bytes(path):
    # Match KVLayout::resolve_kv for the benchmark's TP=1 BF16 service.
    model = json.loads(path.read_text())
    if isinstance(model, dict) and model.get("text_config") is not None:
        model = model["text_config"]

    def dimension(key):
        value = model.get(key) if isinstance(model, dict) else None
        if type(value) is not int or value <= 0:
            raise ValueError(f"invalid {key} in {path}")
        return value

    layers = dimension("num_hidden_layers")
    if model.get("kv_lora_rank") is not None:
        width = dimension("kv_lora_rank") + dimension("qk_rope_head_dim")
    else:
        heads = dimension("num_attention_heads")
        kv = heads if model.get("num_key_value_heads") is None else dimension("num_key_value_heads")
        if model.get("head_dim") is None:
            dim, remainder = divmod(dimension("hidden_size"), heads)
            if remainder:
                raise ValueError(f"cannot infer head_dim in {path}")
        else:
            dim = dimension("head_dim")
        if heads % kv:
            raise ValueError(f"invalid KV head count in {path}")
        width = 2 * kv * dim
    size = 256 * 2 * layers * width
    if size % 4096 or size > GIB:
        raise ValueError(f"unsupported KV block size in {path}")
    return size


def capacity_plan(a):
    profile = a.profile or {"capacity_gib": DEFAULT_POOL_GIB}
    config = a.model_dir / "config.json"
    estimate = a.dry_run and not config.is_file()
    size = TOKEN_BYTES[a.model] * 256 if estimate else block_bytes(config)
    key = "capacity" if "capacity" in profile else "capacity_gib"
    value = profile[key]
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    count = value if key == "capacity" else value * GIB // size
    if not 1 <= count <= 2**31 - 1:
        raise ValueError("capacity must fit 1 to 2147483647 logical KV blocks")
    # Slots::target is a recycling watermark. Do not depend on a transient
    # overshoot being captured before the background recycler runs.
    target = count - min(count // 8, max(64, count // 50))
    required = 0
    if needs_checkpoint(a.phase, a.devices):
        required = checkpoint_blocks(DOCUMENTS[a.model], DOCUMENT_LENGTH)
        if target < required:
            raise ValueError(
                f"{a.phase} needs a checkpoint of {required} blocks, "
                f"pool holds {count} blocks with a recycling target of {target}. "
                "Increase capacity or capacity_gib."
            )
    free_gib = 0
    if a.backend == "io_uring" and a.phase != "query":
        # Scale the original 550 GiB check for 512 GiB, with at least 4 GiB extra.
        payload = (count * size + GIB - 1) // GIB
        free_gib = payload + max(4, (payload * 38 + 511) // 512)
    return dict(
        estimated=estimate, block_bytes=size, capacity_blocks=count,
        recycling_target=target, checkpoint_blocks=required, free_gib=free_gib,
    )


def documents(n, length):
    text = " ".join(["hi"] * length)
    return [f"{i} {text}" for i in range(n)]


def prompt_hashes(n, length, repeat, seed):
    # An independent reference for checking both new runs and archived prompts.
    warm = [hashlib.sha256(p.encode()).hexdigest() for p in documents(n, length)]
    query = warm * repeat
    random.Random(seed).shuffle(query)
    return warm, query


def configure(a, parser):
    if a.system != "cascadekv":
        if a.phase != "full" or a.backend or a.io_config or a.pool_dir or a.pool_name:
            parser.error("pool options and split phases require --system cascadekv")
        return
    profile = json.loads(a.io_config.read_text()) if a.io_config else {}
    if a.io_config and (not isinstance(profile, dict) or "backend" not in profile):
        parser.error("--io-config must be a standalone service profile with backend")
    if "chunk_sizing" in profile or "auto_calibrate" in profile:
        parser.error("put offline measurements in calibration.json beside --io-config")
    a.backend = a.backend or profile.get("backend", "io_uring")
    if (
        a.backend not in ("io_uring", "spdk")
        or profile.get("backend", a.backend) != a.backend
    ):
        parser.error("backend does not match --io-config")
    if profile and (
        profile.get("ranks") != 1
        or sum(k in profile for k in ("capacity", "capacity_gib")) != 1
    ):
        parser.error("use a TP=1 service profile with capacity or capacity_gib")
    if a.backend == "spdk":
        if a.ssd_dir or a.pool_dir or a.devices or "storage_path" in profile:
            parser.error(
                "SPDK devices belong in --io-config, omit file and Linux device options"
            )
        if (
            not profile.get("devices")
            or profile.get("allow_raw_nvme") is not True
        ):
            parser.error(
                "SPDK needs --io-config for a formatted named store with allow_raw_nvme"
            )
        name = a.pool_name or profile.get("pool_name")
        if (
            not name
            or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,95}", name)
            or name in (".", "..")
        ):
            parser.error("specify a valid SPDK pool_name or --pool-name")
        profile["pool_name"] = name
    else:
        if a.pool_name or "pool_name" in profile or "store_gib" in profile:
            parser.error("use --pool-dir for io_uring")
        path = a.pool_dir or profile.get("storage_path")
        if path:
            if a.ssd_dir:
                parser.error(
                    "use one pool location, omit --ssd-dir for an explicit path"
                )
            a.pool_dir = Path(path).expanduser().absolute()
            if a.pool_dir.is_symlink() or a.pool_dir.resolve() == Path("/"):
                parser.error("choose a dedicated pool directory")
            a.ssd_dir = a.pool_dir.parent
        elif not a.ssd_dir and not a.dry_run:
            parser.error("io_uring requires --pool-dir, --ssd-dir or storage_path")
    a.profile = profile
    a.calibration = calibration_files(a.io_config)


def service_profile(a, example, pool):
    io = a.profile.copy() if a.profile else dict(example, capacity_gib=DEFAULT_POOL_GIB)
    io["model_config"] = str(a.model_dir / "config.json")
    if not a.profile or a.override_cores:
        io.update(cores=[a.cores[0]], snapshot_core=a.cores[1])
    if a.backend == "io_uring":
        io["storage_path"] = str(pool)
        io.setdefault("read_qd", 32)
    else:
        io["read_qd"] = SPDK_READ_QD
    return io


def pool_command(tool, op, profile):
    # Use the same effective profile for the offline helper and ckv-meta.
    # Do not forward any format or recreate switches.
    with tempfile.TemporaryDirectory(prefix="longqa-") as tmp:
        path = Path(tmp) / "io.json"
        path.write_text(json.dumps(profile))
        return subprocess.check_output([tool, op, "--config", path], text=True)


def inspect(tool, profile):
    info = pool_command(tool, "info", profile)
    match = re.search(r"\bcommitted=(\d+)\b", info)
    if not match or int(match[1]) == 0:
        raise ValueError("no committed KV blocks in this pool, run fill first")
    return int(match[1])


def prepare_pool(tool, profile, phase):
    if phase == "query":
        return inspect(tool, profile)
    if profile["backend"] == "spdk":
        # The named directory rejects duplicate names atomically.
        if not profile.get("pool_name"):
            raise ValueError("a named SPDK pool is required")
        pool_command(tool, "create", profile)
    else:
        Path(profile["storage_path"]).mkdir()
    return 0
