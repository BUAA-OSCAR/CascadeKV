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

from ..common import calibration_files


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
    io = a.profile.copy() if a.profile else dict(example, capacity_gib=512)
    io.pop("chunk_sizing", None)
    io.pop("auto_calibrate", None)
    io["model_config"] = str(a.model_dir / "config.json")
    if not a.profile or a.override_cores:
        io.update(cores=[a.cores[0]], snapshot_core=a.cores[1])
    if a.backend == "io_uring":
        io["storage_path"] = str(pool)
    else:
        # Use the same SPDK benchmark depth even with a historical TP=1 profile.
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
