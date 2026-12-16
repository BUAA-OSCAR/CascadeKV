"""Read-only checks for the dedicated storage devices. Never change bindings."""

import json
import os
import re
import subprocess
from pathlib import Path

AE = Path(__file__).resolve().parent


def spdk_profile(path=None, count=4):
    default = AE.parent / "spdk"
    spdk = Path(path or os.getenv("SPDK_ROOT", default)).resolve()
    profile = json.loads((AE / "bdev.json").read_text())
    config = profile["subsystems"][0]["config"]
    bdfs = [
        c["params"]["traddr"]
        for c in config
        if c["method"] == "bdev_nvme_attach_controller"
    ]
    if len(set(bdfs[:count])) != count:
        raise ValueError("check the NVMe addresses in AE/bdev.json")
    for addr in bdfs[:count]:
        if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", addr):
            raise ValueError(
                f"replace {addr!r} in AE/bdev.json with a dedicated NVMe PCI address"
            )
        driver = (Path("/sys/bus/pci/devices") / addr / "driver").resolve(strict=True)
        if driver.name not in {"uio_pci_generic", "vfio-pci"}:
            raise ValueError(f"{addr} uses {driver.name}, expected SPDK mode")
        lock = Path("/dev/shm") / f"ckv-disk-{addr}"
        if lock.exists():
            # A previous privileged run may own this file. Check for an
            # active kernel lock without opening the worker's private file.
            st = lock.stat()
            device = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
            if device in Path("/proc/locks").read_text().split():
                raise RuntimeError(f"CascadeKV is still using {addr}")
    return spdk, profile


def spdk_command(spdk, gpu=None):
    elevate = os.geteuid() != 0 and os.getenv("AE_SUDO") == "1"
    cmd = ["sudo", "env"] if elevate else ["env"]
    paths = [
        str(spdk / lib)
        for lib in ("build/lib", "dpdk/build/lib", "isa-l/.libs", "isa-l-crypto/.libs")
    ]
    if gpu:
        cmd += [f"CUDA_VISIBLE_DEVICES={gpu}", "CUDA_DEVICE_ORDER=PCI_BUS_ID"]
        if os.getenv("CUDA_HOME"):
            paths.append(str(Path(os.environ["CUDA_HOME"]).resolve() / "lib64"))
    if not elevate and os.getenv("LD_LIBRARY_PATH"):
        paths.append(os.environ["LD_LIBRARY_PATH"])
    return [*cmd, "LD_LIBRARY_PATH=" + ":".join(paths)]


def disk_device(raid):
    source = subprocess.check_output(
        ["findmnt", "-n", "-o", "SOURCE", "-M", str(raid)], text=True
    )
    device = Path(source.strip()).resolve(strict=True).name
    sys = Path("/sys/class/block") / device
    if (sys / "md/level").read_text().strip() != "raid0" or len(
        list((sys / "slaves").iterdir())
    ) != 4:
        raise ValueError(f"{raid} must be a dedicated four-member RAID0")
    return sys / "stat"
