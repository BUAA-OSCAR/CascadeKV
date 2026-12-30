# SPDX-License-Identifier: Apache-2.0
"""Device selection and preflight shared by the benchmark launchers."""

import json
import subprocess
import sys
from pathlib import Path


def select_devices(env, gpus, rocm):
    if rocm:
        for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
            env.pop(key, None)
        env["ROCR_VISIBLE_DEVICES"] = gpus
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        env.setdefault("VLLM_ROCM_USE_AITER", "0")
    else:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpus)


def check_devices(env, gpus, rocm):
    if rocm:
        # Never initialize HIP in the launcher or keep its memory allocation alive.
        output = subprocess.check_output(
            [sys.executable, "-B", __file__, str(len(gpus.split(",")))], env=env, text=True
        )
        return json.loads(output)
    cmd = ["nvidia-smi", "-i", gpus, "--format=csv,noheader"]
    if subprocess.check_output([*cmd, "--query-compute-apps=pid"]).strip():
        raise RuntimeError("selected GPU is already in use")
    return subprocess.check_output([*cmd, "--query-gpu=name"], text=True).splitlines()


def _hip_model(cuda, index):
    name = (cuda.get_device_name(index) or "").strip()
    if name and name.lower() != "unknown":
        return name

    # Some ROCm builds leave the name empty. Use the visible device's PCI
    # address, not its ordinal or gfx target (several boards share gfx90a).
    props = cuda.get_device_properties(index)
    try:
        bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        product = Path("/sys/bus/pci/devices", bdf, "product_name").read_text().strip()
    except (AttributeError, OSError, TypeError, ValueError):
        return "unknown"
    return product if product and product.lower() != "unknown" else "unknown"


def hip_models(count):
    import torch
    from cascadekv import _cascadekv as native

    if native.BACKEND != "hip" or not torch.version.hip or torch.cuda.device_count() != count:
        raise RuntimeError("Select ROCm PyTorch and one visible HIP device per rank")
    names = []
    for i in range(count):
        free, total = torch.cuda.mem_get_info(i)
        if total - free > 1 << 30:
            raise RuntimeError(f"HIP device {i} is already in use")
        names.append(_hip_model(torch.cuda, i))
    return names


if __name__ == "__main__":
    print(json.dumps(hip_models(int(sys.argv[1]))))
