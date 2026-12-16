"""Fig. 1 reference bandwidth, 48 MiB random reads at QD 4."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devices import AE, spdk_command, spdk_profile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("out", type=Path)
args = p.parse_args()
spdk, config = spdk_profile()
args.out.mkdir(parents=True, exist_ok=False)
(name,) = [
    c["params"]["name"]
    for c in config["subsystems"][0]["config"]
    if c["method"] == "bdev_raid_create"
]
with (args.out / "bdevperf.log").open("w") as log:
    subprocess.run(
        [
            *spdk_command(spdk),
            spdk / "build/examples/bdevperf",
            "-c",
            AE / "bdev.json",
            "-T",
            name,
            "-m",
            os.getenv("AE_CORE_MASK", "0x1"),
            "-s",
            "1024",
            "-q",
            "4",
            "-o",
            "50331648",
            "-w",
            "randread",
            "-t",
            "15",
            "-r",
            f"/tmp/fig1-{os.getpid()}.sock",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )
