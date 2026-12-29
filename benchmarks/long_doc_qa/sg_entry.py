# SPDX-License-Identifier: Apache-2.0
"""Use the native SGLang HTTP server, retaining a fractional decimal GB input."""

import os
import sys
from pathlib import Path

from sglang.launch_server import (
    kill_process_tree,
    load_plugins,
    prepare_server_args,
    run_server,
)

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.common import write

if __name__ == "__main__":
    load_plugins()
    argv = sys.argv[1:]
    i = argv.index("--hicache-size")
    size = float(argv[i + 1])
    # The allocator reserves 10 GiB. Pass decimal GB without CLI rounding.
    argv[i + 1] = str(int(size))
    args = prepare_server_args(argv)
    args.hicache_size = size
    print("EFFECTIVE HICACHE SIZE", args.hicache_size, flush=True)

    write(
        "effective.json",
        {
            "host_GiB": size * 1e9 / 2**30,
            "host_decimal_GB": size,
            "group_increment_GiB": 50,
            "reserve_GiB": 10,
        },
    )
    try:
        run_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
