# SPDX-License-Identifier: Apache-2.0
"""Start one fresh disposable pool for a native benchmark case."""

import tempfile
from contextlib import contextmanager
from pathlib import Path

from common import process, wait_for


@contextmanager
def scratch_pool(executable, profile, log, env):
    with tempfile.TemporaryDirectory(prefix="ckv-", dir="/tmp") as tmp:
        path = Path(tmp) / "meta.sock"
        command = [executable, "--recreate-blobstore", profile, path]
        with process(command, log, env, shutdown_timeout=120) as child:
            wait_for(child, path.is_socket, 600)
            yield str(path)
        if child.returncode:
            raise RuntimeError(f"ckv-meta failed, check {log}")
