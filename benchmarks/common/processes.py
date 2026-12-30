"""Manage local servers for the comparison workloads."""

import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager


def check_cpu_affinity(mask, pid=0):
    """Verify the effective Linux CPU list after numactl has applied the binding."""
    actual = ",".join(map(str, sorted(os.sched_getaffinity(pid))))
    if actual != mask:
        raise RuntimeError(f"CPU affinity mismatch: expected {mask}, got {actual}")


@contextmanager
def process(command, logfile, env, shutdown_timeout=30):
    with logfile.open("w") as log:
        child = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield child
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(shutdown_timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def wait_for(server, healthy, timeout):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if server.poll() is not None:
            raise RuntimeError(
                f"service exited on startup, check its log ({server.args[0]})"
            )
        if healthy():
            return
        time.sleep(1)
    raise TimeoutError(f"service did not become ready ({server.args[0]})")


def metadata_ready(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
        sock.settimeout(1)
        return sock.connect_ex(str(path)) == 0


def port_open(port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0
