"""Shared JSON I/O and service lifetime management."""

import json
import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager


def validate_tp(tp):
    if type(tp) is not int or tp not in (1, 2, 4, 8):
        raise ValueError("CascadeKV requires TP 1, 2, 4 or 8")


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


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


def port_open(port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0
