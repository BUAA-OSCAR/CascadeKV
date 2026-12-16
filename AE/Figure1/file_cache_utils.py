"""Scoped Linux file page-cache controls for buffered-I/O benchmarks."""

from __future__ import annotations

import os
from pathlib import Path


def drop_file_page_cache(directory: Path) -> tuple[int, int]:
    """Flush and evict cached pages for regular files below one directory."""
    directory = directory.resolve(strict=True)
    os.sync()
    file_count = 0
    byte_count = 0
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        file_count += 1
        byte_count += size
    return file_count, byte_count
