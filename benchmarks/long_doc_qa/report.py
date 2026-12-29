# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point for benchmarks.long_doc_qa.results."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.long_doc_qa.results import main

if __name__ == "__main__":
    main()
