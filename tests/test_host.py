# SPDX-License-Identifier: Apache-2.0
"""Keep unittest discovery at tests/ limited to host suites."""

import unittest
from pathlib import Path


def load_tests(loader, tests, pattern):
    # Discover each directory separately. Treating tests/benchmarks as a
    # top-level package would shadow the benchmark implementation.
    for suite in ("benchmarks", "connector", "docs"):
        folder = Path(__file__).parent / suite
        tests.addTests(unittest.TestLoader().discover(str(folder), pattern or "test*.py"))
    return tests
