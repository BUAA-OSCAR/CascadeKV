# SPDX-License-Identifier: Apache-2.0
"""Check benchmark startup evidence and the effective workload CPU list."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.benchmark import initial_cache
from benchmarks.common.processes import check_cpu_affinity


class Conditions(unittest.TestCase):
    def test_effective_affinity(self):
        with patch("os.sched_getaffinity", return_value={7, 2, 4}) as affinity:
            check_cpu_affinity("2,4,7")
            affinity.assert_called_once_with(0)
            with self.assertRaisesRegex(RuntimeError, "CPU affinity mismatch"):
                check_cpu_affinity("2,4", 123)
            affinity.assert_called_with(123)

    def test_cache_at_first_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for system in ("lmcache", "mooncake"):
                self.assertEqual(initial_cache(root, dict(system=system)),
                                 dict(initial_cache_state="cold"))
            run = dict(system="cascadekv", backend="spdk", create_pool=False)
            log = root / "meta.log"
            for count, state in [(0, "cold"), (42, "populated")]:
                line = f"CascadeKV recovered {count} committed blocks in 23 us\n"
                log.write_text("startup\n" + line + "shutdown\n")
                self.assertEqual(initial_cache(root, run),
                                 dict(initial_cache_state=state, initial_committed_blocks=count))
            for change in [dict(create_pool=True), dict(backend="io_uring")]:
                with self.assertRaisesRegex(RuntimeError, "new cache"):
                    initial_cache(root, dict(run, **change))
            for bad in ["", line * 2, line.replace("42", "unknown")]:
                log.write_text(bad)
                with self.assertRaisesRegex(RuntimeError, "recovery record"):
                    initial_cache(root, run)
