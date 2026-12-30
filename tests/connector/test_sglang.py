# SPDX-License-Identifier: Apache-2.0
"""Control native completion order without a GPU or a running server."""

from importlib.metadata import PackageNotFoundError, version
from itertools import count
import unittest
from unittest.mock import Mock


try:
    HAS_LINKER = version("sglang") == "1.0.1"
except PackageNotFoundError:
    HAS_LINKER = False


@unittest.skipUnless(HAS_LINKER, "requires the SGLang extra")
class PrefetchTest(unittest.TestCase):
    def setUp(self):
        import torch
        from cascadekv.sglang import CascadeKVLinker

        self.linker = linker = object.__new__(CascadeKVLinker)
        linker._loads = {}
        linker._ids = count()
        linker._session = Mock()
        linker._completions = Mock()
        linker.record_transfer_ready = Mock()
        self.transfer = [Mock(keys=["page"], device_indices=torch.arange(256))]

    def test_later_read_finishes_during_submit(self):
        linker = self.linker
        first = linker.prefetch(self.transfer)
        waiter = linker._completions.submit.call_args.args[0]
        linker._session.wait_finished.side_effect = ["1", "0"]

        def submit(*args):
            waiter()
            return True

        linker._session.prefetch.side_effect = submit
        second = linker.prefetch(self.transfer)
        self.assertTrue(second.result(timeout=0))
        self.assertFalse(first.done())
        linker._completions.submit.call_args.args[0]()
        self.assertTrue(first.result(timeout=0))
        self.assertFalse(linker._loads)

    def test_rejected_and_failed_submit(self):
        linker = self.linker
        linker._session.prefetch.side_effect = [False, RuntimeError("submit")]
        self.assertIsNone(linker.prefetch(self.transfer))
        with self.assertRaisesRegex(RuntimeError, "submit"):
            linker.prefetch(self.transfer)
        self.assertFalse(linker._loads)
        linker._completions.submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
