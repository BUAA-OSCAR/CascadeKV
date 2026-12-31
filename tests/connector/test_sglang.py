# SPDX-License-Identifier: Apache-2.0
"""Exercise prefetch completion and shutdown without a GPU or a running server."""

import asyncio
from importlib.metadata import PackageNotFoundError, version
from itertools import count
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, call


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
        linker.forward_stream = None
        self.transfer = [Mock(keys=["page"], device_indices=torch.arange(256))]

    def test_later_read_finishes_during_submit(self):
        linker = self.linker
        first = linker.prefetch(self.transfer)
        linker._session.prefetch.assert_called_once_with("0", ["page"], [0], None)
        waiter = linker._completions.submit.call_args.args[0]
        linker._session.wait_finished.side_effect = ["1", "0"]

        def submit(*args):
            waiter()
            return True

        linker._session.prefetch.side_effect = submit
        linker.forward_stream = SimpleNamespace(cuda_stream=0)
        second = linker.prefetch(self.transfer)
        linker._session.prefetch.assert_called_with("1", ["page"], [0], 0)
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


@unittest.skipUnless(HAS_LINKER, "requires the SGLang extra")
class ShutdownTest(unittest.TestCase):
    def setUp(self):
        from cascadekv import sglang_shutdown

        self.hook = sglang_shutdown
        self.rpc = AsyncMock(return_value=SimpleNamespace(success=True))
        self.config = dict(
            linker_module_path="cascadekv.sglang", linker="CascadeKVLinker"
        )
        args = dict(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="dynamic",
            unified_cache_external_linker_config=self.config,
        )
        self.engine = SimpleNamespace(
            loop=asyncio.new_event_loop(),
            tokenizer_manager=SimpleNamespace(update_cache_linker=self.rpc),
            server_args=SimpleNamespace(resolved_dict=lambda: args),
        )
        self.addCleanup(self.engine.loop.close)

    def test_busy_then_idle_and_atexit(self):
        self.rpc.side_effect = [
            SimpleNamespace(success=False, message="Reject: scheduler is not idle."),
            SimpleNamespace(success=True),
        ]
        self.hook._before_shutdown(self.engine)
        self.hook._before_shutdown(self.engine)
        self.assertEqual(self.rpc.await_args_list, [call(attach=False)] * 2)

    def test_async_detach(self):
        self.engine.loop.run_until_complete(self.hook.detach(self.engine))
        self.hook._before_shutdown(self.engine)
        self.rpc.assert_awaited_once_with(attach=False)

    def test_unrelated_or_incomplete_engine(self):
        self.hook._before_shutdown(SimpleNamespace(tokenizer_manager=None))
        self.engine._attached = True
        self.hook._before_shutdown(self.engine)
        self.engine._attached = False
        self.config["linker"] = "OtherLinker"
        self.hook._before_shutdown(self.engine)
        self.rpc.assert_not_called()

    def test_failure_does_not_block_process_cleanup(self):
        self.rpc.return_value = SimpleNamespace(success=False, message="rejected")
        with self.assertLogs(self.hook.logger, "ERROR") as records:
            self.hook._before_shutdown(self.engine)
        self.assertIn("rejected", records.output[0])
        self.hook._before_shutdown(self.engine)
        self.rpc.assert_awaited_once_with(attach=False)

    def test_unresponsive_scheduler(self):
        async def stalled(**kwargs):
            await asyncio.Event().wait()

        self.rpc.side_effect = stalled
        with self.assertRaises(asyncio.TimeoutError):
            self.engine.loop.run_until_complete(
                self.hook.detach(self.engine, timeout=0.05)
            )
        self.assertFalse(asyncio.all_tasks(self.engine.loop))


if __name__ == "__main__":
    unittest.main()
