"""Real NPU round trips with the test-only single-worker storage target."""

from contextlib import ExitStack
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from ascend_storage import storage
from cascadekv import _cascadekv as native

if native.DEVICE != "npu" or not getattr(native, "TEST_STORAGE", False):
    raise unittest.SkipTest("requires the volatile Ascend build")


class AscendTest(unittest.TestCase):
    def round_trip(self, mla, asynchronous, stage, page):
        import torch_npu  # noqa: F401

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        widths = (512, 64) if mla else (512, 512)
        layers = 10
        shape = dict(num_hidden_layers=layers, num_attention_heads=1)
        if mla:
            shape.update(kv_lora_rank=widths[0], qk_rope_head_dim=widths[1])
        else:
            shape.update(head_dim=widths[0])
        stack = ExitStack()
        self.addCleanup(stack.close)
        transfer = stack.enter_context(
            storage(
                root,
                shape,
                4,
                async_restore=asynchronous,
                stage=stage,
            )
        )
        cls = KVConnectorFactory.get_connector_class(transfer)
        config = NS(
            kv_transfer_config=transfer,
            parallel_config=NS(
                tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
            ),
            scheduler_config=NS(async_scheduling=False, max_num_batched_tokens=2048),
            model_config=NS(
                use_mla=mla,
                model="ascend-test",
                revision=None,
                dtype=torch.bfloat16,
                enforce_eager=True,
            ),
            cache_config=NS(cache_dtype="auto", prefix_caching_hash_algo="sha256"),
        )
        names = [str(i) for i in range(layers)]
        cache = NS(
            kv_cache_groups=[NS(kv_cache_spec=NS(block_size=page), layer_names=names)]
        )
        scheduler = cls(config, KVConnectorRole.SCHEDULER, cache)
        self.addCleanup(scheduler.shutdown)
        worker = cls(config, KVConnectorRole.WORKER, cache)
        self.addCleanup(worker.shutdown)
        count = 512 // page
        source = list(range(0, count * 2, 2))
        target = list(reversed(range(1, count * 2, 2)))
        pools = {
            name: tuple(
                torch.randn(2 * count + 1, page, 1, width, dtype=torch.bfloat16).to(
                    "npu"
                )
                for width in widths
            )
            for name in names
        }
        # The test has one rank and no distributed process group.
        with patch(
            "cascadekv.connector.get_tensor_model_parallel_rank", return_value=0
        ):
            worker.register_kv_caches(pools)
        tensors = [t for pair in pools.values() for t in pair]
        saved = [t.cpu()[source].clone() for t in tensors]
        request = NS(
            request_id="save",
            num_tokens=513,
            block_hashes=[bytes([i]) * 32 for i in range(count)],
        )

        def allocate(pages, hits):
            scheduler.update_state_after_alloc(
                request, NS(get_block_ids=lambda: [pages + [2 * count]]), hits
            )

        def step(new):
            plan = scheduler.build_connector_meta(
                NS(
                    scheduled_new_reqs=new,
                    num_scheduled_tokens={"save": 513},
                    scheduled_cached_reqs=NS(req_ids=[]),
                )
            )
            worker.bind_connector_metadata(plan)
            worker.start_load_kv(None)
            worker.wait_for_save()
            worker.clear_connector_metadata()

        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))
        allocate(source, 0)
        # Make the latest KV writes depend on the caller's non-default stream.
        # No host synchronization between the writes and snapshot submission.
        with torch.npu.stream(torch.npu.Stream()):
            for t in tensors:
                t.neg_()
            step([NS(req_id="save", num_computed_tokens=0)])
        saved = [-value for value in saved]
        worker._worker.flush()
        scheduler.request_finished(request, [])
        for local in (0, page):
            for t in tensors:
                t.fill_(-7)
            torch.npu.synchronize()
            request.request_id = f"load-{local}"
            hits = 512 - local
            self.assertEqual(
                scheduler.get_num_new_matched_tokens(request, local),
                (hits, asynchronous),
            )
            allocate(target, hits)
            step([])
            if asynchronous:
                deadline = time.monotonic() + 15
                while True:
                    _, ready = worker.get_finished(set())
                    if ready:
                        self.assertEqual(ready, {request.request_id})
                        break
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.001)
            scheduler.request_finished(request, [])
            for t, reference in zip(tensors, saved):
                expected = torch.full(t.shape, -7, dtype=t.dtype)
                expected[target[local // page :]] = reference[local // page :]
                self.assertTrue(
                    torch.equal(t.cpu().view(torch.uint8), expected.view(torch.uint8))
                )

    def test_invalid_layout(self):
        from cascadekv.connector import CascadeKVConnector

        c = object.__new__(CascadeKVConnector)
        c._mla = False
        tensor = torch.empty(4, 128, 1, 64, dtype=torch.float16, device="npu")
        with self.assertRaisesRegex(ValueError, "uniform unquantized"):
            c.register_kv_caches({"layer": (tensor, tensor[:2])})
        with patch("torch_npu.get_npu_format", return_value=29):
            with self.assertRaisesRegex(ValueError, "NCHW or ND"):
                c.register_kv_caches({"layer": (tensor, tensor)})

    def test_gqa_async(self):
        self.round_trip(False, True, "full", 128)

    def test_mla_sync(self):
        self.round_trip(True, False, "full", 16)

    def test_gqa_serial(self):
        self.round_trip(False, False, "base", 16)


if __name__ == "__main__":
    unittest.main()
