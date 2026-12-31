"""Exercise vLLM's plugin loader and scheduler callbacks without a model."""

import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS

from cascadekv import _cascadekv as native
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole


class ConnectorTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        exe = os.getenv(
            "CKV_TEST_META",
            str(Path(__file__).resolve().parents[2] / "build" / "ckv-meta-test"),
        )
        io = root / "io.json"
        socket = root / "meta.sock"
        model = root / "config.json"
        model.write_text(json.dumps(dict(num_hidden_layers=16, num_attention_heads=8, head_dim=128)))
        io.write_text(
            json.dumps(
                dict(
                    allow_raw_nvme=True,
                    pool_name="test",
                    devices=["ffff:ff:1f.7"],
                    cores=[0, 1],
                    snapshot_core=2,
                    ranks=2,
                    capacity=2,
                    shm_id=1,
                    model_config=str(model),
                    offset_mib=1,
                    read_priority=True,
                )
            )
        )
        self.options = dict(
            io_config=str(io), metadata_socket=str(socket), cache_namespace="test"
        )
        seed = patch.dict(os.environ, PYTHONHASHSEED="0")
        seed.start()
        self.addCleanup(seed.stop)
        process = subprocess.Popen([exe, io, socket], stderr=subprocess.PIPE, text=True)

        def stop():
            process.terminate()
            _, log = process.communicate(timeout=5)
            self.assertEqual(process.returncode, 0, log)

        self.addCleanup(stop)
        for _ in range(200):
            if socket.is_socket():
                return
            if process.poll() is not None:
                break
            time.sleep(0.01)
        self.fail("test metadata service did not start")

    def connector(
        self, lookahead=False, mla=False, budget=2048, worker=False, **options
    ):
        transfer = KVTransferConfig(
            kv_connector="CascadeKVConnector",
            kv_connector_module_path="cascadekv.connector",
            kv_role="kv_both",
            kv_connector_extra_config={**self.options, **options},
        )
        cls = KVConnectorFactory.get_connector_class(transfer)
        config = NS(
            kv_transfer_config=transfer,
            parallel_config=NS(
                tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1
            ),
            scheduler_config=NS(
                async_scheduling=lookahead, max_num_batched_tokens=budget
            ),
            model_config=NS(
                use_mla=mla,
                model="test",
                revision=None,
                dtype="torch.bfloat16",
                enforce_eager=True,
            ),
            cache_config=NS(cache_dtype="auto", prefix_caching_hash_algo="sha256"),
        )
        cache = NS(
            kv_cache_groups=[
                NS(kv_cache_spec=NS(block_size=16), layer_names=["a", "b"])
            ]
        )
        role = KVConnectorRole.WORKER if worker else KVConnectorRole.SCHEDULER
        connector = cls(config, role, cache)
        self.addCleanup(connector.shutdown)
        return connector

    @unittest.skipUnless(native.BACKEND in ("cuda", "hip"), "GPU builds")
    def test_worker_checks_torch_backend(self):
        for backend, hip, cuda in (
            ("hip", "7.2", None),
            ("cuda", None, "13.0"),
            ("cpu", None, None),
        ):
            with self.subTest(backend=backend), patch(
                "torch.version", NS(hip=hip, cuda=cuda)
            ):
                if backend == native.BACKEND:
                    self.connector(worker=True)
                else:
                    with self.assertRaisesRegex(RuntimeError, "CascadeKV was built for"):
                        self.connector(worker=True)
                    self.connector(worker=False)

    def test_profile_and_connector_defaults(self):
        worker = self.connector(worker=True)
        self.assertEqual(worker._capacity, 2)
        self.assertTrue(worker._async)
        self.assertIsNone(worker._hashes)
        profile = Path(self.options["io_config"])
        cfg = json.loads(profile.read_text())
        cfg["staging_gib"] = 1
        other = profile.with_name("budget.json")
        other.write_text(json.dumps(cfg))
        self.connector(worker=True, io_config=str(other))

    def test_unknown_options(self):
        for key, value in (
            ("capacity", 2), ("capacity_gib", 1), ("staging_gib", 2),
            ("stage", "full"), ("async_restor", False), ("save_decod", True),
        ):
            for worker in (False, True):
                with self.subTest(key=key, worker=worker), self.assertRaisesRegex(
                    ValueError, f"Unknown .*{key}"
                ):
                    self.connector(worker=worker, **{key: value})

    def test_required_strings(self):
        for key in self.options:
            for value in (None, "  ", 1):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(
                    ValueError, key
                ):
                    self.connector(worker=True, **{key: value})

    def test_worker_binding(self):
        # Exercise the actual Python/C++ argument list. Zero blocks must fail
        # native geometry validation before device selection or any I/O.
        c = self.connector(worker=True)
        pool = NS(
            device=NS(type=native.DEVICE, index=0), dtype="torch.bfloat16",
            is_contiguous=lambda: True, data_ptr=lambda: 1,
        )
        with (
            patch("cascadekv.connector.get_tensor_model_parallel_rank", return_value=0),
            self.assertRaisesRegex(ValueError, "bad KV geometry"),
        ):
            c._register([pool], layers=1, blocks=0, page=16, width=128)

    def test_spdk_profiles(self):
        # Parsing the sample must never open a real device.
        examples = Path(__file__).resolve().parents[2] / "examples"
        from examples.prepare import prepare
        root = Path(self.options["io_config"]).parent
        model = dict(
            num_hidden_layers=48,
            num_attention_heads=40,
            num_key_value_heads=8,
            hidden_size=5120,
        )
        (root / "config.json").write_text(json.dumps(model))
        for tp in (1, 2):
            output = root / f"tp{tp}"
            prepare(examples / "qwen2.5-14b", tp, root, output)
            sample = output / "io.json"
            profile = json.loads(sample.read_text())
            self.assertFalse(profile["allow_raw_nvme"])
            self.assertEqual(profile["pool_name"], "qwen2.5-14b")
            self.assertNotIn("store_gib", profile)
            self.assertEqual(profile["capacity_gib"], 1024)
            self.assertNotIn("staging_gib", profile)
            profile.update(allow_raw_nvme=True, devices=["ffff:ff:1f.7"])
            sample.write_text(json.dumps(profile))
            self.assertEqual(native.profile_info(str(sample)), ("page", 21845))
            self.assertEqual(
                native.profile_geometry(str(sample)),
                (tp, (48 << 20) // tp, 21845, 21, tp),
            )

    def test_shutdown_after_flush_failure(self):
        connector = self.connector(worker=True)

        def fail():
            raise RuntimeError("flush failed")

        connector._worker = NS(flush=fail)
        with self.assertRaisesRegex(RuntimeError, "flush failed"):
            connector.shutdown()
        self.assertIsNone(connector._worker)
        self.assertIsNone(connector._index)

    def test_shared_requires_identity(self):
        with self.assertRaisesRegex(ValueError, "cache_namespace"):
            self.connector(cache_namespace="")
        with self.assertRaisesRegex(ValueError, "metadata_socket"):
            self.connector(metadata_socket="")
        with self.assertRaisesRegex(RuntimeError, "connect metadata"):
            self.connector(metadata_socket="/tmp/missing.sock")
        with patch.dict("os.environ", PYTHONHASHSEED="random"):
            with self.assertRaisesRegex(ValueError, "PYTHONHASHSEED"):
                self.connector(
                    metadata_socket="/tmp/missing.sock",
                    cache_namespace="a",
                    io_config="io.json",
                )

    def test_shared_mla_prefill_budget(self):
        options = dict(
            metadata_socket="/tmp/missing.sock",
            cache_namespace="a",
        )
        with (
            patch.dict("os.environ", PYTHONHASHSEED="0"),
            patch("cascadekv.connector.native.Index"),
        ):
            first = self.connector(mla=True, **options)._fingerprint
            self.assertEqual(first, self.connector(mla=True, **options)._fingerprint)
            self.assertNotEqual(
                first, self.connector(mla=True, budget=1024, **options)._fingerprint
            )
            self.assertEqual(
                self.connector(**options)._fingerprint,
                self.connector(budget=1024, **options)._fingerprint,
            )

    def test_restore_config(self):
        self.assertFalse(hasattr(native, "Stage"))
        for async_restore in (False, True):
            self.assertEqual(
                self.connector(async_restore=async_restore)._async, async_restore
            )
        with self.assertRaisesRegex(ValueError, "async_restore"):
            self.connector(async_restore="false")

    def test_async_restore_keeps_early_export(self):
        worker = self.connector(worker=True, async_restore=True)
        self.assertEqual(worker._layers, ("a", "b") if native.DEVICE == "cuda" else ())

    def test_async_scheduling_requires_long_lived_pins(self):
        with self.assertRaisesRegex(ValueError, "no-async-scheduling"):
            self.connector(lookahead=True, async_restore=False)
        self.assertTrue(self.connector(lookahead=True)._async)
        self.assertFalse(self.connector(async_restore=False)._async)

    def test_decode_boundary(self):
        with self.assertRaisesRegex(ValueError, "save_decode"):
            self.connector(save_decode=1)
        for enabled in (False, True):
            c = self.connector(save_decode=enabled)
            req = NS(
                request_id="decode",
                num_tokens=253,
                block_hashes=[bytes([i]) * 32 for i in range(15)],
            )
            c.get_num_new_matched_tokens(req, 0)
            c.update_state_after_alloc(
                req, NS(get_block_ids=lambda: [list(range(16))]), 0
            )
            cached = NS(
                req_ids=["decode"],
                num_computed_tokens=[254],
                new_block_ids=[None],
                resumed_req_ids=set(),
            )
            step = NS(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=cached,
                num_scheduled_tokens={"decode": 1},
            )
            self.assertFalse(c.build_connector_meta(step).writes)
            cached.num_computed_tokens = [255]
            req.block_hashes.append(b"K" * 32)
            self.assertEqual(bool(c.build_connector_meta(step).writes), enabled)
            self.assertFalse(c.build_connector_meta(step).writes)
            c.request_finished(req, [])
            self.assertFalse(c._hashes)

    def test_scheduler(self):
        connector = self.connector()
        self.assertTrue(connector._async)
        req = NS(
            request_id="test",
            num_tokens=300,
            block_hashes=[bytes([x]) * 32 for x in range(18)],
        )
        self.assertEqual(connector.get_num_new_matched_tokens(req, 0), (0, False))
        connector.update_state_after_alloc(
            req, NS(get_block_ids=lambda: (list(range(8)),)), 0
        )
        step = NS(
            scheduled_new_reqs=[NS(req_id="test", num_computed_tokens=0)],
            scheduled_cached_reqs=NS(req_ids=[]),
            num_scheduled_tokens={"test": 128},
        )
        self.assertFalse(connector.build_connector_meta(step).writes)
        step.scheduled_new_reqs = []
        step.scheduled_cached_reqs = NS(
            req_ids=["test"],
            num_computed_tokens=[128],
            new_block_ids=[(list(range(8, 19)),)],
            resumed_req_ids=set(),
        )
        step.num_scheduled_tokens = {"test": 172}
        plan = connector.build_connector_meta(step)
        self.assertFalse(plan.reads)
        self.assertTrue(plan.writes)
        self.assertEqual(connector.request_finished(req, []), (False, None))


class WriteScheduleTest(unittest.TestCase):
    @unittest.skipUnless(native.BACKEND == "cuda", "CUDA stream ordering")
    def test_device_fence_precedes_restore(self):
        from unittest.mock import MagicMock, call

        from cascadekv.connector import CascadeKVConnector

        c = object.__new__(CascadeKVConnector)
        timeline = MagicMock()
        c._worker = timeline.worker
        c._cache_device = 2
        c._export = None
        plan = NS(reads=b"read", writes=b"", groups=[])
        c._get_connector_metadata = lambda: plan
        with patch(
            "torch.cuda.current_stream", return_value=NS(cuda_stream=42)
        ) as current:
            c._needs_device_fence = False
            c.start_load_kv(None)
            current.assert_not_called()
            c._needs_device_fence = True
            c.start_load_kv(None)
            plan.groups = [("request", 1)]
            c.start_load_kv(None)
            self.assertEqual(current.call_args_list, [call(2), call(2)])
        self.assertEqual(
            timeline.mock_calls,
            [
                call.worker.restore(b"read", None),
                call.worker.restore(b"read", 42),
                call.worker.submit(b"read", plan.groups, 42),
            ],
        )

    @unittest.skipUnless(native.DEVICE == "cuda", "CUDA early export")
    def test_complete_and_incomplete_callbacks(self):
        from unittest.mock import MagicMock, patch

        from cascadekv.connector import CascadeKVConnector

        c = object.__new__(CascadeKVConnector)
        c._layers = ("a", "b")
        c._worker = MagicMock()
        c._get_connector_metadata = lambda: NS(writes=b"x", reads=b"", groups=[])
        with patch("torch.cuda.current_stream") as current:
            current.return_value.cuda_stream = 8
            c._export = MagicMock(cuda_stream=13)
            c.start_load_kv(None)
            c.save_kv_layer("b", None, None)
            c._worker.save.assert_not_called()
            c.save_kv_layer("a", None, None)
            c._worker.save.assert_called_once_with(b"x", 13)
            c.save_kv_layer("a", None, None)
            c.wait_for_save()
            c._worker.save.assert_called_once_with(b"x", 13)
            current.return_value.wait_stream.assert_called_once_with(c._export)
            c._worker.reset_mock()
            c.start_load_kv(None)
            c.save_kv_layer("b", None, None)
            c.wait_for_save()
            c._worker.save.assert_called_once_with(b"x", 8)


if __name__ == "__main__":
    unittest.main()
