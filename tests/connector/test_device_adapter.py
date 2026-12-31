# SPDX-License-Identifier: Apache-2.0
"""Check the installed connector without allocating device memory or loading a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from cascadekv import _cascadekv as native
from cascadekv import connector
from cascadekv.connector import DeviceAdapter


class DeviceAdapterTest(unittest.TestCase):
    def test_compiled_backend(self):
        expected = {"cuda": "cuda", "hip": "cuda", "corex": "cuda", "ascend": "npu"}
        self.assertEqual(native.DEVICE, expected[native.BACKEND])
        self.assertEqual(DeviceAdapter.__module__, f"cascadekv.{native.BACKEND}")

    def test_worker_layout(self):
        state = SimpleNamespace(
            _page=16, _path="engine", _profile="profile", _ranks=2, _capacity=8,
            _async=True, _socket="socket", _fingerprint="test", _mla=False,
            early_export=False,
        )
        pool = Mock(device=SimpleNamespace(type=native.DEVICE, index=0), dtype=torch.bfloat16)
        pool.is_contiguous.return_value = True
        pool.data_ptr.return_value = 1024
        register = connector.CascadeKVConnector._register
        with patch.object(native, "Worker") as worker, patch.object(
            connector, "get_tensor_model_parallel_rank", return_value=0
        ):
            register(state, [pool], 1, 3, 16, 64)
            self.assertEqual(worker.call_args.args[-1], native.DeviceLayout.PACKED)
            register(state, [pool, pool], 1, 3, 16, 64,
                     layout=native.DeviceLayout.SEPARATE_KV)
            self.assertEqual(worker.call_args.args[-1], native.DeviceLayout.SEPARATE_KV)

    @unittest.skipUnless(native.DEVICE == "cuda", "page-major CUDA and HIP pools")
    def test_export_layers(self):
        adapter = DeviceAdapter()
        for worker, eager in ((True, True), (True, False), (False, True)):
            adapter._init_export(worker, SimpleNamespace(enforce_eager=eager), ["a", "b"])
            self.assertEqual(adapter._layers, ("a", "b") if worker and eager else ())

    @unittest.skipUnless(native.BACKEND == "corex", "COREX worker")
    def test_corex_worker_backend(self):
        with patch.object(torch.cuda, "is_available", return_value=False) as available, patch.object(
            torch.cuda, "get_device_name"
        ) as name:
            with self.assertRaisesRegex(RuntimeError, "Iluvatar"):
                connector._check_worker_backend()
            name.assert_not_called()
            available.return_value = True
            name.return_value = "NVIDIA A100"
            with self.assertRaisesRegex(RuntimeError, "Iluvatar"):
                connector._check_worker_backend()
            name.return_value = "Iluvatar BI-V150"
            connector._check_worker_backend()

    @unittest.skipUnless(native.BACKEND == "corex", "COREX per-layer KV")
    def test_corex_planes(self):
        adapter = DeviceAdapter()
        adapter._mla, adapter._page, adapter._ranks = False, 16, 2
        adapter._register = Mock()
        tensors = {k: torch.empty(2, 3, 4, 16, 8, dtype=torch.bfloat16) for k in "ab"}
        adapter.register_kv_caches((tensors, {}))
        args, kwargs = adapter._register.call_args
        self.assertEqual(args[1:], (2, 3, 16, 64))
        self.assertEqual(kwargs, {"heads": 4, "layout": native.DeviceLayout.SEPARATE_KV})
        self.assertEqual(
            [plane.data_ptr() for plane in args[0]],
            [t[i].data_ptr() for t in tensors.values() for i in (0, 1)],
        )
        self.assertFalse(adapter.prefer_cross_layer_blocks)
        before = adapter.layout_tag
        adapter._ranks = 1
        self.assertNotEqual(adapter.layout_tag, before)
        with self.assertRaises(ValueError):
            adapter.register_kv_caches((tensors, {"a": 1}))
        with self.assertRaises(ValueError):
            adapter.register_kv_caches({"a": tensors["a"].transpose(2, 3)})
        with self.assertRaises(ValueError):
            adapter.register_kv_caches({"a": tensors["a"][..., ::2]})
        adapter._register.assert_called_once()

    @unittest.skipUnless(native.BACKEND == "corex", "COREX MLA")
    def test_corex_mla_uses_default_layout(self):
        adapter = DeviceAdapter()
        adapter._mla = True
        adapter._register = Mock()
        tensor = torch.empty(3, 16, 576, dtype=torch.bfloat16)
        adapter.register_kv_caches(({"layer": tensor}, {}))
        adapter._register.assert_called_once_with([tensor], 1, 3, 16, 1152)

    @unittest.skipUnless(native.BACKEND in ("cuda", "hip"), "cross-layer pools")
    def test_page_major_layout(self):
        pool = torch.empty((3, 2, 2, 16, 4, 8), dtype=torch.bfloat16)
        adapter = DeviceAdapter()
        adapter._register = Mock()
        backend = SimpleNamespace(get_kv_cache_stride_order=Mock())
        for order, accepted in (
            ((2, 0, 1, 3, 4, 5), True),
            ((1, 0, 2, 3, 4, 5), native.BACKEND == "hip"),
            ((0, 1, 2, 3, 4, 5), False),
        ):
            with self.subTest(order=order):
                adapter._register.reset_mock()
                backend.get_kv_cache_stride_order.return_value = order
                if accepted:
                    adapter.register_cross_layers_kv_cache(pool, backend)
                    adapter._register.assert_called_once_with(
                        [pool], 2, 3, 16, 64, heads=4
                    )
                else:
                    with self.assertRaises(ValueError):
                        adapter.register_cross_layers_kv_cache(pool, backend)
                    adapter._register.assert_not_called()


if __name__ == "__main__":
    unittest.main()
