# SPDX-License-Identifier: Apache-2.0
"""Check the installed connector without allocating device memory or loading a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from cascadekv import _cascadekv as native
from cascadekv.connector import DeviceAdapter


class DeviceAdapterTest(unittest.TestCase):
    def test_compiled_backend(self):
        expected = {"cuda": "cuda", "hip": "cuda", "ascend": "npu"}
        self.assertEqual(native.DEVICE, expected[native.BACKEND])
        self.assertEqual(DeviceAdapter.__module__, f"cascadekv.{native.BACKEND}")

    @unittest.skipUnless(native.DEVICE == "cuda", "page-major CUDA and HIP pools")
    def test_export_layers(self):
        adapter = DeviceAdapter()
        for worker, eager in ((True, True), (True, False), (False, True)):
            adapter._init_export(worker, SimpleNamespace(enforce_eager=eager), ["a", "b"])
            self.assertEqual(adapter._layers, ("a", "b") if worker and eager else ())

    @unittest.skipUnless(native.DEVICE == "cuda", "page-major CUDA and HIP pools")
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
