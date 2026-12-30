# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.common.accelerator import _hip_model


class HipModelTest(unittest.TestCase):
    def test_torch_name_takes_precedence(self):
        cuda = Mock()
        cuda.get_device_name.return_value = " AMD Instinct MI250 "
        self.assertEqual(_hip_model(cuda, 0), "AMD Instinct MI250")
        cuda.get_device_properties.assert_not_called()

    def test_visible_device_pci_address(self):
        cuda = Mock()
        cuda.get_device_name.return_value = ""
        cuda.get_device_properties.return_value = SimpleNamespace(
            pci_domain_id=1, pci_bus_id=0x9A, pci_device_id=3
        )
        with patch.object(Path, "read_text", autospec=True, return_value="Instinct MI210\n") as read:
            self.assertEqual(_hip_model(cuda, 2), "Instinct MI210")
        cuda.get_device_properties.assert_called_once_with(2)
        read.assert_called_once_with(Path("/sys/bus/pci/devices/0001:9a:03.0/product_name"))

    def test_unknown_board(self):
        cuda = Mock()
        cuda.get_device_name.return_value = "Unknown"
        cuda.get_device_properties.return_value = SimpleNamespace(gcnArchName="gfx90a")
        self.assertEqual(_hip_model(cuda, 0), "unknown")
        cuda.get_device_properties.return_value = SimpleNamespace(
            pci_domain_id=0, pci_bus_id=1, pci_device_id=0
        )
        for value in (" ", "Unknown", PermissionError(), FileNotFoundError()):
            with self.subTest(value=value), patch.object(Path, "read_text", side_effect=[value]):
                self.assertEqual(_hip_model(cuda, 0), "unknown")
