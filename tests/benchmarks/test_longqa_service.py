# SPDX-License-Identifier: Apache-2.0
"""Exercise Long Doc QA success markers without a GPU or delegated cgroup."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.long_doc_qa import runner, service


def child(status):
    proc = Mock(returncode=None)
    proc.poll.side_effect = lambda: proc.returncode
    proc.terminate.side_effect = lambda: setattr(proc, "returncode", status)
    return proc


class ServiceExit(unittest.TestCase):
    def run_case(self, status, *, early=False, client_status=0):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "config.json").touch()
        self.out = root / "results" / "model-ck"
        args = SimpleNamespace(
            model="model", model_dir=root, output=self.out.parent, ssd_dir=root,
            ckv_prefix=root, devices=[], pool_dir=None, backend="io_uring",
            phase="full", profile=None, gpu=0, client_python="python",
        )
        meta, engine = child(status), child(-15)
        launch = dict(meta=["meta"], cmd=["engine"], url="fake", files={}, env={})

        def client(*args, **kwargs):
            if early:
                meta.returncode = status
            return Mock(returncode=client_status, poll=lambda: client_status)

        with (
            patch.multiple(service, plan=lambda *_: launch, start=Mock(side_effect=[meta, engine]),
                           setlimit=lambda _: None, mem=dict, cg=lambda _: "",
                           urlget=lambda _: b'{"data":[1]}'),
            patch.object(Path, "is_socket", return_value=True),
            patch.object(runner, "plan", return_value=launch),
            patch.object(runner, "measure", return_value=0),
            patch.object(runner, "prepare_pool"),
            patch.object(runner, "report", return_value={"ok": True}),
            patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(free=1 << 42)),
            patch.object(runner.sp, "check_output", return_value=""),
            patch.object(runner.sp, "Popen", side_effect=client),
        ):
            runner.run(args, "ck", self.out)

    def test_clean_metadata_exit(self):
        self.run_case(0)
        self.assertTrue((self.out / "result.json").is_file())
        self.assertEqual(self.out.with_suffix(".rc").read_text(), "0")

    def test_failed_shutdown_never_publishes_success(self):
        for status, early in [(1, False), (-9, False), (0, True)]:
            with self.subTest(status=status, early=early):
                with self.assertRaisesRegex(RuntimeError, f"metadata .*{status}.*meta.log"):
                    self.run_case(status, early=early)
                self.assertFalse((self.out / "result.json").exists())
                self.assertFalse(self.out.with_suffix(".rc").exists())

    def test_client_error_is_preserved(self):
        with self.assertRaisesRegex(RuntimeError, "client failed 2"):
            self.run_case(1, client_status=2)
