# SPDX-License-Identifier: Apache-2.0
"""Exercise Long Doc QA success markers without a GPU or delegated cgroup."""

import fcntl
import os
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
    def run_case(self, status, *, early=False, client_status=0, fail_at=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "config.json").touch()
        self.out = root / "results" / "model-ck"
        group = root / "memory"
        group.mkdir()
        previous = 123456
        limits = iter([str(previous), "987654"])
        restored = False

        def restore(value):
            nonlocal restored
            self.assertEqual(value, previous)
            self.assertFalse((self.out / "result.json").exists())
            self.assertFalse(self.out.with_suffix(".rc").exists())
            if fail_at == "restore":
                raise RuntimeError("restore failed")
            restored = True

        def validate(paths, *, require_status):
            self.assertTrue(restored)
            self.assertEqual(launch["accelerator"], "cuda")
            self.assertEqual(launch["gpu_model"], "test GPU")
            self.assertEqual(paths, [self.out])
            self.assertFalse(require_status)
            self.assertFalse(self.out.with_suffix(".rc").exists())
            # A second open must be able to acquire the group lock now.
            fd = os.open(group, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            if fail_at == "validate":
                raise RuntimeError("validate failed")
            return {"ok": True}

        args = SimpleNamespace(
            model="model", model_dir=root, output=self.out.parent, ssd_dir=root,
            ckv_prefix=root, devices=[], pool_dir=None, backend="io_uring",
            phase="full", capacity_plan={"free_gib": 550}, gpu=0, rocm=False, client_python="python",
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
            patch.object(service, "metadata_ready", return_value=True),
            patch.object(runner, "plan", return_value=launch),
            patch.object(runner, "measure", return_value=0),
            patch.object(runner, "prepare_pool"),
            patch.object(runner, "cg", lambda key: "" if key == "cgroup.procs" else next(limits)),
            patch.object(runner, "setlimit", restore),
            patch.object(runner, "report", validate),
            patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(free=1 << 42)),
            patch.object(runner, "check_devices", return_value=["test GPU"]),
            patch.object(runner.sp, "Popen", side_effect=client),
        ):
            runner.run_case(args, "ck", self.out, group)

    def test_custom_pool_disk_space_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").touch()
            args = SimpleNamespace(
                model_dir=root, output=root / "output", pool_dir=root / "pool",
                ssd_dir=root, ckv_prefix=root, backend="io_uring", phase="fill",
                profile={"capacity": 2096}, capacity_plan={"free_gib": 107},
            )
            with (
                patch.object(runner, "plan", return_value={"files": {}}),
                patch.object(runner.shutil, "disk_usage",
                             return_value=SimpleNamespace(free=(107 << 30) - 1)),
                patch.object(runner, "measure") as measure,
                self.assertRaisesRegex(RuntimeError, "need 107 GiB"),
            ):
                runner.run(args, "ck", args.output / "qwen-ck")
            measure.assert_not_called()
            self.assertFalse(args.pool_dir.exists())
            self.assertFalse(args.output.exists())

    def test_clean_metadata_exit(self):
        self.run_case(0)
        self.assertTrue((self.out / "result.json").is_file())
        self.assertEqual(self.out.with_suffix(".rc").read_text(), "0")

    def test_failed_finalization_never_publishes_success(self):
        for step in ("restore", "validate"):
            with self.subTest(step=step):
                with self.assertRaisesRegex(RuntimeError, f"{step} failed"):
                    self.run_case(0, fail_at=step)
                self.assertFalse((self.out / "result.json").exists())
                self.assertFalse(self.out.with_suffix(".rc").exists())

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
