# SPDX-License-Identifier: Apache-2.0
"""Exercise the real LongQA generator, phase boundaries and reports without a GPU."""

import asyncio
import contextlib
import importlib.util
import json
import os
import runpy
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.common import GIB, ROOT, write
from benchmarks.long_doc_qa import monitor, phases
from benchmarks.long_doc_qa.results import report
from benchmarks.long_doc_qa.runner import staging_budget

QA = ROOT / "benchmarks/long_doc_qa"


class PoolSelection(unittest.TestCase):
    def preview(self, *args, success=True):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                QA / "run.py",
                "--model",
                "qwen",
                "--system",
                "cascadekv",
                "--dry-run",
                *args,
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        if not success:
            self.assertEqual(proc.returncode, 2, proc.stderr)
            return None
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_capacity_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "io.json"
            options = ["--io-config", config, "--model-dir", root]
            profile = dict(backend="io_uring", ranks=1, capacity_gib=48)
            write(config, profile)
            self.preview(*options, success=False)
            self.preview(*options, "--phase", "fill", "--devices", "sda", success=False)
            for flags in (["--phase", "query"], ["--devices", "sda"]):
                plan = self.preview(*options, *flags)["capacity_plan"]
                self.assertTrue(plan["estimated"])
                self.assertEqual(plan["capacity_blocks"], 1024)
                self.assertEqual(plan["checkpoint_blocks"], 0)
            self.assertEqual(self.preview()["capacity_plan"]["free_gib"], 550)
            del profile["capacity_gib"]
            write(root / "config.json", dict(text_config=dict(
                num_hidden_layers=48, num_attention_heads=40, hidden_size=5120,
                num_key_value_heads=8, head_dim=None,
            )))
            for invalid in (True, 0, 2032, 2095):
                write(config, dict(profile, capacity=invalid))
                self.preview(*options, success=False)
            write(config, dict(profile, capacity=2096))
            plan = self.preview(*options)["capacity_plan"]
            self.assertFalse(plan["estimated"])
            self.assertEqual(plan["block_bytes"], 48 << 20)
            self.assertEqual(plan["free_gib"], 107)
            self.assertEqual(plan["recycling_target"], 2032)
            self.assertEqual(plan["checkpoint_blocks"], 2032)
            write(root / "config.json", dict(
                num_hidden_layers=27, kv_lora_rank=512, qk_rope_head_dim=64,
            ))
            options += ["--model", "deepseek"]
            profile.update(backend="spdk", allow_raw_nvme=True, pool_name="qa",
                           devices=["0000:00:00.0"])
            write(config, dict(profile, capacity_gib=96))
            self.preview(*options, success=False)
            write(config, dict(profile, capacity_gib=97))
            plan = self.preview(*options)["capacity_plan"]
            self.assertEqual(plan["block_bytes"], 7776 << 10)
            self.assertEqual(plan["checkpoint_blocks"], 12700)
            self.assertEqual(plan["free_gib"], 0)
            self.assertFalse((root / "pool").exists())

    def test_backends(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "service.json"
            profile = {
                "backend": "spdk",
                "devices": ["0000:00:00.0"],
                "pool_name": "qwen-longqa",
                "ranks": 1,
                "store_gib": 256,
                "capacity": 2282,
                "offset_mib": 1024,
                "staging_gib": 2,
                "allow_raw_nvme": True,
                "cores": [6],
                "snapshot_core": 7,
            }
            for key in ("chunk_sizing", "auto_calibrate"):
                config.write_text(json.dumps({**profile, key: True}))
                self.preview("--io-config", config, success=False)
            config.write_text(json.dumps(profile))
            for phase in ("full", "fill", "query"):
                raw = self.preview("--phase", phase, "--io-config", config)
                self.assertEqual(raw["phase"], phase)
                self.assertEqual(raw["devices"], [])
                io = raw["service"]["files"]["io.json"]
                self.assertEqual({k: io[k] for k in profile}, profile)
                self.assertEqual(io["read_qd"], 4)
                self.assertNotIn("storage_path", io)
                self.assertNotIn("capacity_gib", io)
                self.assertNotIn("--create-blobstore", raw["service"]["meta"])
                files = self.preview("--phase", phase, "--pool-dir", root / "pool")
                for options, expected in (
                    (("--io-config", config), raw),
                    (("--pool-dir", root / "pool"), files),
                ):
                    with self.subTest(phase=phase, backend=expected["backend"]):
                        hip = self.preview("--rocm", "--phase", phase, *options)
                        self.assertEqual(hip["accelerator"], "hip")
                        self.assertEqual(hip["phase"], phase)
                        self.assertEqual(hip["devices"], expected["devices"])
                        self.assertEqual(hip["service"]["files"], expected["service"]["files"])
                        for key in ("baseline", "service"):
                            self.assertIn("TRITON_ATTN", hip[key]["cmd"])
                self.assertEqual(
                    files["service"]["files"]["io.json"]["storage_path"],
                    str(root / "pool"),
                )
                self.assertEqual(raw["client"], files["client"])
                self.assertFalse((root / "pool").exists())
            self.assertNotIn("calibration.json", raw["service"]["files"])
            data = dict(ssd_gib_s=8, h2d_gib_s=16, control_us=1, dseq_kib=128)
            write(root / "calibration.json", data)
            calibrated = self.preview("--io-config", config)
            self.assertEqual(calibrated["service"]["files"]["calibration.json"], data)
            self.assertNotIn("calibration.json", calibrated["baseline"]["files"])
            del profile["store_gib"]
            profile["read_qd"] = 32
            config.write_text(json.dumps(profile))
            preview = self.preview("--phase", "query", "--io-config", config)
            self.assertNotIn("store_gib", preview["service"]["files"]["io.json"])
            self.assertEqual(preview["service"]["files"]["io.json"]["read_qd"], 4)
            self.assertEqual(json.loads(config.read_text())["read_qd"], 32)
            self.preview(
                "--phase",
                "query",
                "--io-config",
                config,
                "--devices",
                "nvme0n1",
                success=False,
            )
            self.preview("--backend", "io_uring", "--io-config", config, success=False)
            self.preview("--backend", "spdk", "--pool-name", "qwen", success=False)

    def test_report_uses_resolved_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "meta.log"
            log.write_text(
                "CascadeKV staging_budget_bytes=21474836480 source=default\n"
            )
            self.assertEqual(staging_budget(log.parent), 20 << 30)
            log.write_text("")
            with self.assertRaisesRegex(ValueError, "staging_budget_bytes"):
                staging_budget(log.parent)

    def test_query_never_creates(self):
        for backend in ("io_uring", "spdk"):
            profile = {"backend": backend}
            with patch.object(
                phases, "pool_command", return_value="committed=0"
            ) as tool:
                with self.assertRaisesRegex(ValueError, "no committed"):
                    phases.prepare_pool("ckv-pool", profile, "query")
                tool.assert_called_once_with("ckv-pool", "info", profile)
            with patch.object(
                phases, "pool_command", return_value="committed=2063"
            ) as tool:
                self.assertEqual(
                    phases.prepare_pool("ckv-pool", profile, "query"), 2063
                )
                tool.assert_called_once_with("ckv-pool", "info", profile)
        with tempfile.TemporaryDirectory() as tmp:
            for phase in ("fill", "full"):
                with self.assertRaises(FileExistsError):
                    phases.prepare_pool(
                        "ckv-pool",
                        {"backend": "io_uring", "storage_path": tmp},
                        phase,
                    )
                raw = {"backend": "spdk", "store_gib": 256, "pool_name": "existing"}
                with patch.object(
                    phases, "pool_command", side_effect=RuntimeError("exists")
                ) as tool:
                    with self.assertRaisesRegex(RuntimeError, "exists"):
                        phases.prepare_pool("ckv-pool", raw, phase)
                    tool.assert_called_once_with("ckv-pool", "create", raw)
@unittest.skipUnless(
    importlib.util.find_spec("openai") and importlib.util.find_spec("pandas"),
    "run with the LongQA client environment",
)
class PhaseReplay(unittest.TestCase):
    def test_phases(self):
        from openai.resources.completions import AsyncCompletions

        async def fake_completion(_client, **kw):
            self.assertTrue(kw["stream"])
            async def chunks():
                await asyncio.sleep(0.001)
                usage = SimpleNamespace(
                    model_dump=lambda: {
                        "prompt_tokens": 32769,
                        "completion_tokens": 16,
                        "prompt_tokens_details": {"cached_tokens": 32768},
                    }
                )
                yield SimpleNamespace(
                    id="mock", choices=[SimpleNamespace(text="ok")], usage=usage
                )
            return chunks()
        limit = 51 * GIB
        mem = {
            "usage": 1,
            "rss": 1,
            "shmem": 0,
            "file": 0,
            "fail": 0,
            "limit": limit,
        }
        env = {"LONGQA_DEVICES": "", "OPENAI_API_KEY": "test"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, env),
            patch.object(AsyncCompletions, "create", fake_completion),
            patch.object(monitor, "mem", return_value=mem),
            patch.object(monitor, "cg", return_value=""),
            patch.object(monitor, "urlget", return_value=b""),
            patch.object(time, "sleep"),
        ):
            for model, n in [("qwen", 16), ("deepseek", 100)]:
                paths = []
                for phase in ("full", "fill", "query"):
                    case = Path(tmp) / phase / (model + "-ck")
                    case.mkdir(parents=True)
                    paths.append(case)
                    io = {"backend": "io_uring" if phase == "full" else "spdk",
                          "read_qd": 32 if phase == "full" else 4}
                    write(case / "launch.json", {"accelerator": "cuda", "gpu_model": "A100"})
                    write(case / "io.json", io)
                    write(case / "pool.json", {"committed_after": n * 128})
                    write(
                        case / "budget.json",
                        {
                            "base": GIB,
                            "limit": limit,
                            "backend_pool": 48 * GIB,
                        },
                    )
                    (case / "meta.log").write_text(
                        f"CascadeKV snapshot blocks={n * 128} retired=0"
                    )
                    (case / "engine.log").write_text(
                        "MLA restore=scatter streams=2 depth=4"
                    )
                    argv = ["client.py", model, "ck", "http://127.0.0.1:1", phase]
                    old = os.getcwd()
                    try:
                        os.chdir(case)
                        with (
                            patch.object(sys, "argv", argv),
                            open("client.log", "w") as log,
                            contextlib.redirect_stdout(log),
                        ):
                            runpy.run_module("benchmarks.long_doc_qa.client", run_name="__main__")
                    finally:
                        os.chdir(old)
                    for name, present in (
                        ("init", phase == "full"),
                        ("warmup", phase != "query"),
                        ("query", phase != "fill"),
                    ):
                        self.assertEqual(
                            (case / f"{name}-usage.json").exists(), present
                        )
                    if phase != "fill":
                        start = json.loads(
                            (case / "query-before.json").read_text()
                        )["mono"]
                        t = int(start * 1e9) + 1
                        (case / "rank-0.bin").write_bytes(
                            struct.pack("<5q", 4096, t, t + 1, t + 2, t + 3)
                        )
                full, fill, query = report(paths, require_status=False)["results"]
                self.assertEqual([r["read_qd"] for r in (full, fill, query)], [32, 4, 4])
                write(paths[-1] / "io.json", {"backend": "spdk", "read_qd": 32})
                measured = report([paths[-1]], require_status=False)["results"][0]
                self.assertEqual(measured["read_qd"], 32)
                self.assertEqual(fill["success"], n)
                self.assertEqual(query["success"], n * 2)
                self.assertEqual(full["input_hash"], query["input_hash"])
                self.assertEqual(query["native_read_bytes"], 4096)
                self.assertNotIn("query_s", fill)
                self.assertNotIn("warmup_s", query)
                case = paths[-1]
                for name, key in (("parameters", "devices"), ("parameters", "phase"),
                                  ("launch", "gpu_model"), ("io", "read_qd")):
                    path = case / f"{name}.json"
                    saved = json.loads(path.read_text())
                    write(path, {k: v for k, v in saved.items() if k != key})
                    with self.assertRaisesRegex(ValueError, f"missing {key}"):
                        report([case], require_status=False)
                    write(path, saved)
if __name__ == "__main__":
    unittest.main()
