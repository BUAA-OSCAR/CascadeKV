# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the AE prefill drivers. No model or CUDA dependency."""

import contextlib
import csv
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "AE"))
import devices
import prefill
import prefill_workloads as workloads
from prefill_backends import MODELS, STAGES, lmcache, native


class PrefillTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_placeholder_devices(self):
        with patch.object(devices, "AE", self.root):
            devices_json = prefill.read(prefill.AE / "bdev.json")
            devices_json["subsystems"][0]["config"][0]["params"]["traddr"] = (
                "YOUR_NVME_BDF_0"
            )
            (self.root / "bdev.json").write_text(json.dumps(devices_json))
            with self.assertRaisesRegex(ValueError, "dedicated NVMe"):
                devices.spdk_profile()

    def test_file_benchmark_prompts(self):
        prompts, order = workloads.offline_inputs(32)
        self.assertEqual(len(prompts), 30)
        self.assertEqual({len(row) for row in prompts}, {32})
        self.assertEqual(sorted(order), sorted(list(range(30)) * 3))
        self.assertEqual(workloads.VLLM_PROMPT_TOKENS, 100_000)

    def test_profiles(self):
        for model, capacity in zip(MODELS, [21845, 69042, 43690], strict=True):
            for stage in (*STAGES, "cascadekv"):
                config = native(
                    self.root,
                    model,
                    stage,
                    3,
                    prefill.read(prefill.AE / "bdev.json"),
                    2,
                )
                args = config["kv_connector_extra_config"]
                self.assertEqual(
                    args["stage"], "full" if stage == "cascadekv" else stage
                )
                self.assertEqual(args["staging_gib"], 25)
                self.assertIs(args["async_restore"], False)
                options = prefill.options(model, stage, config, {"MODEL_ROOT": "."})
                self.assertIs(options["async_scheduling"], False)
                self.assertIs(options["enable_prefix_caching"], stage == "cascadekv")
                flag = (
                    "--enable-prefix-caching"
                    if stage == "cascadekv"
                    else "--no-enable-prefix-caching"
                )
                self.assertIn(flag, prefill.server(options, 1234))
                cfg = prefill.read(Path(args["io_config"]))
                self.assertEqual(cfg["read_priority"], stage not in ("base", "cc"))
                self.assertEqual(cfg["auto_calibrate"], args["stage"] == "full")
                self.assertEqual(cfg["cores"], [0, 1])
                self.assertEqual(cfg["snapshot_core"], 2)
                self.assertNotIn("recreate_blobstore", cfg)
                self.assertNotIn("snapshot_interval_ms", cfg)
                self.assertTrue(Path(args["metadata_socket"]).is_absolute())
                self.assertTrue(args["cache_namespace"])
                self.assertEqual(cfg["capacity"], capacity)
                self.assertEqual(cfg["block_bytes"], MODELS[model][1] * 1024)
                self.assertFalse(cfg["replicated_mla"])
        for case in prefill.BASELINES[:-1]:
            env = {"LMCACHE_TRACK_USAGE": "true"}
            connector = lmcache(self.root, "qwen3", case, env, self.root)
            self.assertEqual(connector["kv_connector"], "LMCacheConnectorV1")
            self.assertEqual(env["LMCACHE_TRACK_USAGE"], "false")
            config = prefill.read(Path(env["LMCACHE_CONFIG_FILE"]))
            self.assertIs(config["enable_async_loading"], False)
            self.assertEqual(config["chunk_size"], 256)
            if case in ("disk", "mooncake"):
                extra = config["extra_config"]
                self.assertFalse(extra["save_only_first_rank"])
                self.assertEqual(config["lookup_server_worker_ids"], [0, 1])
                budget = config["max_local_cpu_size"] << 30
                if case == "mooncake":
                    self.assertEqual(config["max_local_cpu_size"], 10)
                    self.assertEqual(extra["global_segment_size"], 38 << 30)
                    self.assertEqual(env["MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT"], "1")
                    budget += extra["global_segment_size"] + extra["local_buffer_size"]
                    budget += int(env["MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES"])
                self.assertEqual(budget, 50 << 30)
            if case == "gds":
                self.assertEqual(config["cufile_buffer_size"], 12288)
                self.assertFalse(config["local_cpu"])
                self.assertTrue(config["extra_config"]["use_direct_io"])
                cufile = prefill.read(Path(env["CUFILE_ENV_PATH_JSON"]))
                self.assertFalse(cufile["properties"]["allow_compat_mode"])
            cmd = prefill.server(
                prefill.options("qwen3", case, connector, {"MODEL_ROOT": "."}), 1234
            )
            self.assertIn("--no-async-scheduling", cmd)
            self.assertIn("--enable-prefix-caching", cmd)

    def test_cpu_pool_budget(self):
        for model in MODELS:
            with self.subTest(model=model):
                env = {}
                with prefill.storage(self.root, model, "cpu", env, True):
                    config = prefill.read(Path(env["LMCACHE_CONFIG_FILE"]))
                self.assertTrue(config["local_cpu"])
                single = config.get("extra_config", {}).get(
                    "save_only_first_rank", False
                )
                self.assertEqual(single, model == "deepseek")
                self.assertEqual(
                    config["max_local_cpu_size"] * (1 if single else 2), 200
                )

    def test_service(self):
        env = {"AE_IO_MASK": "0x30", "AE_SNAPSHOT_CORE": "9"}
        bdev = prefill.read(prefill.AE / "bdev.json")
        with (
            patch("prefill_backends.spdk_profile", return_value=(None, bdev)),
            patch("prefill_backends.scratch_pool") as service,
        ):
            with prefill.storage(self.root, "deepseek", "cascadekv", env, True) as cfg:
                self.assertFalse(cfg["kv_connector_extra_config"]["async_restore"])
                self.assertFalse(
                    prefill.options("deepseek", "cascadekv", cfg, {"MODEL_ROOT": "."})[
                        "async_scheduling"
                    ]
                )
            service.assert_not_called()
            service.return_value.__enter__.return_value = "/tmp/test.sock"
            with prefill.storage(
                self.root, "deepseek", "full", env, False
            ) as connector:
                args = connector["kv_connector_extra_config"]
                self.assertEqual(args["metadata_socket"], "/tmp/test.sock")
                self.assertEqual(
                    prefill.read(Path(args["io_config"]))["snapshot_core"], 9
                )
            service.return_value.__exit__.assert_called_once()
        with self.assertRaises(ValueError):
            prefill.snapshot_core({"AE_SNAPSHOT_CORE": "4"}, 0x30)

    def test_offline_timing(self):
        prompts = [[4], [7]]
        order = [1, 0, 0]

        class Engine:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def generate(self, batch, params):
                self.assertions = (batch, params)
                return [
                    SimpleNamespace(
                        finished=True,
                        prompt_token_ids=item["prompt_token_ids"],
                        metrics=SimpleNamespace(
                            queued_ts=1,
                            scheduled_ts=3,
                            first_token_ts=3.25,
                            last_token_ts=7,
                        ),
                        outputs=[SimpleNamespace(token_ids=[1] * 16)],
                    )
                    for item in batch
                ]

        with (
            patch.dict(
                sys.modules, {"vllm": SimpleNamespace(LLM=Engine, SamplingParams=dict)}
            ),
            patch.object(workloads, "offline_inputs", return_value=(prompts, order)),
        ):
            rows = workloads.offline({})
        self.assertEqual([row["prefill_ms"] for row in rows], [250] * 3)
        self.assertEqual([row["ttft_ms"] for row in rows], [2250] * 3)
        self.assertEqual([row["tpot_ms"] for row in rows], [250] * 3)
        self.assertEqual([row["request_id"] for row in rows], ["0-1", "1-0", "2-0"])

    def test_sharegpt_includes_both_passes(self):
        path = self.root / "server.log"
        prompts = {}
        entries = []
        for name, time in [("populate", 0.15), ("measure", 0.09)]:
            key = f"online-ae-{name}-s00000-t01"
            prompts[key] = (78, "hash")
            entries.append(
                "INFO "
                + workloads.MARKER
                + json.dumps(
                    dict(
                        request_id=f"chatcmpl-{key}-93",
                        prompt_tokens=78,
                        generation_tokens=16,
                        prefill_seconds=time,
                        decode_seconds=0.3 if name == "populate" else 0.45,
                        queue_seconds=3,
                    )
                )
                + "\n"
            )
        path.write_text("".join(entries))
        rows = workloads.online_rows(path, prompts)
        self.assertEqual(sorted(r["prefill_ms"] for r in rows), [90, 150])
        self.assertEqual(sorted(r["ttft_ms"] for r in rows), [3090, 3150])
        self.assertEqual([r["tpot_ms"] for r in rows], [30, 20])
        rows.append(dict(rows[-1], request_id="online-ae-populate-s00001-t01"))
        with patch.dict(prefill.COUNTS, sharegpt=3):
            mean = prefill.summarize(rows, "sharegpt")["tpot_ms"]
        self.assertEqual(
            prefill.phase_tpot(rows, "sharegpt", mean),
            {"all": 70 / 3, "fill": 20, "replay": 30},
        )
        for invalid in [entries[:1], entries + entries[:1]]:
            path.write_text("".join(invalid))
            with self.assertRaises(ValueError):
                workloads.online_rows(path, prompts)

    def make_case(self, parent, case, model, ms):
        root = parent / case
        root.mkdir(parents=True)
        rows = [
            dict(
                request_id=str(i),
                sha256=str(i),
                prefill_ms=ms,
                ttft_ms=ms + 25,
                tpot_ms=10 + i % 2,
            )
            for i in range(90)
        ]
        data = dict(weights="model", model=model, workload="vllm")
        prefill.write(root / "requests.json", dict(data, case=case, rows=rows))
        env = {"RAID_MOUNT": str(self.root), "MODEL_ROOT": "."}
        with prefill.storage(root, model, case, env, True) as cfg:
            engine = prefill.options(model, case, cfg, env)
            prefill.write(root / "engine.json", engine)
        return root, engine, data, rows

    def make_partial_cases(self):
        parent = self.root / "7-8" / "qwen2.5" / "vllm"
        self.make_case(parent, "cascadekv", "qwen2.5", 60)
        self.make_case(parent, "disk", "qwen2.5", 100)
        return parent

    def run_partial_report(self, *flags):
        command = [
            "run.py",
            "qwen2.5",
            "vllm",
            "report",
            "--backends",
            "cascadekv",
            "disk",
            *flags,
        ]
        output = io.StringIO()
        with (
            patch.dict(os.environ, OUT=str(self.root)),
            patch.object(sys, "argv", command),
            contextlib.redirect_stdout(output),
        ):
            prefill.main("7-8")
        return output.getvalue()

    def test_partial_report(self):
        parent = self.make_partial_cases()
        for case, rate in (("cascadekv", 20), ("disk", 10)):
            row = dict(
                case=case, phase="all", e2e_bytes=1 << 30, ssd_gib_s=25, e2e_gib_s=rate
            )
            prefill.write(parent / case / "bandwidth.json", [row])
        (parent / "cascadekv" / "engine.log").write_text(
            "".join(
                f"CascadeKV rank {rank} block=25165824 target=2097152 "
                "chunk=2097152 parts=12 read_qd=4\n"
                for rank in (0, 0, 1)
            )
        )
        output = self.run_partial_report()
        report = parent / "report-cascadekv-disk"
        with (report / "prefill.csv").open() as f:
            results = list(csv.DictReader(f))
        self.assertEqual([r["case"] for r in results], ["cascadekv", "disk"])
        self.assertEqual(float(results[1]["cascadekv_gain_pct"]), 40)
        with (report / "bandwidth.csv").open() as f:
            rates = list(csv.DictReader(f))
        self.assertEqual([float(r["e2e_gib_s"]) for r in rates], [20, 10])
        self.assertEqual(output.count("CascadeKV rank 0"), 1)
        self.assertEqual(output.count("CascadeKV rank 1"), 1)
        self.assertIn("chunk 2 MiB", output)
        self.assertIn("GiB/s", output)
        self.assertFalse((parent / "prefill.csv").exists())
        with self.assertRaises(FileNotFoundError):
            prefill.report(parent, "7-8", "qwen2.5", "vllm")
        path = parent / "disk" / "requests.json"
        data = prefill.read(path)
        data["rows"][0]["sha256"] = "changed"
        prefill.write(path, data)
        with self.assertRaisesRegex(ValueError, "different model or input tokens"):
            prefill.report(
                parent, "7-8", "qwen2.5", "vllm", backends=["disk", "cascadekv"]
            )

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "--recompute needs NumPy")
    def test_recompute_partial_report(self):
        parent = self.make_partial_cases()
        native = parent / "cascadekv"
        for rank in range(2):
            (native / f"rank-{rank}.bin").write_bytes(
                struct.pack("<5q", 100, 1, 11, 21, 31)
            )
        disk = parent / "disk"
        trace = struct.pack("<10q", 100, 1, 11, 0, 0, -100, 1, 31, 21, 31)
        (disk / "worker-1.bin").write_bytes(trace)
        second = disk / "worker-2.bin"
        with self.assertRaisesRegex(ValueError, "two nonempty Disk worker traces"):
            self.run_partial_report("--recompute")
        second.touch()
        with self.assertRaisesRegex(ValueError, "two nonempty Disk worker traces"):
            self.run_partial_report("--recompute")
        second.write_bytes(trace)
        saved = native / "bandwidth.json"
        saved.write_text("this file must not be used or replaced")
        self.run_partial_report("--recompute")
        with (parent / "report-cascadekv-disk" / "bandwidth.csv").open() as f:
            rates = list(csv.DictReader(f))
        self.assertEqual([int(r["read_bytes"]) for r in rates], [200, 200])
        self.assertEqual([float(r["either_active_s"]) for r in rates], [20e-9, 20e-9])
        self.assertEqual([float(r["tpot_ms"]) for r in rates], [10.5, 10.5])
        self.assertFalse((disk / "bandwidth.json").exists())
        self.assertEqual(saved.read_text(), "this file must not be used or replaced")

    def test_report_and_rejections(self):
        for figure, cases in prefill.CASES.items():
            for i, case in enumerate(cases):
                root, engine, data, rows = self.make_case(
                    self.root / figure, case, "deepseek", 100 - 10 * i
                )

            def report():
                with contextlib.redirect_stdout(io.StringIO()):
                    prefill.report(self.root / figure, figure, "deepseek", "vllm")

            report()
            with (self.root / figure / "prefill.csv").open() as f:
                result = list(csv.DictReader(f))
            self.assertEqual(float(result[0]["tpot_ms"]), 10.5)
            if figure == "9":
                self.assertEqual(
                    [r["case"] for r in result], ["base", "cc", "cc_scheduler", "full"]
                )
                self.assertEqual(float(result[-1]["ttft_ms"]), 95)
                self.assertEqual(float(result[-1]["vs_previous_pct"]), 12.5)
                self.assertEqual(float(result[-1]["vs_base_pct"]), 30)
            else:
                self.assertEqual(float(result[0]["cascadekv_gain_pct"]), 40)
                disk = root.parent / "disk" / "lmcache.yaml"
                config = prefill.read(disk)
                prefill.write(disk, dict(config, enable_async_loading=True))
                with self.assertRaisesRegex(ValueError, "synchronous Figure 7-8"):
                    report()
                prefill.write(disk, config)
            path = root / "engine.json"
            prefill.write(path, dict(engine, enable_prefix_caching=figure == "9"))
            with self.assertRaisesRegex(ValueError, "enable_prefix_caching"):
                report()
            prefill.write(path, engine)
            for key in ("async_restore", "async_scheduling", "stage"):
                invalid = prefill.read(path)
                if key == "async_scheduling":
                    invalid[key] = True
                else:
                    extra = invalid["kv_transfer_config"]["kv_connector_extra_config"]
                    extra[key] = "cc_scheduler" if key == "stage" else True
                prefill.write(path, invalid)
                with self.assertRaisesRegex(ValueError, f"synchronous Figure {figure}"):
                    report()
                prefill.write(path, engine)
            for value in (0, float("nan")):
                for field in ("ttft_ms", "tpot_ms"):
                    with self.assertRaises(ValueError):
                        prefill.summarize(
                            [{**rows[0], field: value}, *rows[1:]], "vllm"
                        )
            old = [
                dict(
                    request_id=r["request_id"],
                    sha256=r["sha256"],
                    prefill_ms=r["prefill_ms"],
                )
                for r in rows
            ]
            legacy = prefill.summarize(old, "vllm")
            self.assertIsNone(legacy["ttft_ms"])
            self.assertIsNone(legacy["tpot_ms"])
            with self.assertRaisesRegex(ValueError, "TPOT"):
                prefill.summarize([dict(old[0], ttft_ms=125), *rows[1:]], "vllm")
            with self.assertRaises(ValueError):
                prefill.summarize([old[0], *rows[1:]], "vllm")
            rows[0]["sha256"] = "different"
            for bad in (rows, rows[:-1]):
                prefill.write(root / "requests.json", dict(data, case=case, rows=bad))
                with self.assertRaises(ValueError):
                    report()


if __name__ == "__main__":
    unittest.main()
