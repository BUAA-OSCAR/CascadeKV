# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.common import GIB, ROOT, baselines, read, write
from benchmarks.common.config import configure, file_scratch, meta_command, select_storage


def sizes(name):
    return (1, 2, 4, 8) if name == "deepseek-v2-lite" else (1, 2)


def templates(name):
    return ["benchmark.json" if tp == 1 else f"benchmark-tp{tp}.json" for tp in sizes(name)]


class Capacity(unittest.TestCase):
    def test_rocm_attention_override(self):
        cfg = read(ROOT / "examples/deepseek-v2-lite/benchmark.json")
        cfg["engine"]["attention_backend"] = "CUSTOM"
        _, engine, _ = configure(cfg, ROOT, ROOT, ROOT / "sock", "deepseek", rocm=True)
        self.assertEqual(engine["attention_backend"], "CUSTOM")

    def test_rocm_workloads(self):
        from benchmarks.sharegpt.runner import server
        root = ROOT
        for example, attention in (("deepseek-v2-lite", "TRITON_MLA"),
                                   ("qwen2.5-14b", "TRITON_ATTN")):
            for workload in ("vllm_benchmark", "sharegpt"):
                for backend in ("io_uring", "spdk"):
                    cmd = ["bash", root / "examples" / example / "run-vllm.sh",
                           "--dry-run", "--rocm", "--workload", workload]
                    if backend == "spdk":
                        cmd.extend(["--spdk-profile", root / "benchmarks/spdk.json"])
                    run = json.loads(subprocess.check_output(cmd))
                    self.assertEqual(run["accelerator"], "hip")
                    self.assertEqual(run["backend"], backend)
                    self.assertEqual(run["engine"]["attention_backend"], attention)
                    flags = server(run["engine"], 18019)
                    self.assertEqual(flags[flags.index("--attention-backend") + 1], attention)
        cfg = json.loads((root / "examples/deepseek-v2-lite/benchmark-tp2.json").read_text())
        cfg["gpus"] = [3, 1]
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="7", HIP_VISIBLE_DEVICES="4"):
            _, _, env = configure(cfg, Path("/tmp"), "pool", "sock", "deepseek", rocm=True)
        self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "3,1")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertNotIn("HIP_VISIBLE_DEVICES", env)

    def test_templates(self):
        root = ROOT / "examples"
        for name, model in (
            ("qwen2.5-14b", "qwen2.5"),
            ("deepseek-v2-lite", "deepseek"),
        ):
            for filename in templates(name):
                cfg = read(root / name / filename)
                io, engine, _ = configure(cfg, root, root, root / "sock", model)
                opts = engine["kv_transfer_config"]["kv_connector_extra_config"]
                self.assertEqual(engine["tensor_parallel_size"], io["ranks"])
                self.assertEqual(cfg["io"]["capacity_gib"], 1024)
                self.assertNotIn("staging_gib", io)
                self.assertEqual(io["capacity_gib"], 1024)
                self.assertNotIn("capacity", opts)
                self.assertNotIn("block_bytes", io)

    def test_unsupported_tp(self):
        root = ROOT
        cfg = read(root / "examples/deepseek-v2-lite/benchmark-tp4.json")
        for tp in (3, 5, 6, 7, 16):
            cfg["io"]["ranks"] = tp
            with self.assertRaisesRegex(ValueError, "requires TP"):
                configure(cfg, root, root, root / "sock", "deepseek")

    def test_custom_ssd_budget(self):
        cfg = read(ROOT / "examples/qwen2.5-14b/benchmark-tp2.json")
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "input.json"
            for gib in (256, 257):
                cfg["io"]["capacity_gib"] = gib
                write(config, cfg)
                for workload in ("vllm_benchmark", "sharegpt"):
                    for system in ("cascadekv", "lmcache", "mooncake"):
                        with self.subTest(gib=gib, workload=workload, system=system):
                            cmd = [sys.executable, "-B", ROOT / "benchmarks/benchmark.py",
                                   "--dry-run", "--config", config,
                                   "--workload", workload, "--system", system]
                            result = json.loads(subprocess.check_output(cmd))
                            self.assertEqual(result["capacity_gib"], gib)
                            if system == "cascadekv":
                                self.assertEqual(result["io"]["capacity_gib"], gib)
                            elif system == "lmcache":
                                self.assertEqual(result["lmcache"]["max_local_disk_size"], gib / 2)
                            else:
                                for key in ("TOTAL_SIZE_LIMIT_BYTES", "BUCKET_MAX_TOTAL_SIZE",
                                            "BUCKET_MAX_PHYSICAL_BYTES"):
                                    self.assertEqual(result["offload"]["MOONCAKE_OFFLOAD_" + key],
                                                     str(gib * GIB // 2))

    def test_ssd_budget_validation(self):
        cfg = read(ROOT / "examples/qwen2.5-14b/benchmark.json")
        with patch.dict(os.environ, LMCACHE_MAX_LOCAL_DISK_SIZE="999"):
            _, _, env = configure(cfg, ROOT, ROOT, ROOT / "sock", system="lmcache")
            self.assertNotIn("LMCACHE_MAX_LOCAL_DISK_SIZE", env)
        for system in ("cascadekv", "lmcache", "mooncake"):
            for value in (None, True, 0, -1, 1.5, "256"):
                cfg["io"]["capacity_gib"] = value
                with self.subTest(system=system, value=value):
                    with self.assertRaisesRegex(ValueError, "capacity_gib"):
                        configure(cfg, ROOT, ROOT, ROOT / "sock", system=system)
        with self.assertRaisesRegex(ValueError, "whole bytes"):
            baselines.profile("mooncake", ROOT, dict(ranks=3, capacity_gib=1))

    def test_scratch_budget_with_headroom(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(Path, "is_mount", return_value=True),
            patch("shutil.disk_usage") as usage,
        ):
            cfg = dict(scratch_mount=tmp)
            for gib in (256, 2048):
                io = dict(capacity_gib=gib, ranks=2)
                usage.return_value.free = (gib + 4) * GIB
                self.assertEqual(file_scratch(cfg, io), Path(tmp).resolve())
                usage.return_value.free -= 1
                with self.assertRaisesRegex(RuntimeError, "insufficient free space"):
                    file_scratch(cfg, io)

    def test_identical_workload(self):
        root = ROOT
        spdk = read(root / "benchmarks/spdk.json")
        for name, model in (("qwen2.5-14b", "qwen2.5"), ("deepseek-v2-lite", "deepseek")):
            for filename in templates(name):
                cfg = read(root / "examples" / name / filename)
                cfg["io"]["staging_gib"] = (
                    17  # Explicit instance budget survives backend selection.
                )
                for key in ("chunk_sizing", "auto_calibrate"):
                    with self.assertRaisesRegex(ValueError, "calibration.json"):
                        select_storage(dict(cfg, io={**cfg["io"], key: True}), spdk)
                a, engine, env = configure(cfg, root, root, root / "sock", model)
                other = select_storage(cfg, spdk)
                b, engine2, env2 = configure(other, root, None, root / "sock", model)
                self.assertEqual(a["staging_gib"], 17)
                self.assertEqual(engine, engine2)
                self.assertEqual(env, env2)
                self.assertNotIn("storage_path", b)
                self.assertNotIn("chunk_sizing", b)
                self.assertEqual(b["backend"], "spdk")
                self.assertEqual(a["read_qd"], 32)
                self.assertEqual(b["read_qd"], 4)
                self.assertTrue(b["pool_name"].endswith("-vllm_benchmark"))
                for key in ("capacity_gib", "ranks", "staging_gib", "cores"):
                    self.assertEqual(a[key], b[key])
                with self.assertRaises(ValueError):
                    meta_command("meta", "p", "s", b)
                b.update(allow_raw_nvme=True, devices=["0000:01:00.0"])
                self.assertEqual(meta_command("meta", "p", "s", b), ["meta", "p", "s"])
                with self.assertRaisesRegex(ValueError, "named pool"):
                    meta_command("meta", "p", "s", dict(b, pool_name=""))
                with self.assertRaises(ValueError):
                    select_storage(cfg, dict(spdk, ranks=1))

    def test_named_pools(self):
        root = ROOT
        cfg = read(root / "examples/qwen2.5-14b/benchmark.json")
        spdk = read(root / "benchmarks/spdk.json")
        custom = dict(spdk, pool_name="existing", store_gib=2048)
        io = select_storage(cfg, custom)["io"]
        self.assertEqual((io["pool_name"], io["store_gib"], io["read_qd"]), ("existing", 2048, 4))
        self.assertEqual(select_storage(dict(cfg, io=dict(io, read_qd=32)))["io"]["read_qd"], 4)
        self.assertEqual(cfg["io"]["read_qd"], 32)
        for name in ("", "..", "a/b", "x" * 96, 1):
            with self.assertRaisesRegex(ValueError, "pool_name"):
                select_storage(cfg, dict(spdk, pool_name=name))

    def test_offline_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = base / "input.json"
            config.write_bytes((ROOT / "examples/qwen2.5-14b/benchmark.json").read_bytes())
            device = base / "spdk" / "devices.json"
            device.parent.mkdir()
            device.write_bytes((ROOT / "examples/spdk.json").read_bytes())
            runner = [sys.executable, ROOT / "benchmarks/benchmark.py", "--dry-run",
                      "--config", config]

            def preview(*args):
                return json.loads(subprocess.check_output([*runner, *args]))

            self.assertEqual(preview()["chunk_source"], "default")
            data = dict(ssd_gib_s=8, h2d_gib_s=16, control_us=0.25, dseq_kib=128)
            (base / "calibration.json").write_text(json.dumps(data))
            for workload in ("vllm_benchmark", "sharegpt"):
                case = preview("--workload", workload)
                self.assertEqual(case["calibration.json"], data)
                self.assertNotIn("chunk_sizing", case["io"])
            self.assertNotIn("calibration.json", preview("--system", "lmcache"))
            self.assertEqual(preview("--spdk-profile", device)["chunk_source"], "default")
            (device.parent / "calibration.json").write_text(json.dumps(data))
            self.assertEqual(preview("--spdk-profile", device)["calibration.json"], data)
            (base / "calibration.json").write_text("{}")
            self.assertNotEqual(subprocess.run(runner, capture_output=True).returncode, 0)

    def test_cli_previews(self):
        root = ROOT
        runner = root / "benchmarks/benchmark.py"
        def preview(*args):
            return json.loads(subprocess.check_output(
                [sys.executable, runner, "--dry-run", *args], cwd=root))
        for model, folder in (("qwen2.5", "qwen2.5-14b"),
                              ("deepseek", "deepseek-v2-lite")):
            for filename in templates(folder):
                args = ["--model", model, "--config", root / "examples" / folder / filename,
                        "--output", root / "build/dry-run-preview"]
                files = preview(*args)
                raw = preview(*args, "--spdk-profile", root / "benchmarks/spdk.json")
                self.assertEqual(files["engine"], raw["engine"])
                self.assertEqual(files["prompt_tokens"], raw["prompt_tokens"])
                self.assertFalse(raw["create_pool"])
                self.assertTrue(raw["async_restore"])
                self.assertEqual(raw["read_qd"], 4)
                self.assertEqual(raw["io"]["read_qd"], 4)
                self.assertEqual(files["io"]["read_qd"], 32)
                self.assertEqual(raw["pool_name"], raw["io"]["pool_name"])
                chat = preview(*args, "--workload", "sharegpt", "--create-pool",
                               "--spdk-profile", root / "benchmarks/spdk.json")
                self.assertTrue(chat["create_pool"])
                self.assertNotEqual(chat["pool_name"], raw["pool_name"])
                self.assertNotIn("store_gib", chat["io"])
                self.assertFalse(raw["io"]["allow_raw_nvme"])
                self.assertNotIn("storage_path", raw["io"])
                self.assertIn("storage_path", files["io"])

        for opts in (["--create-pool"], ["--spdk-profile", root / "benchmarks/spdk.json",
                                         "--create-blobstore"]):
            result = subprocess.run([sys.executable, runner, "--dry-run", *opts], capture_output=True)
            self.assertEqual(result.returncode, 2)
        custom = preview("--model", "/weights/llama", "--config",
                         root / "examples/qwen2.5-14b/benchmark.json")
        self.assertEqual(custom["io"]["model_config"], "/weights/llama/config.json")
        self.assertEqual(custom["workload"], "vllm_benchmark")
        self.assertNotIn("block_bytes", custom["io"])


class Examples(unittest.TestCase):
    def test_unsupported_tp(self):
        examples = ROOT / "examples"
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "service"
            args = [sys.executable, examples / "prepare.py", examples / "deepseek-v2-lite",
                    "--model-dir", temp, "--output", dest, "--spdk", "--tp", "3"]
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("requires TP", result.stderr)
            self.assertFalse(dest.exists())

    def test_service_profiles(self):
        root = ROOT / "examples"
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            (base / "config.json").write_text("{}")
            for name in ("qwen2.5-14b", "deepseek-v2-lite"):
                for tp in sizes(name):
                    for backend in ("spdk", "io_uring"):
                        dest = base / f"{name}-{tp}-{backend}"
                        args = [sys.executable, "-B", root / "prepare.py", root / name,
                                "--model-dir", base, "--output", dest, "--tp", str(tp)]
                        args += ["--spdk"] if backend == "spdk" else ["--storage-path", base / "pool"]
                        subprocess.check_output(args)
                        io = read(dest / "io.json")
                        extra = read(dest / "connector.json")["kv_connector_extra_config"]
                        self.assertEqual(io["backend"], backend)
                        self.assertEqual(io["ranks"], tp)
                        self.assertNotIn("staging_gib", io)
                        self.assertEqual(io["capacity_gib"], 1024)
                        self.assertEqual(io["model_config"], str(base / "config.json"))
                        self.assertNotIn("block_bytes", io)
                        self.assertEqual(extra["io_config"], str(dest / "io.json"))
                        self.assertEqual(extra["metadata_socket"], str(dest / "metadata.sock"))
                        self.assertNotIn("stage", extra)
                        self.assertTrue(extra["async_restore"])
                        if backend == "spdk":
                            self.assertFalse(io["allow_raw_nvme"])
                            self.assertNotIn("storage_path", io)
                        else:
                            self.assertNotIn("devices", io)
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertFalse((base / "pool").exists())

    def test_systems_and_workloads(self):
        for ranks in (1, 2):
            for system in ("lmcache", "mooncake"):
                io = dict(ranks=ranks, capacity_gib=1024)
                profile, env = baselines.profile(system, Path("pool"), io)
                self.assertEqual(profile["lookup_server_worker_ids"], list(range(ranks)))
                self.assertFalse(profile["enable_async_loading"])
                if system == "mooncake":
                    self.assertEqual(profile["max_local_cpu_size"], 10)
                    self.assertEqual(env["MOONCAKE_URING_READ_METRICS"], "1")
                else:
                    self.assertEqual(profile["max_local_disk_size"] * ranks, 1024)
        runner = ROOT / "benchmarks/benchmark.py"
        for workload in ("vllm_benchmark", "sharegpt"):
            engines = []
            for system in ("cascadekv", "lmcache", "mooncake"):
                command = [sys.executable, "-B", runner, "--dry-run", "--workload",
                           workload, "--system", system]
                preview = json.loads(subprocess.check_output(command))
                engine = preview["engine"]
                connector = engine.pop("kv_transfer_config")
                engines.append(engine)
                self.assertEqual(preview["workload"], workload)
                if system == "cascadekv":
                    self.assertTrue(connector["kv_connector_extra_config"]["async_restore"])
                    self.assertFalse(engine["async_scheduling"])
                else:
                    self.assertNotIn("io", preview)
                    self.assertEqual(connector["kv_connector"], "LMCacheConnectorV1")
                    self.assertNotEqual(subprocess.run(
                        command + ["--create-pool"], capture_output=True).returncode, 0)
            self.assertEqual(engines, [engines[0]] * 3)
