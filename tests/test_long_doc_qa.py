# SPDX-License-Identifier: Apache-2.0
"""Check all S3 configurations without a GPU or inference libraries."""

import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RUN = Path(__file__).resolve().parents[1] / "benchmarks" / "long_doc_qa" / "run.py"


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux cgroup runner")
class LongDocQA(unittest.TestCase):
    def test_mla_restore_log(self):
        parse = runpy.run_path(str(RUN.with_name("report.py")))["mla_restore"]
        for mode, streams, depth in (("scatter", 2, 4), ("batch_dma", 1, 8)):
            log = (f"CascadeKV rank 0 MLA restore={mode} priority=-5 "
                   f"scratch_bytes=0 streams={streams} depth={depth}")
            self.assertEqual(parse(log), f"{mode}, streams={streams}, depth={depth}")
        with self.assertRaises(ValueError):
            parse("MLA restore=scatter\nother streams=2 depth=4")

    def test_previews(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "results"
            for model, docs in (("qwen", 16), ("deepseek", 100)):
                workload = None
                for system in ("cascadekv", "lmcache", "fast_file"):
                    with self.subTest(model=model, system=system):
                        preview = json.loads(subprocess.check_output([
                            sys.executable, "-B", RUN, "--dry-run", "--model", model,
                            "--system", system, "--output", output,
                        ], cwd=temp))
                        client = preview["client"]
                        self.assertEqual(client[client.index("--num-documents") + 1], str(docs))
                        self.assertEqual(client[client.index("--max-inflight-requests") + 1], "4")
                        self.assertEqual(client[client.index("--document-length") + 1], "32768")
                        self.assertEqual(client[client.index("--repeat-count") + 1], "2")
                        self.assertEqual(client[client.index("--shuffle-seed") + 1], "0")
                        self.assertEqual(client[client.index("--output-len") + 1], "16")
                        if workload is not None:
                            self.assertEqual(client, workload)
                        workload = client
                        base = preview["baseline"]
                        self.assertFalse(base["files"])
                        self.assertNotIn("--kv-transfer-config", base["cmd"])
                        self.assertNotIn("--enable-hierarchical-cache", base["cmd"])
                        run = preview["service"]
                        cmd = run["cmd"]
                        if system == "cascadekv":
                            io = run["files"]["io.json"]
                            self.assertEqual(io["capacity_gib"], 512)
                            self.assertEqual(io["staging_gib"], 48)
                            self.assertEqual(io["read_qd"], 32)
                            self.assertNotIn("mla_batch_dma", io)
                            self.assertNotIn("block_bytes", io)
                        elif system == "lmcache":
                            cfg = run["files"]["lmcache.yaml"]
                            self.assertTrue(cfg["extra_config"]["use_odirect"])
                            self.assertEqual(cfg["max_local_cpu_size"], 48)
                        else:
                            key = "--hicache-storage-backend-extra-config"
                            self.assertEqual(json.loads(cmd[cmd.index(key) + 1])["read_workers"], 32)
                            size = float(cmd[cmd.index("--hicache-size") + 1])
                            self.assertAlmostEqual(size * 1e9 / 2**30, 39)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
