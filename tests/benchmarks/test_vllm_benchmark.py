# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.common import ROOT, read, write
from benchmarks.common.metrics import phase_times
from benchmarks.vllm_benchmark import runner


class VLLMBenchmark(unittest.TestCase):
    def test_file_benchmark_prompts(self):
        prompts, order = runner.offline_inputs(32)
        self.assertEqual(len(prompts), 30)
        self.assertEqual({len(row) for row in prompts}, {32})
        self.assertEqual(sorted(order), sorted(list(range(30)) * 3))
        self.assertEqual(runner.offline_inputs(33)[1], order)
        self.assertEqual(runner.VLLM_PROMPT_TOKENS, 100_000)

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
            patch.object(runner, "offline_inputs", return_value=(prompts, order)),
        ):
            with patch.object(runner.time, "monotonic_ns", side_effect=[10, 2_500_000_010]):
                rows, timing = runner.offline({})
        self.assertEqual(phase_times("vllm_benchmark", timing)["all"],
                         {"total_time_s": 2.5, "workload_time_s": 2.5})
        self.assertEqual([row["prefill_ms"] for row in rows], [250] * 3)
        self.assertEqual([row["ttft_ms"] for row in rows], [2250] * 3)
        self.assertEqual([row["tpot_ms"] for row in rows], [250] * 3)
        self.assertEqual([row["request_id"] for row in rows], ["0-1", "1-0", "2-0"])

    def test_worker_entry_point(self):
        # Start the public worker from outside the checkout with a tiny fake engine.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "engine.json", {})
            (root / "vllm.py").write_text(
                "from types import SimpleNamespace as NS\n"
                "SamplingParams = dict\n"
                "class LLM:\n"
                "    def __init__(self, **kwargs): pass\n"
                "    def generate(self, batch, params):\n"
                "        metrics = NS(queued_ts=1, scheduled_ts=2, first_token_ts=3, last_token_ts=4)\n"
                "        return [NS(**row, finished=True, metrics=metrics,\n"
                "                   outputs=[NS(token_ids=[0] * 16)]) for row in batch]\n"
            )
            cmd = [sys.executable, "-B", ROOT / "benchmarks/replay.py", root, "8"]
            env = dict(os.environ, PYTHONPATH=tmp, MOONCAKE_URING_READ_METRICS="0")
            bad = subprocess.run(cmd + ["-1"], cwd=root, env=env, capture_output=True, timeout=15)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(b"CPU affinity mismatch", bad.stderr)
            self.assertFalse((root / "offline.json").exists())
            mask = ",".join(map(str, sorted(os.sched_getaffinity(0))))
            subprocess.run(cmd + [mask], cwd=root, env=env, check=True, timeout=15)
            rows = read(root / "offline.json")
            self.assertEqual(len(rows), 90)
            self.assertEqual(len({row["sha256"] for row in rows}), 30)
            start, end = read(root / "timing.json")["all"]
            self.assertLess(start, end)
