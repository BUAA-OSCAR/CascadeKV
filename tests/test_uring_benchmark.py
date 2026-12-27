"""Host checks for the io_uring example benchmarks."""

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "examples/qwen2.5-14b-uring")
)
import replay


class Bandwidth(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def emit(self, name, *records):
        (self.root / f"{name}.bin").write_bytes(
            b"".join(struct.pack("<5q", *row) for row in records)
        )

    def test_native_worker_trace(self):
        meta = Path(
            os.getenv(
                "CKV_TEST_META",
                Path(__file__).resolve().parents[1] / "build/ckv-meta-test",
            )
        )
        worker = meta.with_name("worker_test")
        if not worker.exists():
            self.skipTest("build the native worker test to check its trace")
        subprocess.run([worker, meta, self.root], check=True, timeout=15)
        samples = replay.load(self.root / "rank-0.bin")
        self.assertEqual(samples[:, 0].tolist(), [5 << 20, 3 << 20])
        for _, start, end, copy, done in samples:
            self.assertTrue(0 < start < end <= copy < done)

    def test_single_rank_and_missing_rank(self):
        self.emit("rank-0", (100, 10, 20, 30, 40), (40, 50, 60, 60, 70))
        row = replay.bandwidth(self.root, 1, 12)
        self.assertEqual(row["read_bytes"], 140)
        self.assertEqual(row["ssd_active_s"], 20e-9)
        self.assertEqual(row["either_active_s"], 40e-9)
        with self.assertRaises(FileNotFoundError):
            replay.bandwidth(self.root, 2, 12)

    def test_two_ranks_and_shared_fence(self):
        self.emit("rank-0", (100, 10, 30, 50, 70), (100, 15, 20, 50, 70))
        self.emit("rank-1", (100, 20, 40, 45, 60), (100, 55, 65, 80, 90))
        row = replay.bandwidth(self.root, 2, 12)
        self.assertEqual(row["read_bytes"], 400)
        self.assertEqual(row["ssd_active_s"], 40e-9)
        self.assertEqual(row["gpu_active_s"], 35e-9)
        self.assertEqual(row["either_active_s"], 65e-9)
        self.assertAlmostEqual(row["e2e_gib_s"], 400 / replay.GIB / 65e-9)

    def test_file_benchmark_prompts(self):
        prompts, order = replay.offline_inputs(32)
        self.assertEqual(len(prompts), 30)
        self.assertEqual({len(row) for row in prompts}, {32})
        self.assertEqual(sorted(order), sorted(list(range(30)) * 3))
        self.assertEqual(replay.offline_inputs(33)[1], order)
        self.assertEqual(replay.VLLM_PROMPT_TOKENS, 100_000)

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
            patch.object(replay, "offline_inputs", return_value=(prompts, order)),
        ):
            rows = replay.offline({})
        self.assertEqual([row["prefill_ms"] for row in rows], [250] * 3)
        self.assertEqual([row["ttft_ms"] for row in rows], [2250] * 3)
        self.assertEqual([row["tpot_ms"] for row in rows], [250] * 3)
        self.assertEqual([row["request_id"] for row in rows], ["0-1", "1-0", "2-0"])


if __name__ == "__main__":
    unittest.main()
