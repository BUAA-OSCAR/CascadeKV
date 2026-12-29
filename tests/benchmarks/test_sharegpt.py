# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from benchmarks.common import read, write
from benchmarks.common.metrics import phase_times, summarize
from benchmarks.sharegpt import client, dataset, runner


class ShareGPT(unittest.TestCase):
    def test_sharegpt_wall_time(self):
        second = 1_000_000_000
        timing = {"fill": [second, 7 * second], "replay": [18 * second, 20 * second]}
        rows = [
            dict(request_id=f"online-ae-{tag}-s{i:05d}-t01", sha256="x",
                 prefill_ms=1, ttft_ms=2, tpot_ms=3)
            for tag, count in [("populate", 17402), ("measure", 324)] for i in range(count)
        ]
        summary = summarize(rows, "sharegpt", timing)
        self.assertEqual(summary["total_time_s"], 19)
        self.assertEqual(summary["workload_time_s"], 8)
        self.assertEqual(summary["phases"]["fill"]["total_time_s"], 6)
        self.assertEqual(summary["phases"]["replay"]["total_time_s"], 2)
        for bad in ({"fill": [1, 2]}, {"fill": [2, 1], "replay": [3, 4]},
                    {"fill": [1, 3], "replay": [2, 4]}):
            with self.assertRaises(ValueError):
                phase_times("sharegpt", bad)

    def test_replay_clock(self):
        http = MagicMock()
        tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1])
        sessions = [dict(id="a", user_turns=["one", "two"])]
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(sys.modules, {"aiohttp": http}),
            patch.object(client, "chat", new=AsyncMock(return_value="ok")),
            patch.object(client.time, "monotonic_ns", side_effect=[10, 20, 45]),
        ):
            prompts, span = asyncio.run(client.replay(
                "test", tokenizer, sessions, "populate", Path(temp) / "history.json"))
        self.assertEqual(len(prompts), 2)
        self.assertEqual(span, [10, 45])

    def test_sharegpt(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source"
            write(path, [
                dict(id=i, conversations=[{"from": "human", "value": s} for s in turns])
                for i, turns in enumerate([["too few"], ["a", "b"], ["abc", "c"]])
            ])
            self.assertEqual([s["id"] for s in dataset.prepare(path, 2)], [2, 1])
            with self.assertRaises(ValueError):
                dataset.check_source(path)
            key = "online-ae-measure-s00001-t01"
            event = dict(request_id=key, prompt_tokens=3, generation_tokens=16,
                         prefill_seconds=0.25, queue_seconds=0.125, decode_seconds=1.5)
            path.write_text(runner.MARKER + json.dumps(event))
            row, = runner.online_rows(path, {key: (3, "hash")})
            self.assertEqual((row["prefill_ms"], row["ttft_ms"], row["tpot_ms"]), (250, 375, 100))
            with self.assertRaises(ValueError):
                runner.online_rows(path, {key: (4, "hash")})

    def test_fill_then_replay(self):
        sessions = [{"id": i} for i in range(4096)]
        tokenizer = MagicMock()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoTokenizer=tokenizer)}),
            patch.object(client, "prepare", return_value=sessions),
            patch.object(client, "replay", new_callable=AsyncMock) as replay,
            patch.object(client.time, "sleep"),
        ):
            root = Path(tmp)
            replay.side_effect = [({"first": (1, "a")}, [10, 20]), ({"last": (2, "b")}, [30, 40])]
            prompts = client.run("url", "model", root / "source", root / "history", root)
            self.assertEqual(set(prompts), {"first", "last"})
            fill, repeated = replay.await_args_list
            self.assertEqual(fill.args[2:], (sessions, "populate", root / "history/populate.json"))
            self.assertEqual(repeated.args[2:], (sessions[:64], "measure", root / "history/benchmark.json"))
            self.assertEqual(read(root / "timing.json"), {"fill": [10, 20], "replay": [30, 40]})
            self.assertTrue((root / "replay_ns.json").is_file())

    def test_server_launch(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "port_open", return_value=False),
            patch.object(runner, "process") as process,
            patch.object(runner, "wait_for"),
            patch("os.sched_getaffinity", return_value={2, 3}) as affinity,
            patch.object(client, "run", return_value={}) as run,
        ):
            root = Path(tmp)
            (root / "server.log").touch()
            engine = dict(model="m", trust_remote_code=True, async_scheduling=False)
            rows = runner.measure(root, engine, {}, (1, "2,3"), root / "data", root / "history", 18019)
            affinity.assert_called_once_with(process.return_value.__enter__.return_value.pid)
            command = process.call_args.args[0]
            self.assertEqual(command[:3], ["numactl", "--physcpubind=2,3", "--membind=1"])
            self.assertIn("vllm.entrypoints.openai.api_server", command)
            self.assertIn("--no-async-scheduling", command)
            run.assert_called_once_with("http://127.0.0.1:18019/v1/chat/completions", "m",
                                        root / "data", root / "history", root, True)
            self.assertEqual(rows, [])
