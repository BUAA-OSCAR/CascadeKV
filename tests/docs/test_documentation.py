# SPDX-License-Identifier: Apache-2.0
"""Check repository documentation without running its example commands."""

import json
import re
import subprocess
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
DOCS = [ROOT / "README.md"]
for folder in ("docs", "examples", "benchmarks", "tests", "tools"):
    DOCS.extend(sorted((ROOT / folder).rglob("*.md")))


class Documentation(unittest.TestCase):
    def test_local_links(self):
        for doc in DOCS:
            links = re.findall(r'\]\(([^\s)]+)\)|(?:href|src)="([^"]+)"', doc.read_text())
            for markdown, html in links:
                url = urlsplit(markdown or html)
                if url.scheme or url.netloc:
                    continue
                with self.subTest(doc=doc.relative_to(ROOT), link=markdown or html):
                    path = doc.parent / unquote(url.path) if url.path else doc
                    self.assertTrue(path.exists(), path)
                    if url.fragment and path.suffix == ".md":
                        headings = re.findall(r"^#+ (.+)$", path.read_text(), re.M)
                        anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                                   for h in headings}
                        self.assertIn(unquote(url.fragment), anchors)

    def test_connector_reference(self):
        doc = (ROOT / "docs/configuration.md").read_text()
        section = doc.split("## Connect vLLM to CascadeKV\n", 1)[1].split("\n## ", 1)[0]
        fields = dict(re.findall(r"^\| `(\w+)` \| ([^|]+) \|", section, re.M))
        expected = dict(
            io_config="Required", metadata_socket="Required", cache_namespace="Required",
            async_restore="`true`", save_decode="`false`",
        )
        self.assertEqual(fields, expected)
        for model in ("qwen2.5-14b", "deepseek-v2-lite"):
            with self.subTest(model=model):
                path = ROOT / "examples" / model / "connector.json"
                options = json.loads(path.read_text())["kv_connector_extra_config"]
                self.assertEqual(options.keys(), expected.keys())
                self.assertIs(options["async_restore"], True)
                self.assertIs(options["save_decode"], False)

    def test_examples(self):
        for doc in DOCS:
            for language, code in re.findall(r"^```(\w+)\n(.*?)^```", doc.read_text(), re.M | re.S):
                with self.subTest(doc=doc.relative_to(ROOT), example=code.splitlines()[:1]):
                    if language == "json":
                        json.loads(code)
                    if language in ("sh", "bash"):
                        subprocess.run(["bash", "-n"], input=code, text=True, check=True)
                        for script in re.findall(
                            r"(?<![\w/-])(?:examples|tests|benchmarks|tools)/[\w./-]+\.(?:py|sh)\b",
                            code,
                        ):
                            self.assertTrue((ROOT / script).is_file(), script)
