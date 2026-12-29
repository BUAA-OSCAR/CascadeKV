# SPDX-License-Identifier: Apache-2.0
"""Verify the ShareGPT source and select multi-turn conversations."""

import hashlib
import json

FILL_SESSIONS = 4096
REPLAY_SESSIONS = 64
SHAREGPT_SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"


def check_source(source):
    digest = hashlib.sha256()
    with source.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHAREGPT_SHA256:
        raise ValueError("expected ShareGPT_V3_unfiltered_cleaned_split.json")


def prepare(source, length=FILL_SESSIONS):
    with source.open() as f:
        data = json.load(f)
    eligible = []
    for session in data:
        texts = [
            t["value"]
            for t in session["conversations"]
            if t["from"] == "human" and t["value"].strip()
        ]
        if len(texts) >= 2:
            eligible.append(
                dict(
                    id=session["id"],
                    user_turns=texts,
                    total_user_characters=sum(map(len, texts)),
                )
            )
    if len(eligible) < length:
        raise ValueError("insufficient multi-turn sessions")
    return sorted(eligible, key=lambda s: -s["total_user_characters"])[:length]
