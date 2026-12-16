"""Select the 64 longest multi-turn ShareGPT sessions, preserving original user turns."""

import argparse
import hashlib
import json
from pathlib import Path


def prepare(source, length=64):
    with source.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    with source.open() as f:
        data = json.load(f)
    eligible = []
    empty = 0
    for i, session in enumerate(data):
        texts = [
            t["value"]
            for t in session["conversations"]
            if t["from"] == "human" and t["value"].strip()
        ]
        if not texts:
            empty += 1
        if len(texts) >= 2:
            eligible.append(
                dict(
                    id=session["id"],
                    source_index=i,
                    user_turns=texts,
                    human_turns=len(texts),
                    total_user_characters=sum(map(len, texts)),
                )
            )
    if len(eligible) < length:
        raise ValueError("insufficient multi-turn sessions")
    selected = sorted(eligible, key=lambda s: -s["total_user_characters"])[:length]
    return dict(
        source=str(source.resolve()),
        source_sha256=digest.hexdigest(),
        source_conversations=len(data),
        skipped_empty_sessions=empty,
        eligible_conversations=len(eligible),
        selection="longest_total_original_human_characters",
        variable_turns=True,
        min_turns=2,
        num_sessions=length,
        expected_requests=sum(s["human_turns"] for s in selected),
        min_total_user_characters=selected[-1]["total_user_characters"],
        max_total_user_characters=selected[0]["total_user_characters"],
        sessions=selected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = prepare(args.source)
    with args.output.open("x") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(
        payload["num_sessions"],
        "sessions,",
        payload["expected_requests"],
        "requests per pass",
    )
