#!/usr/bin/env python3
"""Create one deterministic token-id prompt shared by both engines."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.length <= 0:
        raise ValueError("--length must be positive")

    rng = random.Random(args.seed)
    # This ordinary-token interval is valid for all models in the local suite
    # and deliberately avoids low-valued special/control tokens.
    prompt = [1000 + rng.randrange(20000) for _ in range(args.length)]
    payload = {
        "schema_version": 1,
        "seed": args.seed,
        "prompts": [prompt],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
