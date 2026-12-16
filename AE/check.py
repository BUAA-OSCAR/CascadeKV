"""Validate a completed four-figure run with the standard library."""

import argparse
import csv
import json
import math
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

AE = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_text())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def replay_report(root, number, expected, tmp):
    run = root / number
    subprocess.run(
        [sys.executable, AE / ("Figure" + number) / "report.py", run, "--out", tmp],
        check=True,
    )
    for name in expected:
        require(
            (tmp / name).read_text() == (run / name).read_text(),
            f"{number}/{name} differs from the recorded measurements",
        )
    print(f"Figure {number} report matches its input records")


def check_series(run):
    summary = load(run / "summary.json")
    manifest = load(run / "manifest.json")
    require(
        summary["valid"]
        and summary["requests_per_pass"] == 324
        and len(set(manifest["sessions"])) == 64
        and manifest["clients"] == 64,
        "Figure 2 needs the complete 64-session trace",
    )
    for phase in ("mixed", "readonly"):
        stats = summary["phases"][phase]
        with (run / (phase + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        previous = 0.0
        for row in rows:
            start, end = float(row["start_s"]), float(row["end_s"])
            require(start == previous and end > start, f"{phase} time gap")
            for op in ("read", "write"):
                n = int(row[op + "_bytes"])
                require(
                    n >= 0
                    and math.isclose(n / (end - start) / 1e9, float(row[op + "_GB_s"])),
                    f"{phase} invalid {op} rate",
                )
            previous = end
        require(previous == stats["seconds"] and previous > 0, f"{phase} duration")
        for op in ("read", "write"):
            total = sum(int(r[op + "_bytes"]) for r in rows)
            require(
                total == stats[op + "_bytes"]
                and (total > 0) == (op == "read" or phase == "mixed"),
                f"{phase} {op} counters",
            )
            require(
                math.isclose(total / previous / 1e9, stats["mean_" + op + "_GB_s"]),
                f"{phase} mean {op} rate",
            )
    print("Figure 2 mixed and read-only byte counters match the sampled intervals")


def check_chunks(run, tmp):
    mod = runpy.run_path(str(AE / "Figure10/run.py"))
    manifest = load(run / "manifest.json")
    with (run / "samples.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k in ("drives", "block_mib", "round"):
            row[k] = int(row[k])
        row["chunk_mib"] = float(row["chunk_mib"])
        for k in ("serial_ms", "pipeline_ms", "speedup"):
            require(0 < float(row[k]) < math.inf, f"Figure 10 invalid {k}")
    cases = sorted({r["drives"] for r in rows})
    require(
        cases and set(cases) <= {1, 2, 4} and manifest["rounds"] == 50,
        "Figure 10 expects 50 rounds per point",
    )
    points = [(r["drives"], r["block_mib"], r["chunk_mib"], r["round"]) for r in rows]
    expected = {
        (d, b, c, i)
        for d in cases
        for b, sizes in mod["SIZES"].items()
        for c in sizes
        for i in range(50)
    }
    require(
        len(points) == len(expected) and set(points) == expected,
        "Figure 10 duplicate or missing observations",
    )
    mod["summarize"](rows, cases, tmp)
    require(
        load(tmp / "summary.json") == load(run / "summary.json"),
        "Figure 10 medians disagree with samples.csv",
    )
    print(f"Figure 10 verified {len(rows)} paired samples on drive counts {cases}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as path:
        tmp = Path(path)
        replay_report(args.root, "1", ["summary.json", "summary.csv"], tmp)
        check_series(args.root / "2")
        check_chunks(args.root / "10", tmp)
        replay_report(
            args.root, "11", ["fig11-1mib-summary.csv", "fig11-1mib-pairs.csv"], tmp
        )


if __name__ == "__main__":
    main()
