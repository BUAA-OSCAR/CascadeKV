"""Aggregate valid headroom/eviction pairs; keep every attempted seed for audit."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, quantiles

if not __debug__:
    raise RuntimeError("run with assertions enabled to validate raw counters")

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)

p.add_argument("--out", type=Path, help="destination for the report")
args = p.parse_args()
root = args.root
out = args.out or root
qds = (1, 2, 4, 8, 16, 32, 64)


def load(path):
    return json.loads(path.read_text())


def check_arm(row):
    bins = row["bins"]
    if len(bins) != 4:
        raise ValueError("expected four timed seconds")
    native = row["backend"] == "cascadekv"
    counts = row["slot_counts"] if native else row["reader_counts"]
    assert len(counts) == row["qd"]
    assert sum(counts) * row["mib"] / 4096 == row["read_gib_s"]
    assert sum(b["write_mib"] for b in bins) / 4 == row["write_mib_s"]
    reasons = []
    if min(counts) <= 0:
        reasons.append("idle foreground slot")
    if abs(row["write_mib_s"] - row["rate"]) > 0.05 * row["rate"]:
        reasons.append("completed write rate")
    for b in bins:
        width = b["seconds"] if native else b["end_s"] - b["start_s"]
        if not 0.85 < width < 1.15:
            reasons.append("sampling interval")
        if not b["write_mib"]:
            reasons.append("empty write window")
        if (b["victims"] > 0) != row["full"]:
            reasons.append("eviction window")
        if not native and b["device_read_bytes"] <= 0:
            reasons.append("empty md read window")
    if native:
        assert row["marker_check"] and row["reads_drained"] >= sum(counts)
        if row["peak_outstanding"] != row["qd"]:
            reasons.append("peak queue depth")
    elif (
        row["device_to_application_read_ratio"] is None
        or abs(row["device_to_application_read_ratio"] - 1) > 0.05
    ):
        reasons.append("md read ratio")
    if (not reasons) != row["valid"]:
        raise ValueError("stored arm validity disagrees with the counters")
    return ", ".join(sorted(set(reasons)))


rows, all_pairs = [], []
targets = set()
mib = 1
for backend in ("cascadekv", "disk"):
    run = root / f"{backend}-{mib}"
    coverage = load(run / "coverage.json")
    coverage = [cell for cell in coverage if cell["rate"] == 16]
    if sorted(cell["qd"] for cell in coverage) != list(qds):
        raise ValueError(f"missing or duplicate concurrency in {run}/coverage.json")
    for cell in coverage:
        targets.add(cell.get("target", 3))
        qd, rate = cell["qd"], cell["rate"]
        trials = {}
        for path in run.glob(f"r{rate}-q{qd}-s*-f*.json"):
            r = load(path)
            assert (r["backend"], r["mib"], r["qd"], r["rate"]) == (
                backend,
                mib,
                qd,
                rate,
            )
            expected = f"r{rate}-q{qd}-s{r['seed']}-f{int(r['full'])}.json"
            if path.name != expected:
                raise ValueError(f"inconsistent sample identity in {path}")
            trials.setdefault(r["seed"], {})[r["full"]] = r
        head, evict, losses = [], [], []
        for seed, pair in sorted(trials.items()):
            a, b = pair[False], pair[True]
            valid = a["valid"] and b["valid"]
            loss = (
                100 * (1 - b["read_gib_s"] / a["read_gib_s"])
                if a["read_gib_s"]
                else None
            )
            all_pairs.append(
                dict(
                    mib=mib,
                    backend=backend,
                    qd=qd,
                    rate=rate,
                    seed=seed,
                    valid=valid,
                    headroom=a["read_gib_s"],
                    eviction=b["read_gib_s"],
                    loss_pct=loss,
                    head_issues=check_arm(a),
                    full_issues=check_arm(b),
                    head_write=a["write_mib_s"],
                    full_write=b["write_mib_s"],
                )
            )
            if valid:
                losses.append(loss)
                head.append(a["read_gib_s"])
                evict.append(b["read_gib_s"])
        assert len(losses) == cell["pairs"]
        if cell.get("target", 3) >= 100:
            # Inclusive linear interpolation at position 0.99 * (n - 1).
            tail = (
                quantiles(losses, n=100, method="inclusive")[98]
                if len(losses) >= 100
                else None
            )
        rows.append(
            dict(
                backend=backend,
                mib=mib,
                rate=rate,
                qd=qd,
                headroom_gib_s=median(head) if head else None,
                eviction_gib_s=median(evict) if evict else None,
                p50_loss_pct=median(losses) if losses else None,
                mean_loss_pct=mean(losses) if losses else None,
                min_loss_pct=min(losses, default=None),
                max_loss_pct=max(losses, default=None),
                valid=len(losses),
                attempted=len(trials),
                **({"p99_loss_pct": tail} if cell.get("target", 3) >= 100 else {}),
            )
        )

if len(targets) != 1:
    raise ValueError(
        "use the same target pair count for both arms and all concurrencies"
    )
target = targets.pop()
out.mkdir(parents=True, exist_ok=True)
prefix = "fig11-1mib-"
for path, data in [
    (out / f"{prefix}summary.csv", rows),
    (out / f"{prefix}pairs.csv", all_pairs),
]:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

if len(rows) != 14 or any(row["valid"] != target for row in rows):
    raise SystemExit("incomplete matrix, see attempted pairs")
