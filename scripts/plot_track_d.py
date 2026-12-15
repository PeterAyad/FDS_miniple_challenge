#!/usr/bin/env python3
"""Plot candidate vs baseline validation CE against consumed tokens and mark data boundaries.

Also emits a CSV with the underlying plotted points.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

def _import_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _load_metrics(path: Path):
    records = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _validation_points(records):
    pts = []
    for r in records:
        if r.get("event") == "validation" and r.get("full_vocabulary"):
            pts.append({"tokens": int(r["tokens"]), "loss": float(r["loss"]), "step": int(r.get("step", 0))})
    return pts


def _boundaries(records):
    start = next((r for r in records if r.get("event") == "start"), {})
    sched = start.get("schedule", {})
    name = sched.get("data_schedule", "baseline")
    b = []
    if name in ("l3_early_l2_cooldown", "l3_early_600m_l2_cooldown"):
        w = sched.get("data_mix_boundary_step") or sched.get("l3_window_start_step")
        if w:
            b.append((int(w) * int(sched.get("tokens_per_step", 0)), f"candidate W={w}"))
        wend = sched.get("l3_window_end_step")
        if wend:
            b.append((int(wend) * int(sched.get("tokens_per_step", 0)), f"candidate window end={wend}"))
        b.append((int(sched.get("stage1_scheduled_tokens", 0)), "candidate cooldown/pure-L2"))
    else:
        b.append((int(sched.get("mix_start_scheduled_tokens", 0)), "candidate data mix"))
        b.append((int(sched.get("stage1_scheduled_tokens", 0)), "candidate cooldown"))
    return name, b, sched


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True, help="candidate metrics.jsonl")
    p.add_argument("--baseline", type=Path, required=True, help="baseline metrics.jsonl")
    p.add_argument("--out", type=Path, required=True, help="output PNG path")
    p.add_argument("--csv", type=Path, required=True, help="output CSV path")
    args = p.parse_args()

    cand_records = _load_metrics(args.candidate)
    base_records = _load_metrics(args.baseline)
    cand = _validation_points(cand_records)
    base = _validation_points(base_records)
    if not cand:
        raise SystemExit(f"no validation points found in {args.candidate}")
    if not base:
        raise SystemExit(f"no validation points found in {args.baseline}")

    cand_name, cand_boundaries, cand_sched = _boundaries(cand_records)
    base_name, base_boundaries, base_sched = _boundaries(base_records)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)

    with args.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["series", "step", "tokens", "val_ce"])
        w.writeheader()
        for row in base:
            w.writerow({"series": f"baseline({base_name})", "step": row["step"], "tokens": row["tokens"], "val_ce": row["loss"]})
        for row in cand:
            w.writerow({"series": f"candidate({cand_name})", "step": row["step"], "tokens": row["tokens"], "val_ce": row["loss"]})

    plt = _import_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.plot([r["tokens"] / 1e9 for r in base], [r["loss"] for r in base], marker="o", linewidth=1, label=f"baseline ({base_name})")
    ax.plot([r["tokens"] / 1e9 for r in cand], [r["loss"] for r in cand], marker="o", linewidth=1, label=f"candidate ({cand_name})")

    ymax = max([r["loss"] for r in base + cand])
    ymin = min([r["loss"] for r in base + cand])
    for x, label in cand_boundaries:
        if x > 0:
            ax.axvline(x / 1e9, color="tab:orange", linestyle="--", alpha=0.7)
            ax.text(x / 1e9, ymax, label, rotation=90, va="top", ha="right", fontsize=7, color="tab:orange")
    for x, label in base_boundaries:
        if x > 0:
            ax.axvline(x / 1e9, color="tab:blue", linestyle=":", alpha=0.5)
            ax.text(x / 1e9, ymin, label, rotation=90, va="bottom", ha="left", fontsize=7, color="tab:blue")

    ax.set_title("Track D: fixed validation CE vs consumed tokens")
    ax.set_xlabel("Consumed tokens (billions)")
    ax.set_ylabel("Full-vocabulary validation CE (nats)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    print(f"wrote {args.out}")
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
