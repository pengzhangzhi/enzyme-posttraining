#!/usr/bin/env python
"""Aggregate `final_metrics.json` across runs (and across seeds) into a table.

Runs whose directory names differ only by a `_seed<NN>` suffix are grouped and
reported as `mean ± half-range` (or ± std with `--std`), so a difference between
methods can be read against the seed-to-seed spread of the same method rather
than taken at face value from a single run.

    python scripts/summarize_runs.py --runs results/full_* --markdown
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent

DEFAULT_METRICS = [
    "mean_activity",
    "mean_expression",
    "expected_max_activity_N2",
    "expected_max_activity_N10",
    "expected_max_activity_N100",
    "activity_p90",
    "activity_p99",
    "expected_hypervolume_N10",
    "exact_expected_hypervolume_N10",
    "joint_entropy_nats",
    "effective_aa_per_position",
]

SEED_RE = re.compile(r"_seed\d+$")


def group_name(name: str) -> str:
    return SEED_RE.sub("", name)


def load(run: Path) -> tuple[dict, dict]:
    f = run / "final_metrics.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} (run unfinished?)")
    d = json.loads(f.read_text())
    if "final" in d:
        return d["final"], d.get("baseline_step0", {})
    return d, {}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    ap.add_argument("--baseline", default=None,
                    help="run directory to report deltas against")
    ap.add_argument("--std", action="store_true",
                    help="report +/- std instead of +/- half-range")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    values: dict[str, dict[str, list[float]]] = {}
    n_seeds: dict[str, int] = {}
    for r in args.runs:
        path = Path(r)
        try:
            final, _ = load(path)
        except FileNotFoundError as e:
            print(f"skipping: {e}")
            continue
        g = group_name(path.name)
        n_seeds[g] = n_seeds.get(g, 0) + 1
        for m in args.metrics:
            if m in final:
                values.setdefault(g, {}).setdefault(m, []).append(float(final[m]))

    base_vals = None
    if args.baseline:
        base_final, _ = load(Path(args.baseline))
        base_vals = {m: float(base_final[m]) for m in args.metrics if m in base_final}

    rows = []
    for g, mv in values.items():
        row = {"run": g, "n_seeds": n_seeds[g]}
        for m in args.metrics:
            v = np.array(mv.get(m, []), dtype=float)
            if v.size == 0:
                row[m] = np.nan
                continue
            centre = v.mean()
            if v.size > 1:
                spread = v.std(ddof=0) if args.std else (v.max() - v.min()) / 2
                row[m] = f"{centre:.4f} ± {spread:.4f}"
            else:
                row[m] = f"{centre:.4f}"
            if base_vals and m in base_vals:
                row[f"Δ{m}"] = f"{centre - base_vals[m]:+.4f}"
        rows.append(row)

    df = pd.DataFrame(rows).set_index("run")
    # Metrics as rows reads better when there are many of them.
    out = df.T

    if args.markdown:
        text = out.to_markdown()
    else:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 50)
        text = out.to_string()
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
