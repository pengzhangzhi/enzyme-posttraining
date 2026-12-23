#!/usr/bin/env python3
"""Write one training config per (target, method) for the cross-enzyme runs.

Hyperparameters are **transferred from the development target, not re-tuned
per evaluation target.**  Phase 2 selected eta on OXDA_RHOTO; those values are
reused unchanged everywhere here.  Re-tuning eta on each new enzyme would
make every evaluation target a development target and would make the
cross-target comparison a comparison of tuning budgets, which is the confound
Experiment 3 already found once in this project.  The cost is that no new
target is at its own optimum, and that is the honest trade: it is stated in
CROSS_ENZYME.md rather than hidden.

Everything else is held fixed across targets: 500 steps, batch 256, lr 1e-5,
N=10, M=32, seed 42, the same objectives, the same ESM2 generator.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from targets import TARGETS  # noqa: E402

# eta as selected on the development target in Phase 2.
ETA = {
    "mean_activity": 100.0,
    "best_of_n": 100.0,
    "scalarized": 100.0,
    "hypervolume": 60.0,
}
#: Experiment A compares base / mean reward / best-of-N.
#: Experiment B compares base / scalarization / hypervolume.
METHODS_A = ["mean_activity", "best_of_n"]
METHODS_B = ["scalarized", "hypervolume"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="configs/cross_enzyme")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--rewards-dir", default="results/cross_enzyme/rewards")
    a = ap.parse_args()

    out = REPO / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    written = []

    for name, t in TARGETS.items():
        if t.development:
            continue  # OXDA already has its Phase 1-3 runs; never re-run them
        act = t.labels[t.activity_index]
        sec = t.labels[t.secondary_index] if t.secondary_index is not None else None
        if sec is None:
            raise SystemExit(f"{name}: no secondary property configured")
        preds = f"{a.rewards_dir}/{name}_predictions_fold0.csv"
        fasta = f"data/cross_enzyme/{name}_wild_type.fasta"

        for method in METHODS_A + METHODS_B:
            run = f"ce_{name}_{method}"
            body = [
                f"# Cross-enzyme Phase 4: {name} ({t.enzyme}) -- {method}",
                f"# eta transferred from the OXDA development target, NOT retuned here.",
                f"# Slot 0 is {act!r} (predictor head "
                f"{chr(65 + t.activity_index)}), slot 1 is {sec!r}.",
                "_base_: ../default.yaml",
                f"run_name: {run}",
                f"objective: {method}",
                f"eta: {ETA[method]}",
                f"wild_type_fasta: {fasta}",
                f"predictions_csv: {preds}",
                f"properties: [{act}, {sec}]",
                "M: 32",
                "N: 10",
                "batch_size: 256",
                "micro_batch_size: 256",
                "learning_rate: 1.0e-05",
            ]
            if method == "hypervolume":
                body.append("reference_point: [0.0, 0.0]")
            if method == "scalarized":
                body.append("alpha: 0.5")
            p = out / f"{run}.yaml"
            p.write_text("\n".join(body) + "\n")
            written.append(p)

    for p in written:
        print(p.relative_to(REPO))
    print(f"\n{len(written)} configs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
