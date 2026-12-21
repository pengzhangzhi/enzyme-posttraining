#!/usr/bin/env python
"""Predictor generalization and held-out experimental evaluation (section 9.7).

Keeps predictor-based performance strictly separate from ground-truth
measurements.  Reports, for the fold used as the training reward:

1. global and per-position predictor accuracy on its **held-out test** split;
2. how much of the generated probability mass lands on mutations that have a
   measured label at all, and on held-out ones in particular (coverage);
3. metrics conditional on measured mutations, always alongside that coverage,
   and never as a substitute for the full-distribution metrics;
4. reward improvement under the training predictor compared with the other
   four folds.

Held-out labels are used here for *analysis only*.  They are never used during
post-training and never for checkpoint selection.

    python scripts/predictor_analysis.py \
        --runs results/pilot_mean_activity results/pilot_best_of_n \
        --base results/pilot_base_esm2 --fold 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def load_distribution(run: Path) -> pd.DataFrame:
    p = run / "mutation_distribution.csv"
    if not p.exists():
        raise SystemExit(f"{p} not found; run evaluate.py --export-distribution first")
    return pd.read_csv(p)


def predictor_accuracy(dist: pd.DataFrame, measured: pd.DataFrame, fold: int) -> dict:
    """Spearman of the training predictor against measurements, by split."""
    d = dist.merge(measured, on="mutation", how="inner")
    out: dict = {"n_measured_in_space": int(len(d))}
    for split in ("train", "val", "test"):
        s = d[d[f"fold{fold}_split"] == split]
        if len(s) < 10:
            continue
        out[f"{split}_n"] = int(len(s))
        for prop in ("activity", "expression"):
            rho = spearmanr(s[prop], s[f"{prop}_measured"]).correlation
            out[f"{split}_spearman_{prop}"] = float(rho)
    return out


def per_position_accuracy(dist: pd.DataFrame, measured: pd.DataFrame, fold: int,
                          min_labels: int = 5) -> pd.DataFrame:
    """Per-residue Spearman on the held-out split, where enough labels exist."""
    d = dist.merge(measured, on="mutation", how="inner")
    held = d[d[f"fold{fold}_split"] == "test"]
    rows = []
    for pos, grp in held.groupby("position"):
        if len(grp) < min_labels:
            continue
        row = {"position": int(pos), "n_labels": int(len(grp))}
        for prop in ("activity", "expression"):
            rho = spearmanr(grp[prop], grp[f"{prop}_measured"]).correlation
            row[f"spearman_{prop}"] = float(rho) if np.isfinite(rho) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_and_conditional(dist: pd.DataFrame, measured: pd.DataFrame,
                             fold: int) -> dict:
    """Probability mass on measured mutations, and conditional measured means.

    The conditional means are only interpretable next to the coverage they are
    conditioned on, so both are always returned together.
    """
    d = dist.merge(measured, on="mutation", how="left")
    p = d["prob_joint"].to_numpy()
    p = p / p.sum()
    has_label = d["activity_measured"].notna().to_numpy()
    is_held = (d[f"fold{fold}_split"] == "test").to_numpy()

    out = {
        "prob_mass_on_measured": float(p[has_label].sum()),
        "prob_mass_on_held_out": float(p[is_held].sum()),
        "prob_mass_unmeasured": float(p[~has_label].sum()),
        # full-distribution predictor metrics, for contrast
        "full_distribution_mean_predicted_activity":
            float((p * d["activity"].to_numpy()).sum()),
        "full_distribution_mean_predicted_expression":
            float((p * d["expression"].to_numpy()).sum()),
    }
    for tag, mask in (("measured", has_label), ("held_out", is_held)):
        m = p[mask]
        if m.sum() <= 0:
            continue
        w = m / m.sum()
        for prop in ("activity", "expression"):
            out[f"conditional_on_{tag}_mean_measured_{prop}"] = float(
                (w * d.loc[mask, f"{prop}_measured"].to_numpy()).sum()
            )
            out[f"conditional_on_{tag}_mean_predicted_{prop}"] = float(
                (w * d.loc[mask, prop].to_numpy()).sum()
            )
    return out


def cross_fold_rewards(dist: pd.DataFrame, data_dir: Path, folds: list[int]) -> dict:
    """Expected reward of this distribution under every available fold.

    Cross-validation folds share training data, so agreement across folds is
    **not** independent validation -- it is a consistency check only.
    """
    p = dist["prob_joint"].to_numpy()
    p = p / p.sum()
    out: dict = {}
    for f in folds:
        path = data_dir / f"predictions_fold{f}.csv"
        if not path.exists():
            continue
        other = pd.read_csv(path)[["mutation", "activity", "expression"]]
        m = dist[["mutation"]].merge(other, on="mutation", how="left")
        if m["activity"].isna().any():
            continue
        out[f"mean_activity_fold{f}"] = float((p * m["activity"].to_numpy()).sum())
        out[f"mean_expression_fold{f}"] = float((p * m["expression"].to_numpy()).sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--base", help="pretrained-baseline run directory")
    ap.add_argument("--fold", type=int, default=0, help="fold used as training reward")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--other-folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=None, help="write the report JSON here")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    measured_path = data_dir / f"measured_labels_fold{args.fold}.csv"
    if not measured_path.exists():
        raise SystemExit(f"{measured_path} not found; run scripts/prepare_rewards.py")
    measured = pd.read_csv(measured_path)

    report: dict = {
        "training_reward_fold": args.fold,
        "note": ("Predictor rewards are not measured biological fitness. "
                 "Held-out labels are used for analysis only: never for "
                 "post-training and never for checkpoint selection. "
                 "Cross-validation folds share training data, so cross-fold "
                 "agreement is a consistency check, not independent validation."),
    }

    runs = {Path(r).name: Path(r) for r in args.runs}
    if args.base:
        runs[Path(args.base).name] = Path(args.base)

    first = True
    for name, path in runs.items():
        dist = load_distribution(path)
        entry: dict = {}
        if first:
            report["predictor_accuracy"] = predictor_accuracy(dist, measured, args.fold)
            pp = per_position_accuracy(dist, measured, args.fold)
            report["per_position_accuracy_summary"] = {
                "n_positions_with_at_least_5_held_out_labels": int(len(pp)),
                "activity_spearman_median": float(pp["spearman_activity"].median()),
                "activity_spearman_q25": float(pp["spearman_activity"].quantile(0.25)),
                "activity_spearman_q75": float(pp["spearman_activity"].quantile(0.75)),
                "activity_spearman_frac_negative":
                    float((pp["spearman_activity"] < 0).mean()),
                "expression_spearman_median": float(pp["spearman_expression"].median()),
                "expression_spearman_frac_negative":
                    float((pp["spearman_expression"] < 0).mean()),
            }
            pp_path = Path(args.out).parent / f"per_position_accuracy_fold{args.fold}.csv" \
                if args.out else data_dir / f"per_position_accuracy_fold{args.fold}.csv"
            pp.to_csv(pp_path, index=False)
            report["per_position_accuracy_csv"] = str(pp_path)
            first = False

        entry.update(coverage_and_conditional(dist, measured, args.fold))
        entry.update(cross_fold_rewards(dist, data_dir, args.other_folds))
        report.setdefault("runs", {})[name] = entry

    # Reward improvement under the training fold vs the other folds.
    if args.base:
        base_name = Path(args.base).name
        b = report["runs"].get(base_name, {})
        for name, entry in report["runs"].items():
            if name == base_name:
                continue
            deltas = {}
            for f in args.other_folds:
                k = f"mean_activity_fold{f}"
                if k in entry and k in b:
                    deltas[f"delta_{k}"] = entry[k] - b[k]
                k = f"mean_expression_fold{f}"
                if k in entry and k in b:
                    deltas[f"delta_{k}"] = entry[k] - b[k]
            entry["improvement_over_base"] = deltas

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"\nwrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
