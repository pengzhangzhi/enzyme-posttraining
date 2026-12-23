#!/usr/bin/env python3
"""Phase 4 section 7: how far does the predictor-based evaluation reach?

Every number in Experiments A and B is a predictor score.  This script asks
what that is worth, per target, and writes `predictor_validation.csv`.

Two kinds of row:

`predictor_agreement` (one per target and head)
    Spearman between the predictor and the actual experimental measurement,
    computed SEPARATELY on the fold-0 training rows and the fold-0 test rows.
    The training-row number is interpolation -- those measurements were used
    to fit the predictor -- and is reported only so the gap to the test-row
    number is visible.  The test-row number is the one that describes
    performance on observations the predictor never saw.

`generator_coverage` (one per target and method)
    Where the trained generator actually puts its probability mass: the share
    on variants that were ever measured, and the share on fold-0 test
    variants, which is the part of its output that predictor accuracy has
    been independently checked on.  The remainder is extrapolation.

No held-out measurement is used to select anything here.  This runs after the
models are trained and the checkpoints are fixed, and it reports agreement;
it never feeds back into training or checkpoint choice.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import crosseval  # noqa: E402
from dataset_audit import reproduce_splits  # noqa: E402
from run_tables import run_dirs  # noqa: E402
from targets import TARGETS  # noqa: E402

DATA_DIRS = [Path("/work/zp70/multifit_additional/data"),
             Path("/work/zp70/multifit_extracted/multifit_OXDA_RHOTO_for_fred/data")]


def find_dms(csv: str) -> Path:
    for d in DATA_DIRS:
        p = d / csv
        if p.exists():
            return p
    raise FileNotFoundError(csv)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--rewards-dir", default="results/cross_enzyme/rewards")
    ap.add_argument("--out", default="results/cross_enzyme/predictor_validation.csv")
    a = ap.parse_args()

    rows = []
    for name, t in TARGETS.items():
        dms = pd.read_csv(find_dms(t.csv))
        try:
            land = crosseval.load_landscape(name, REPO / a.rewards_dir)
        except FileNotFoundError:
            print(f"{name}: no reward table, skipped")
            continue
        pred = land.table.set_index("mutation")

        splits = reproduce_splits(len(dms))
        s = splits[a.fold]
        idx = {"train": np.asarray(s["train"]), "val": np.asarray(s["val"]),
               "test": np.asarray(s["test"])}

        measured = set(dms["mutant"]) & set(pred.index)
        test_muts = set(dms["mutant"].to_numpy()[idx["test"]]) & measured

        for k, assay in enumerate(t.assays):
            prop = t.labels[k]
            col = assay if assay in dms.columns else None
            if col is None:
                continue
            rec = {"target": name, "development_dataset": int(t.development),
                   "row_type": "predictor_agreement", "head": chr(65 + k),
                   "property": prop, "is_activity": int(k == t.activity_index)}
            for split in ("train", "test"):
                sub = dms.iloc[idx[split]]
                sub = sub[sub["mutant"].isin(pred.index)]
                y = sub[col].to_numpy(dtype=float)
                x = pred.loc[sub["mutant"], prop].to_numpy(dtype=float)
                ok = np.isfinite(x) & np.isfinite(y)
                rho = spearmanr(x[ok], y[ok]).statistic if ok.sum() > 2 else np.nan
                rec[f"spearman_fold{a.fold}_{split}"] = (
                    round(float(rho), 4) if np.isfinite(rho) else None)
                rec[f"n_{split}"] = int(ok.sum())
            tr = rec[f"spearman_fold{a.fold}_train"]
            te = rec[f"spearman_fold{a.fold}_test"]
            rec["interpolation_gap"] = (round(tr - te, 4)
                                        if tr is not None and te is not None else None)
            rows.append(rec)

        for method in ("base", "mean_activity", "best_of_n",
                       "scalarized", "hypervolume"):
            dirs = run_dirs(name, method)
            if not dirs:
                continue
            ms, ts = [], []
            for d in dirs:
                p = crosseval.load_distribution(d, land)
                mut = land.table["mutation"].to_numpy()
                pv = p.numpy() if hasattr(p, "numpy") else np.asarray(p)
                ms.append(float(pv[[m in measured for m in mut]].sum()))
                ts.append(float(pv[[m in test_muts for m in mut]].sum()))
            rows.append({
                "target": name, "development_dataset": int(t.development),
                "row_type": "generator_coverage", "head": "*",
                "property": "*", "is_activity": 0, "method": method,
                "n_seeds": len(dirs),
                "prob_mass_on_measured": round(float(np.mean(ms)), 4),
                f"prob_mass_on_fold{a.fold}_test": round(float(np.mean(ts)), 4),
                "prob_mass_extrapolated": round(1.0 - float(np.mean(ms)), 4),
            })

    df = pd.DataFrame(rows)
    out = REPO / a.out
    df.to_csv(out, index=False)

    ag = df[df["row_type"] == "predictor_agreement"]
    print("predictor agreement with experimental measurements (fold %d)" % a.fold)
    print(ag[["target", "head", "property", "is_activity",
              f"spearman_fold{a.fold}_train", f"spearman_fold{a.fold}_test",
              "interpolation_gap", "n_test"]].to_string(index=False))
    gc = df[df["row_type"] == "generator_coverage"]
    if not gc.empty:
        print("\nwhere the generators put their mass")
        print(gc[["target", "method", "n_seeds", "prob_mass_on_measured",
                  f"prob_mass_on_fold{a.fold}_test",
                  "prob_mass_extrapolated"]].to_string(index=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
