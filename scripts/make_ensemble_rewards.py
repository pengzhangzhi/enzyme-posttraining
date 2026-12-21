#!/usr/bin/env python
"""Build a five-fold ensemble reward table from the per-fold prediction tables.

The collaborator's README calls the mean over all five folds "the honest
ensemble" for variants outside the dataset, and it is the single most useful
change available here: any one fold has seen ~74% of the 19L space as training
data, so a single-fold reward is partly a memorised surface.  Averaging the
folds does not remove that, but it removes the *per-fold* memorisation
advantage, since every mutation is in the held-out split of exactly one fold.

Also writes the per-fold spread (std across folds) for each mutation, which is
the only uncertainty handle available.

    python scripts/make_ensemble_rewards.py --folds 0 1 2 3 4

Then point a config at it:

    predictions_csv: data/predictions_ensemble.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rewards import RewardTable, load_wild_type, sha256_file, sha256_text  # noqa: E402

KEY = ["mutation", "position", "wt_aa", "mut_aa", "sequence"]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--wild-type-fasta", default=str(REPO / "data" / "wild_type.fasta"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    _, wild_type = load_wild_type(args.wild_type_fasta)

    base = None
    per_fold: dict[int, pd.DataFrame] = {}
    for f in args.folds:
        path = data_dir / f"predictions_fold{f}.csv"
        if not path.exists():
            raise SystemExit(
                f"{path} not found; run scripts/prepare_rewards.py --fold {f} first"
            )
        df = pd.read_csv(path)
        if base is None:
            base = df[KEY].copy()
        elif not base["mutation"].equals(df["mutation"]):
            raise SystemExit(
                f"fold {f} table has a different mutation ordering/content than "
                f"fold {args.folds[0]}; refusing to average misaligned tables"
            )
        per_fold[f] = df
        print(f"loaded fold {f}: {len(df)} rows")

    assert base is not None
    out = base
    for prop in ("activity", "expression"):
        cols = pd.DataFrame({f"{prop}_fold{f}": per_fold[f][prop] for f in args.folds})
        out[prop] = cols.mean(axis=1)
        out[f"{prop}_std_across_folds"] = cols.std(axis=1, ddof=0)
        for c in cols:
            out[c] = cols[c]

    bounds = {}
    eps = 1e-8
    for prop in ("activity", "expression"):
        lo, hi = float(out[prop].min()), float(out[prop].max())
        bounds[prop] = (lo, hi)
        out[f"{prop}_normalized"] = (out[prop] - lo) / (hi - lo + eps)

    ordered = KEY + [
        "activity", "expression", "activity_normalized", "expression_normalized",
        "activity_std_across_folds", "expression_std_across_folds",
    ] + [f"{p}_fold{f}" for p in ("activity", "expression") for f in args.folds]
    out = out[ordered]

    path = Path(args.out) if args.out else data_dir / "predictions_ensemble.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path} ({len(out)} rows)")

    table = RewardTable(path, wild_type)
    print(f"RewardTable validated: {int(table.valid.sum())} / {19 * len(wild_type)} "
          f"mutations, bounds {table.bounds.to_dict()}")

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target": "OXDA_RHOTO",
        "wild_type_sha256": sha256_text(wild_type),
        "wild_type_length": len(wild_type),
        "predictor": {
            "model": "MultiFit 2-head joint model, MEAN over cross-validation folds",
            "folds": args.folds,
            "aggregation": "arithmetic mean of the raw per-fold scores",
            "per_fold_sources": {
                str(f): str(data_dir / f"predictions_fold{f}.csv") for f in args.folds
            },
            "uncertainty": "activity_std_across_folds / expression_std_across_folds "
                           "(population std over folds) is the only uncertainty handle",
            "caveat": "The five folds share 4/5 of their training data, so the "
                      "ensemble is not an independent predictor and its spread "
                      "understates true uncertainty.",
        },
        "score_directions": {"activity": "maximize", "expression": "maximize"},
        "normalization": {
            "formula": "(score - score_min) / (score_max - score_min + 1e-8)",
            "eps": eps,
            "bounds_computed_from": "the full 19L ensemble table (fixed)",
            "activity_min": bounds["activity"][0], "activity_max": bounds["activity"][1],
            "expression_min": bounds["expression"][0],
            "expression_max": bounds["expression"][1],
        },
        "counts": {
            "n_scored": int(len(out)),
            "expected_19L": 19 * len(wild_type),
            "n_missing_or_invalid": 0,
        },
        "files": {
            "predictions_csv": str(path),
            "predictions_sha256": sha256_file(path),
        },
    }
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {meta_path}")

    print("\nagreement between folds (Spearman of each fold against the ensemble)")
    for prop in ("activity", "expression"):
        rhos = {
            f: float(out[[f"{prop}_fold{f}", prop]].corr(method="spearman").iloc[0, 1])
            for f in args.folds
        }
        print(f"  {prop:<11}" + "  ".join(f"fold{f}={r:.3f}" for f, r in rhos.items()))
        print(f"  {'':<11}mean per-mutation std across folds: "
              f"{out[f'{prop}_std_across_folds'].mean():.4f}")


if __name__ == "__main__":
    main()
