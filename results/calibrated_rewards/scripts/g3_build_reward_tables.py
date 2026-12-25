"""G3: write one calibrated fold-0 reward table per representation.

Each output is a drop-in replacement for `data/predictions_fold0.csv`: same
schema, same 6916 rows, same `expression` column, with `activity` replaced by
the DEV-fitted calibration map applied to the fold-0 predicted score.  No
change to `train.py` is needed -- `RewardTable` recomputes its min-max bounds
from whatever table it is handed -- so the post-training runs differ from the
existing `meanact_eta100` triple in exactly one config field.

The outputs land in `data/predictions_calibrated_<method>.csv`, which the
repository `.gitignore` already excludes as predictor output.  They are
transformed proprietary predictor scores and must never be committed.

The maps are fit on DEV only (fold-1..4 test, out-of-fold predictions) and are
applied here to fold-0 scores over the *whole* candidate table.  That transfer
is exact only where the fold-0 predictor is itself out-of-sample, i.e. on the
1278 EVAL variants; on the remaining 5638 candidates the fold-0 score is
optimistic, so the calibrated value there is optimistic too.  This is an
irreducible property of calibrating a reward that must be defined everywhere,
and is recorded as a limitation rather than worked around.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common_g as C


def main() -> None:
    print("G3  building calibrated reward tables")
    oof = C.oof_scores()
    dev = oof[oof.role == "dev"]
    cal = C.fit_calibrators(dev.score.to_numpy(np.float64), dev.v.to_numpy(np.float64))

    src = pd.read_csv(C.DATA / "predictions_fold0.csv")
    assert len(src) == C.N_CANDIDATES
    # `load_predictions` sorts by mutation; the on-disk table is in table
    # order.  Realign explicitly rather than relying on either.
    es = C.eval_fold_scores()
    assert set(es.index) == set(src["mutation"]) and len(es) == len(src)
    s = es["score"].reindex(src["mutation"]).to_numpy(np.float64)
    assert np.isfinite(s).all()

    src_meta = json.loads((C.DATA / "predictions_fold0.meta.json").read_text())
    rows = []
    for name in C.METHODS_POST:
        r = C.apply_calibrator(cal[name], s)
        assert np.isfinite(r).all(), name
        out = src.copy()
        out["activity"] = r
        lo, hi = float(r.min()), float(r.max())
        out["activity_normalized"] = (r - lo) / (hi - lo + 1e-8)
        path = C.DATA / f"predictions_calibrated_{name}.csv"
        out.to_csv(path, index=False)

        # Monotone maps never *invert* a pair, but `binned` and `isotonic` do
        # create ties, which pulls Spearman below 1 without reordering
        # anything.  So test non-inversion directly: sorted by score, the
        # reward must be non-decreasing.
        order = np.argsort(s, kind="mergesort")
        inversions = int((np.diff(r[order]) < -1e-12).sum())
        rho, _ = C.spearman(r, s)
        meta = {
            "created_by": "results/calibrated_rewards/scripts/g3_build_reward_tables.py",
            "experiment": "G",
            "derived_from": "data/predictions_fold0.csv",
            "derived_from_sha256": C.sha256_file(C.DATA / "predictions_fold0.csv"),
            "calibration": {
                "method": name,
                "fit_population": "DEV = fold-1..4 test sets, out-of-fold predictions",
                "n_fit": int(len(dev)),
                "score_scale": ("predicted activity standardised within its own "
                                "fold's 6916-row candidate table"),
                "spec": cal[name],
            },
            "predictor": src_meta.get("predictor"),
            "normalization": {
                "formula": "(score - score_min) / (score_max - score_min + 1e-8)",
                "note": ("bounds are recomputed by RewardTable from this table; "
                         "any positive affine map of `activity` is a training no-op"),
            },
            "warning": ("transformed proprietary predictor output; gitignored, "
                        "never to be committed"),
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")

        rows.append({
            "method": name, "label": C.METHOD_LABELS[name],
            "n_rows": len(out), "n_distinct_reward_levels": int(np.unique(r).size),
            "spearman_vs_original_score": rho,
            "rank_inversions_vs_original": inversions,
            "reward_min": lo, "reward_max": hi,
            "table_sha256": C.sha256_file(path),
            "path": str(path.relative_to(C.REPO)),
            "gitignored": True,
        })
        print(f"  {C.METHOD_LABELS[name]:22s} levels={np.unique(r).size:5d} "
              f"rho_vs_score={rho:+.6f} inversions={inversions}  -> {path.name}")

    tab = pd.DataFrame(rows)
    # Do not export the proprietary reward range; only the structural facts.
    C.write_table(
        tab.drop(columns=["reward_min", "reward_max", "path"])
           .assign(independence="one row per reward representation; "
                                "all derived from the same DEV fit"),
        "reward_tables.csv")

    assert (tab.rank_inversions_vs_original == 0).all(), \
        "a calibration map inverted the candidate ranking"
    print("\n  no map inverts a single candidate pair: calibration changes only "
          "spacing (and, for the coarse maps, resolution).")
    print("  Spearman < 1 for `binned`/`isotonic`/`binary` is ties, not reordering.")
    print("G3 done.")


if __name__ == "__main__":
    main()
