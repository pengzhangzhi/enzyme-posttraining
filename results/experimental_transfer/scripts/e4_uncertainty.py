"""Experiment E4 -- are the available uncertainty estimates statistically reliable?

The only uncertainty handle in these artifacts is the standard deviation of
the five MultiFit folds' predictions for a variant
(``activity_std_across_folds``).  Before anything is built on it, two
questions have to be separated, and the brief insists on the distinction:

  Epistemic uncertainty       -- how unsure a model is about a variant it has
                                 never seen.
  Cross-validation variability -- how much five models fitted on five
                                 overlapping subsets disagree.

What we have is the *second*.  The five folds' test sets partition the 6387
measured variants, so each measured variant sits in the training data of four
of the five folds.  Its across-fold spread is therefore dominated by four
in-sample predictions plus one out-of-sample prediction.  **No measured
variant has a fully out-of-sample spread**, and that is a hard limitation of
the artifacts, not a modelling choice -- it is recorded per row in
``uncertainty_audit.csv`` rather than mentioned once and forgotten.

Questions answered here:

1.  Does spread correlate with prediction error?
2.  Does it stay informative after accounting for the predicted score?
    (A penalty that merely re-expresses the score is not an uncertainty
    signal.  This is tested by partial correlation and by an explicit
    fitted-on-score control.)
3.  Does the relationship survive on the subset with no training overlap with
    the reward predictor?
4.  Does calibration differ across score quantiles?

Negative controls throughout:
  shuffled      -- spread permuted across variants, destroying its pairing
                   with the error while preserving its marginal distribution
  spread_fitted -- the least-squares fit of spread on predicted score; a
                   monotone function of the score alone, so it carries no
                   information the score does not already have
  spread_resid  -- that fit's residual; the part of spread orthogonal to the
                   score
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common_e as C

PROPS = ("activity", "expression")
N_BINS = 10
N_SHUFFLE = 200
BOOT = 2000


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman correlation of x and y after linearly removing z, on ranks.

    Rank-transform all three, regress x and y on z by least squares, and
    correlate the residuals.  This answers "does spread predict error among
    variants the predictor scores equally?" without assuming the underlying
    relationships are linear in the raw units.
    """
    from scipy.stats import rankdata
    rx, ry, rz = (C.standardize(rankdata(v)) for v in (x, y, z))
    A = np.c_[np.ones_like(rz), rz]
    bx = np.linalg.lstsq(A, rx, rcond=None)[0]
    by = np.linalg.lstsq(A, ry, rcond=None)[0]
    ex, ey = rx - A @ bx, ry - A @ by
    return float(np.corrcoef(ex, ey)[0, 1])


def main() -> None:
    labels = C.load_labels()
    p0, ens = C.load_predictions()
    held = labels.index[labels.split_fold0 == "test"]

    audit_rows, rel_rows = [], []

    for prop in PROPS:
        spread_all = ens[f"{prop}_std_across_folds"]

        # Two honest pairings of (prediction, measurement), as in E1.
        cases = [
            ("fold0", C.P_HELD, held,
             p0.loc[held, prop].to_numpy(float),
             labels.loc[held, f"{prop}_measured"].to_numpy(float),
             spread_all.loc[held].to_numpy(float),
             "reward predictor on variants it never saw"),
            ("cv", C.P_MEASURED, labels.index,
             np.array([ens.loc[m, f"{prop}_fold{int(k)}"]
                       for m, k in zip(labels.index, labels.holdout_fold)], float),
             labels[f"{prop}_measured"].to_numpy(float),
             spread_all.loc[labels.index].to_numpy(float),
             "each variant scored by the one fold that held it out"),
        ]

        for src, pop, idx, pred, meas, spread, note in cases:
            n = len(pred)
            zp, zm = C.standardize(pred), C.standardize(meas)
            abs_err = np.abs(zp - zm)

            # ---- audit of what this uncertainty estimate actually is ----
            audit_rows.append(dict(
                property=prop, prediction_source=src, population=pop, n=n,
                uncertainty_estimate="activity_std_across_folds"
                if prop == "activity" else "expression_std_across_folds",
                n_folds=5,
                folds_in_sample_per_variant=4, folds_out_of_sample_per_variant=1,
                n_variants_fully_out_of_sample=0,
                is_epistemic_uncertainty=False,
                is_cross_validation_variability=True,
                prediction_independent_of_measurement=(src == "fold0" and pop == C.P_HELD)
                or (src == "cv"),
                spread_independent_of_measurement=False,
                note=note,
                limitation="spread mixes 4 in-sample with 1 out-of-sample fold; "
                           "no measured variant has a fully out-of-sample spread",
            ))

            base = dict(property=prop, prediction_source=src, population=pop, n=n)

            # ---- 1. does spread track error at all? ----
            rho, pv = C.spearman(spread, abs_err)
            lo, hi = C.boot_ci_pair(spread, abs_err,
                                    lambda a, b: C.spearman(a, b)[0],
                                    n_boot=BOOT, seed=11)
            rel_rows.append({**base, "analysis": "spread_vs_abs_error",
                             "variant": "spread", "statistic": "spearman",
                             "value": rho, "ci_lo": lo, "ci_hi": hi, "p_value": pv})

            # negative control: permute spread, keep its marginal
            rng = np.random.default_rng(99)
            sh = np.array([C.spearman(rng.permutation(spread), abs_err)[0]
                           for _ in range(N_SHUFFLE)])
            rel_rows.append({**base, "analysis": "spread_vs_abs_error",
                            "variant": "shuffled_control", "statistic": "spearman",
                             "value": float(sh.mean()), "ci_lo": float(np.quantile(sh, .025)),
                             "ci_hi": float(np.quantile(sh, .975)), "p_value": np.nan,
                             "n_shuffles": N_SHUFFLE})

            # ---- 2. does it survive conditioning on the predicted score? ----
            slope, intercept = np.polyfit(pred, spread, 1)
            fitted = intercept + slope * pred
            resid = spread - fitted
            rho_sp, _ = C.spearman(spread, pred)
            rel_rows.append({**base, "analysis": "spread_vs_score",
                             "variant": "spread", "statistic": "spearman",
                             "value": rho_sp, "ci_lo": np.nan, "ci_hi": np.nan,
                             "p_value": np.nan})
            for name, vec in (("spread_fitted_on_score", fitted),
                              ("spread_residual_of_score", resid)):
                r, p = C.spearman(vec, abs_err)
                rel_rows.append({**base, "analysis": "spread_vs_abs_error",
                                 "variant": name, "statistic": "spearman",
                                 "value": r, "ci_lo": np.nan, "ci_hi": np.nan,
                                 "p_value": p})
            pc = partial_spearman(spread, abs_err, pred)
            rel_rows.append({**base, "analysis": "spread_vs_abs_error",
                             "variant": "partial_given_score",
                             "statistic": "partial_spearman",
                             "value": pc, "ci_lo": np.nan, "ci_hi": np.nan,
                             "p_value": np.nan})

            # ---- 4. calibration by score quantile ----
            sbin = pd.qcut(pd.Series(pred).rank(method="first"), N_BINS,
                           labels=False).to_numpy()
            for b in range(N_BINS):
                m = sbin == b
                if m.sum() < 20:
                    continue
                r, p = C.spearman(spread[m], abs_err[m])
                rel_rows.append({**base, "analysis": "calibration_by_score_bin",
                                 "variant": f"score_decile_{b + 1}",
                                 "statistic": "spearman", "value": r,
                                 "ci_lo": np.nan, "ci_hi": np.nan, "p_value": p,
                                 "n_subgroup": int(m.sum()),
                                 "mean_spread": float(spread[m].mean()),
                                 "mean_abs_error": float(abs_err[m].mean())})

            # ---- spread deciles: is a high-spread variant really less reliable? ----
            ubin = pd.qcut(pd.Series(spread).rank(method="first"), N_BINS,
                           labels=False).to_numpy()
            for b in range(N_BINS):
                m = ubin == b
                if m.sum() < 20:
                    continue
                r, p = C.spearman(pred[m], meas[m])
                rel_rows.append({**base, "analysis": "accuracy_by_spread_bin",
                                 "variant": f"spread_decile_{b + 1}",
                                 "statistic": "spearman", "value": r,
                                 "ci_lo": np.nan, "ci_hi": np.nan, "p_value": p,
                                 "n_subgroup": int(m.sum()),
                                 "mean_spread": float(spread[m].mean()),
                                 "mean_abs_error": float(abs_err[m].mean())})

    rel = pd.DataFrame(rel_rows)
    C.write_table(rel, "uncertainty_reliability.csv")
    aud = pd.DataFrame(audit_rows)
    C.write_table(aud, "uncertainty_audit.csv")

    # ---- console summary ----
    print("\n== E4: is the disagreement signal real, and is it more than the score? ==")
    for (prop, src, pop), g in rel.groupby(["property", "prediction_source", "population"]):
        if prop != "activity":
            continue
        print(f"\n--- {prop} / {src} / {pop} (n={int(g.n.iloc[0])}) ---")
        e = g[g.analysis == "spread_vs_abs_error"]
        for _, r in e.iterrows():
            ci = (f"[{r.ci_lo:+.4f},{r.ci_hi:+.4f}]"
                  if np.isfinite(r.ci_lo) else " " * 19)
            print(f"  {r.variant:26s} {r.statistic:17s} {r.value:+.4f} {ci}")
        s = g[g.analysis == "spread_vs_score"]
        if not s.empty:
            print(f"  (spread vs predicted score: {s.value.iloc[0]:+.4f})")

    print("\nAccuracy within spread deciles (activity, fold0/held-out):")
    g = rel[(rel.property == "activity") & (rel.prediction_source == "fold0")
            & (rel.analysis == "accuracy_by_spread_bin")]
    for _, r in g.iterrows():
        print(f"  {r.variant:18s} n={int(r.n_subgroup):4d}  mean_spread={r.mean_spread:.3f}"
              f"  mean|err|={r.mean_abs_error:.3f}  spearman(pred,meas)={r.value:+.4f}")


if __name__ == "__main__":
    main()
