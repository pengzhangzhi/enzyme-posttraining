"""Experiment E1 -- where does the predictor fail?

Hypothesis under test: *prediction errors concentrate in the upper tail*.

Three exports:

  tables/predictor_accuracy.csv   global and tail agreement, by population
  tables/quantile_calibration.csv signed/absolute error by predicted-score bin
  tables/tail_reliability.csv     top-k selection quality at several k

Scales.  Predictions and measurements live on different, incomparable scales,
so every residual here is computed between *standardised* variables: both the
prediction and the measurement are z-scored over a fixed reference population
(the population named in the row), after which
``signed residual = z_pred - z_meas``.  A positive signed residual means the
predictor places the variant higher, relative to the population, than the
measurement does.  This is a relative-rank statement, never a claim that the
predictor overestimates an absolute activity.

Two prediction sources are reported throughout and must not be conflated:

  fold0  -- the actual training reward.  Honest only on fold-0 test (n=1278).
  cv     -- each variant scored by the one fold that held it out (n=6387).
            Honest per-variant, but it is five different models, so it is not
            the reward any generator optimised.  Supporting evidence only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common_e as C

PROPS = ("activity", "expression")
TAIL_Q = (0.50, 0.75, 0.90, 0.95, 0.99)
TOP_K = (10, 25, 50, 100, 250, 500)
N_BINS = 10
BOOT = 2000


def _sources(labels, p0, ens):
    """(name, population index, prediction series) for every honest pairing."""
    held = labels.index[labels.split_fold0 == "test"]
    out = []
    for prop in PROPS:
        # class B: the reward predictor on data it never saw
        out.append(("fold0", prop, C.P_HELD, held,
                    p0.loc[held, prop].to_numpy(float),
                    labels.loc[held, f"{prop}_measured"].to_numpy(float),
                    "pass"))
        # class A: the same predictor on data it was fitted on -- contrast
        seen = labels.index[labels.split_fold0.isin(["train", "val"])]
        out.append(("fold0", prop, C.P_SEEN, seen,
                    p0.loc[seen, prop].to_numpy(float),
                    labels.loc[seen, f"{prop}_measured"].to_numpy(float),
                    "contaminated"))
        # cross-validated held-out: each variant by its own hold-out fold
        cv = np.array([ens.loc[m, f"{prop}_fold{int(k)}"]
                       for m, k in zip(labels.index, labels.holdout_fold)],
                      dtype=float)
        out.append(("cv", prop, C.P_MEASURED, labels.index, cv,
                    labels[f"{prop}_measured"].to_numpy(float), "pass"))
        # the ensemble mean on all measured variants -- inflated, for contrast.
        # `ens[prop]` is the ensemble mean; assert that rather than trust it.
        ens_mean = ens.loc[labels.index, prop].to_numpy(float)
        fold_mean = ens.loc[labels.index, [f"{prop}_fold{k}" for k in range(5)]] \
            .to_numpy(float).mean(1)
        assert np.allclose(ens_mean, fold_mean, atol=1e-5), \
            f"{prop}: ensemble column is not the mean of the five folds"
        out.append(("ensemble", prop, C.P_MEASURED, labels.index, ens_mean,
                    labels[f"{prop}_measured"].to_numpy(float), "contaminated"))
    return out


def accuracy_table(srcs) -> pd.DataFrame:
    rows = []
    for src, prop, pop, idx, pred, meas, verdict in srcs:
        n = len(pred)
        zp, zm = C.standardize(pred), C.standardize(meas)
        resid = zp - zm
        rho, p_rho = C.spearman(pred, meas)
        tau, p_tau = C.kendall_tau(pred, meas)
        lo, hi = C.boot_ci_pair(pred, meas,
                                lambda a, b: C.spearman(a, b)[0],
                                n_boot=BOOT, seed=1)
        base = dict(prediction_source=src, property=prop, population=pop,
                    n=n, independence=verdict)
        rows.append({**base, "scope": "global", "statistic": "spearman",
                     "value": rho, "ci_lo": lo, "ci_hi": hi, "p_value": p_rho})
        rows.append({**base, "scope": "global", "statistic": "kendall_tau",
                     "value": tau, "ci_lo": np.nan, "ci_hi": np.nan, "p_value": p_tau})
        rows.append({**base, "scope": "global", "statistic": "mean_abs_std_residual",
                     "value": float(np.abs(resid).mean()),
                     "ci_lo": np.nan, "ci_hi": np.nan, "p_value": np.nan})
        rows.append({**base, "scope": "global", "statistic": "mean_signed_std_residual",
                     "value": float(resid.mean()),
                     "ci_lo": np.nan, "ci_hi": np.nan, "p_value": np.nan})

        # Upper-tail agreement.  Two conditionings, which answer different
        # questions and routinely disagree:
        #   pred_top -- among what the predictor ranks highest (what a
        #               discovery pipeline would actually screen)
        #   meas_top -- among what is genuinely best (what we wish it found)
        for q in TAIL_Q:
            for cond, key in (("pred_top", pred), ("meas_top", meas)):
                thr = np.quantile(key, q)
                m = key >= thr
                if m.sum() < 20:
                    continue
                r, pv = C.spearman(pred[m], meas[m])
                rows.append({**base, "scope": f"{cond}_q{q:g}", "statistic": "spearman",
                             "value": r, "ci_lo": np.nan, "ci_hi": np.nan,
                             "p_value": pv, "n_subgroup": int(m.sum())})
                rows.append({**base, "scope": f"{cond}_q{q:g}",
                             "statistic": "mean_signed_std_residual",
                             "value": float(resid[m].mean()), "ci_lo": np.nan,
                             "ci_hi": np.nan, "p_value": np.nan,
                             "n_subgroup": int(m.sum())})
    return pd.DataFrame(rows)


def calibration_table(srcs) -> pd.DataFrame:
    """Signed and absolute standardised error by predicted-score bin.

    Bins are equal-count quantile bins of the *prediction*, because that is
    the variable a discovery pipeline conditions on.  A monotone decline of the
    signed residual across bins is the signature of regression to the mean; a
    signed residual that is positive specifically in the top bin is the
    "optimiser's curse" -- the selected tail is exactly where the predictor is
    most optimistic.
    """
    rows = []
    for src, prop, pop, idx, pred, meas, verdict in srcs:
        zp, zm = C.standardize(pred), C.standardize(meas)
        resid = zp - zm
        ranks = pd.qcut(pd.Series(pred).rank(method="first"), N_BINS,
                        labels=False).to_numpy()
        for b in range(N_BINS):
            m = ranks == b
            if m.sum() == 0:
                continue
            lo, hi = C.boot_ci(resid[m], lambda v: float(v.mean()),
                               n_boot=BOOT, seed=2 + b)
            rows.append(dict(
                prediction_source=src, property=prop, population=pop,
                independence=verdict, bin=b + 1, n_bin=int(m.sum()),
                pred_z_mean=float(zp[m].mean()),
                meas_z_mean=float(zm[m].mean()),
                signed_std_residual=float(resid[m].mean()),
                signed_ci_lo=lo, signed_ci_hi=hi,
                abs_std_residual=float(np.abs(resid[m]).mean()),
                spearman_within_bin=C.spearman(pred[m], meas[m])[0]
                if m.sum() >= 20 else np.nan,
            ))
    return pd.DataFrame(rows)


def tail_table(srcs) -> pd.DataFrame:
    """How good is the set you would actually screen?

    For each k: take the k highest-predicted variants and ask what you got.
    `recall_at_k` is the overlap with the true top-k.  `best_measured_z` is the
    best measurement inside the selected set, and `regret_z` is how far that
    falls short of the best measurement available in the population -- the
    quantity a discovery campaign actually cares about.  `expected_random_*`
    gives the no-skill reference at the same k.
    """
    rows = []
    for src, prop, pop, idx, pred, meas, verdict in srcs:
        n = len(pred)
        zm = C.standardize(meas)
        order = np.argsort(-pred, kind="mergesort")
        true_order = np.argsort(-meas, kind="mergesort")
        best_possible = float(zm[true_order[0]])
        for k in TOP_K:
            if k >= n:
                continue
            sel = order[:k]
            true_top = set(true_order[:k].tolist())
            recall = len(set(sel.tolist()) & true_top) / k
            rows.append(dict(
                prediction_source=src, property=prop, population=pop,
                independence=verdict, k=k, n=n,
                mean_measured_z=float(zm[sel].mean()),
                best_measured_z=float(zm[sel].max()),
                regret_z=best_possible - float(zm[sel].max()),
                recall_at_k=recall,
                expected_random_recall=k / n,
                lift_over_random=recall / (k / n),
                spearman_within_topk=C.spearman(pred[sel], meas[sel])[0]
                if k >= 20 else np.nan,
            ))
    return pd.DataFrame(rows)


def main() -> None:
    labels = C.load_labels()
    p0, ens = C.load_predictions()
    srcs = _sources(labels, p0, ens)

    acc = accuracy_table(srcs)
    C.write_table(acc, "predictor_accuracy.csv")
    cal = calibration_table(srcs)
    C.write_table(cal, "quantile_calibration.csv")
    tail = tail_table(srcs)
    C.write_table(tail, "tail_reliability.csv")

    # ---- console summary of the hypothesis under test ----
    print("\n== E1: is the upper tail where prediction fails? ==")
    print("\nActivity, fold-0 predictor on its held-out test split (n=1278):")
    g = acc[(acc.prediction_source == "fold0") & (acc.property == "activity")
            & (acc.population == C.P_HELD)]
    for _, r in g[g.statistic == "spearman"].iterrows():
        extra = "" if r.scope == "global" else f"  (n={int(r.get('n_subgroup', 0))})"
        print(f"  spearman {r.scope:16s} {r.value:+.4f}{extra}")

    print("\nSigned standardised residual by predicted-activity decile (fold0/held-out):")
    cg = cal[(cal.prediction_source == "fold0") & (cal.property == "activity")
             & (cal.population == C.P_HELD)]
    for _, r in cg.iterrows():
        star = " *" if (r.signed_ci_lo > 0 or r.signed_ci_hi < 0) else ""
        print(f"  decile {int(r.bin):2d}  n={int(r.n_bin):4d}  signed={r.signed_std_residual:+.4f}"
              f"  [{r.signed_ci_lo:+.4f},{r.signed_ci_hi:+.4f}]  abs={r.abs_std_residual:.4f}{star}")

    print("\nTop-k selection quality (fold0/held-out, activity):")
    tg = tail[(tail.prediction_source == "fold0") & (tail.property == "activity")
              & (tail.population == C.P_HELD)]
    for _, r in tg.iterrows():
        print(f"  k={int(r.k):4d}  recall={r.recall_at_k:.3f} (lift {r.lift_over_random:4.1f}x)"
              f"  mean_z={r.mean_measured_z:+.3f}  best_z={r.best_measured_z:+.3f}"
              f"  regret={r.regret_z:.3f}")


if __name__ == "__main__":
    main()
