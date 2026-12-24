"""Experiment E1b -- is the tail failure worse than the global correlation implies?

E1 shows two things in the upper tail: rank agreement collapses, and the
signed standardised residual rises monotonically to +0.78 in the top decile.
Neither is evidence of a tail-specific pathology *on its own*, because both
follow mechanically from imperfect correlation:

  * Attenuation.  For any pair with correlation rho < 1, regression to the
    mean gives E[z_pred - z_meas | z_pred] = (1 - rho) * z_pred, which is
    increasing in z_pred by construction.  A rising signed residual is
    therefore the null, not the finding.
  * Tail rank decay.  Conditioning on a high quantile of one variable
    restricts the range of both, which attenuates any correlation measured
    inside the subgroup -- again automatic.

So the honest question is not "does the tail look worse?" but "does the tail
look worse *than a well-behaved predictor with the same global correlation
would*?".  This script builds that reference.

Null model.  A Gaussian copula calibrated to the observed Spearman: draw
(X, Y) bivariate normal with Pearson correlation chosen so the population
Spearman matches the observed one, via the exact relation for the bivariate
normal, rho_s = (6/pi) * arcsin(rho_p / 2)  =>  rho_p = 2 * sin(pi * rho_s / 6).
This is a predictor whose errors are homoscedastic and tail-neutral by
construction, matched to the real one in overall ranking quality and in sample
size.  Any statistic where the observation falls outside the null's interval
is a tail effect that global correlation does NOT explain.

The null is a reference distribution, not a claim that the data are Gaussian.
Spearman, recall@k and the residual-by-decile profile are all rank statistics
or standardised, so they depend on the copula rather than the margins.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common_e as C
from e1_prediction import TAIL_Q, TOP_K, N_BINS

N_REP = 400
PROPS = ("activity", "expression")


def spearman_to_pearson(rho_s: float) -> float:
    return float(2.0 * np.sin(np.pi * rho_s / 6.0))


def _stats(pred: np.ndarray, meas: np.ndarray) -> dict:
    """Every tail statistic we compare, computed identically for real and null."""
    n = len(pred)
    zp, zm = C.standardize(pred), C.standardize(meas)
    resid = zp - zm
    out = {"spearman_global": C.spearman(pred, meas)[0]}

    for q in TAIL_Q:
        thr = np.quantile(pred, q)
        m = pred >= thr
        out[f"spearman_pred_top_q{q:g}"] = (C.spearman(pred[m], meas[m])[0]
                                            if m.sum() >= 20 else np.nan)
        out[f"signed_resid_pred_top_q{q:g}"] = float(resid[m].mean())

    order = np.argsort(-pred, kind="mergesort")
    true_order = np.argsort(-meas, kind="mergesort")
    true_rank = np.empty(n, dtype=np.int64)
    true_rank[true_order] = np.arange(n)
    for k in TOP_K:
        if k >= n:
            continue
        sel = order[:k]
        out[f"recall_at_{k}"] = float((true_rank[sel] < k).mean())
        out[f"mean_measured_z_at_{k}"] = float(zm[sel].mean())
        out[f"best_measured_z_at_{k}"] = float(zm[sel].max())

    ranks = pd.qcut(pd.Series(pred).rank(method="first"), N_BINS,
                    labels=False).to_numpy()
    for b in range(N_BINS):
        m = ranks == b
        out[f"signed_resid_decile_{b + 1}"] = float(resid[m].mean())
        out[f"abs_resid_decile_{b + 1}"] = float(np.abs(resid[m]).mean())
    return out


def main() -> None:
    labels = C.load_labels()
    p0, ens = C.load_predictions()
    held = labels.index[labels.split_fold0 == "test"]

    cases = []
    for prop in PROPS:
        cases.append(("fold0", prop, C.P_HELD,
                      p0.loc[held, prop].to_numpy(float),
                      labels.loc[held, f"{prop}_measured"].to_numpy(float)))
        cv = np.array([ens.loc[m, f"{prop}_fold{int(k)}"]
                       for m, k in zip(labels.index, labels.holdout_fold)], float)
        cases.append(("cv", prop, C.P_MEASURED, cv,
                      labels[f"{prop}_measured"].to_numpy(float)))

    rows = []
    for src, prop, pop, pred, meas in cases:
        n = len(pred)
        obs = _stats(pred, meas)
        rho_s = obs["spearman_global"]
        rho_p = spearman_to_pearson(rho_s)

        rng = np.random.default_rng(20261224)
        null = {k: np.empty(N_REP) for k in obs}
        for r in range(N_REP):
            x = rng.standard_normal(n)
            y = rho_p * x + np.sqrt(max(1 - rho_p ** 2, 0.0)) * rng.standard_normal(n)
            s = _stats(x, y)
            for k in null:
                null[k][r] = s.get(k, np.nan)

        for stat, val in obs.items():
            v = null[stat]
            v = v[~np.isnan(v)]
            if v.size == 0:
                continue
            lo, hi = float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))
            mu, sd = float(v.mean()), float(v.std(ddof=1))
            # two-sided empirical p: how often is the null at least as extreme
            p_emp = float((np.abs(v - mu) >= abs(val - mu)).mean())
            rows.append(dict(
                prediction_source=src, property=prop, population=pop, n=n,
                statistic=stat, observed=val,
                null_mean=mu, null_sd=sd, null_ci_lo=lo, null_ci_hi=hi,
                z_vs_null=(val - mu) / sd if sd > 0 else np.nan,
                p_empirical=p_emp,
                outside_null_interval=bool(val < lo or val > hi),
                matched_spearman=rho_s, null_pearson=rho_p, n_null_replicates=N_REP,
            ))

    df = pd.DataFrame(rows)
    C.write_table(df, "tail_null_reference.csv")

    print("\n== E1b: tail behaviour vs a correlation-matched tail-neutral null ==")
    for (src, prop, pop), g in df.groupby(["prediction_source", "property", "population"]):
        print(f"\n--- {src} / {prop} / {pop} (matched spearman "
              f"{g.matched_spearman.iloc[0]:.4f}) ---")
        keys = (["spearman_global"]
                + [f"spearman_pred_top_q{q:g}" for q in TAIL_Q]
                + [f"recall_at_{k}" for k in TOP_K]
                + [f"signed_resid_decile_{b}" for b in (1, 5, 10)])
        for stat in keys:
            r = g[g.statistic == stat]
            if r.empty:
                continue
            r = r.iloc[0]
            flag = "  <-- OUTSIDE NULL" if r.outside_null_interval else ""
            print(f"  {stat:28s} obs={r.observed:+.4f}  null={r.null_mean:+.4f} "
                  f"[{r.null_ci_lo:+.4f},{r.null_ci_hi:+.4f}]  z={r.z_vs_null:+6.2f}{flag}")


if __name__ == "__main__":
    main()
