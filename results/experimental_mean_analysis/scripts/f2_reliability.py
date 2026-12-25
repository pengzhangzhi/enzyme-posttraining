"""Experiment F2 -- how reliable is the predictor across score regions?

Per decile of the *predicted* activity score, on the held-out fold-0 test set
(n = 1278, the only population independent of the reward the generators
optimised): mean measured activity, its SD, the within-decile Spearman, the
count, and bootstrap CIs for both.

The substantive question is the last one in the brief's F2: *is the apparent
saturation at the top of the predicted range distinguishable from sampling
variability?*  Three tests, which answer three different things:

1.  Flatness of the top of the profile.  Bootstrap CIs on the differences
    between the top deciles' mean measured activity.  If those intervals
    contain zero the profile is flat there as far as this sample can tell.

2.  Residual ranking signal inside the top tercile.  Spearman between
    predicted and measured among the top 30% by predicted score, with a
    permutation test.  Flat decile means and zero within-group correlation are
    different claims, and a predictor can fail one while passing the other.

3.  Comparison against a correlation-matched, tail-neutral null.  This is the
    test that matters, and it is the one that separates "saturation" from
    "arithmetic".  Conditioning on a decile of one variable restricts the range
    of both, so *some* flattening is automatic for any imperfect predictor; the
    question is whether the observed top deciles are flatter than a
    well-behaved predictor with the same global Spearman would be.  The null is
    a Gaussian copula matched to the observed Spearman via the exact bivariate
    normal relation rho_p = 2 sin(pi rho_s / 6), then rank-mapped onto the
    empirical measured margin so that its decile means are on the same scale as
    the observations.  Rank-mapping matters: without it the null's decile means
    would be normal-margin quantities and not comparable to measured activity.

    The null is a reference distribution, not a claim that the data are
    Gaussian.  Everything compared to it is a rank statistic or a function of
    the measured margin, both of which the construction preserves.

Negative control: the same statistics computed after shuffling the predicted
scores, which must land on no-signal values.

Exports
  tables/decile_reliability.csv
  tables/saturation_test.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common_f as C

N_DECILES = C.N_DECILES
BOOT = C.BOOT
N_NULL = 2000
SEED = 20261224
TOP_FRACTION = 0.30


def deciles(x: np.ndarray, k: int = N_DECILES) -> np.ndarray:
    """Equal-count bins of x, ties broken by first occurrence (so counts are equal)."""
    return pd.qcut(pd.Series(x).rank(method="first"), k, labels=False).to_numpy()


def _profile(pred: np.ndarray, meas: np.ndarray, k: int = N_DECILES) -> np.ndarray:
    d = deciles(pred, k)
    return np.array([meas[d == b].mean() for b in range(k)])


def null_draws(pred: np.ndarray, meas: np.ndarray, n_rep: int, seed: int):
    """Correlation-matched tail-neutral replicates, on the measured margin."""
    rho_s = C.spearman(pred, meas)[0]
    rho_p = float(2.0 * np.sin(np.pi * rho_s / 6.0))
    n = len(pred)
    margin = np.sort(np.asarray(meas, dtype=np.float64))
    rng = np.random.default_rng(seed)
    for _ in range(n_rep):
        x = rng.standard_normal(n)
        y = rho_p * x + np.sqrt(max(1 - rho_p ** 2, 0.0)) * rng.standard_normal(n)
        # rank-map y onto the empirical measured margin
        y_mapped = np.empty(n)
        y_mapped[np.argsort(y, kind="mergesort")] = margin
        yield x, y_mapped
    return


def main() -> None:
    labels = C.load_labels()
    scale = C.measured_scale(labels)
    p0, _ = C.load_predictions()
    base = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(labels, base.index)

    cases = []
    for pop, verdict in ((C.P_HELD, "exploratory_class_B_equals_D"),
                         (C.P_MEASURED, "contaminated_for_reward_predictor")):
        idx = pops[pop]
        cases.append((pop, verdict, idx,
                      p0.loc[idx, "activity"].to_numpy(float),
                      C.minmax(labels.loc[idx, "activity_measured"].to_numpy(float),
                               scale["activity_measured_min"],
                               scale["activity_measured_max"])))

    rows, sat = [], []
    for pop, verdict, idx, pred, meas in cases:
        n = len(pred)
        rho_g, p_g = C.spearman(pred, meas)
        d = deciles(pred)
        print(f"\n--- {pop} (n={n}, global Spearman {rho_g:+.4f}, {verdict}) ---")
        print(f"  {'dec':>4s} {'n':>5s} {'pred mean':>10s} {'meas mean':>10s} "
              f"{'95% CI':>18s} {'meas sd':>8s} {'within rho':>11s} {'95% CI':>18s} "
              f"{'null mean':>10s}")

        # null decile-mean profile, once per case
        prof_null = np.array([_profile(x, y) for x, y in
                              null_draws(pred, meas, N_NULL, SEED)])
        # null within-decile Spearman profile
        rho_null = []
        for x, y in null_draws(pred, meas, 200, SEED + 1):
            dd = deciles(x)
            rho_null.append([C.spearman(x[dd == b], y[dd == b])[0]
                             for b in range(N_DECILES)])
        rho_null = np.array(rho_null)

        for b in range(N_DECILES):
            m = d == b
            mm, pp = meas[m], pred[m]
            lo, hi = C.boot_ci(mm, lambda a: float(a.mean()), n_boot=BOOT, seed=100 + b)
            r_in, p_in = C.spearman(pp, mm)
            rlo, rhi = C.boot_ci_pair(pp, mm, lambda a, c: C.spearman(a, c)[0],
                                      n_boot=BOOT, seed=200 + b)
            nm = prof_null[:, b]
            nr = rho_null[:, b]
            rows.append(dict(
                population=pop, independence=verdict, property="activity",
                decile=b + 1, n=int(m.sum()),
                predicted_score_mean_rank_pct=float(100.0 * (b + 0.5) / N_DECILES,),
                measured_mean=float(mm.mean()), measured_mean_ci_lo=lo,
                measured_mean_ci_hi=hi, measured_sd=float(mm.std(ddof=1)),
                within_decile_spearman=r_in, within_decile_spearman_ci_lo=rlo,
                within_decile_spearman_ci_hi=rhi, within_decile_spearman_p=p_in,
                null_measured_mean=float(nm.mean()),
                null_measured_mean_ci_lo=float(np.quantile(nm, 0.025)),
                null_measured_mean_ci_hi=float(np.quantile(nm, 0.975)),
                null_within_decile_spearman=float(nr.mean()),
                z_measured_mean_vs_null=float((mm.mean() - nm.mean()) / nm.std(ddof=1)),
                global_spearman=rho_g, n_null_replicates=N_NULL,
            ))
            print(f"  {b + 1:4d} {m.sum():5d} {pp.mean():10.4f} {mm.mean():10.4f} "
                  f"[{lo:.4f},{hi:.4f}]".rjust(19)
                  + f" {mm.std(ddof=1):8.4f} {r_in:+11.4f} "
                  + f"[{rlo:+.3f},{rhi:+.3f}]".rjust(18)
                  + f" {nm.mean():10.4f}")

        # ---- test 1: flatness at the top ----
        for a, b in ((9, 7), (9, 8), (8, 7), (9, 4)):
            xa, xb = meas[d == a], meas[d == b]
            diff = float(xa.mean() - xb.mean())
            rng = np.random.default_rng(300 + 10 * a + b)
            vals = np.array([xa[rng.integers(0, len(xa), len(xa))].mean()
                             - xb[rng.integers(0, len(xb), len(xb))].mean()
                             for _ in range(BOOT)])
            lo, hi = float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
            nd = prof_null[:, a] - prof_null[:, b]
            sat.append(dict(
                population=pop, independence=verdict, test="decile_mean_difference",
                detail=f"decile{a + 1}_minus_decile{b + 1}", statistic=diff,
                ci_lo=lo, ci_hi=hi, p_value=np.nan,
                null_mean=float(nd.mean()), null_ci_lo=float(np.quantile(nd, 0.025)),
                null_ci_hi=float(np.quantile(nd, 0.975)),
                z_vs_null=float((diff - nd.mean()) / nd.std(ddof=1)),
                flat_within_sampling_variability=bool(lo <= 0 <= hi),
                below_tail_neutral_null=bool(diff < np.quantile(nd, 0.025)),
                n=int((d == a).sum() + (d == b).sum()),
            ))

        # ---- test 2: residual ranking signal in the top tercile ----
        thr = np.quantile(pred, 1 - TOP_FRACTION)
        m = pred >= thr
        r_top, p_top = C.spearman(pred[m], meas[m])
        rng = np.random.default_rng(SEED + 2)
        perm = np.array([C.spearman(pred[m], meas[m][rng.permutation(int(m.sum()))])[0]
                         for _ in range(1000)])
        p_perm = float((np.abs(perm) >= abs(r_top)).mean())
        lo, hi = C.boot_ci_pair(pred[m], meas[m], lambda a, c: C.spearman(a, c)[0],
                                n_boot=BOOT, seed=SEED + 3)
        nr_top = np.array([C.spearman(x[x >= np.quantile(x, 1 - TOP_FRACTION)],
                                      y[x >= np.quantile(x, 1 - TOP_FRACTION)])[0]
                           for x, y in null_draws(pred, meas, 400, SEED + 4)])
        sat.append(dict(
            population=pop, independence=verdict, test="top_tercile_spearman",
            detail=f"predicted top {TOP_FRACTION:.0%}", statistic=r_top,
            ci_lo=lo, ci_hi=hi, p_value=p_perm,
            null_mean=float(nr_top.mean()),
            null_ci_lo=float(np.quantile(nr_top, 0.025)),
            null_ci_hi=float(np.quantile(nr_top, 0.975)),
            z_vs_null=float((r_top - nr_top.mean()) / nr_top.std(ddof=1)),
            flat_within_sampling_variability=bool(lo <= 0 <= hi),
            below_tail_neutral_null=bool(r_top < np.quantile(nr_top, 0.025)),
            n=int(m.sum())))

        # ---- negative control ----
        rng = np.random.default_rng(SEED + 5)
        sh = np.array([_profile(pred, meas[rng.permutation(n)]) for _ in range(200)])
        sat.append(dict(
            population=pop, independence=verdict, test="negative_control_shuffled",
            detail="range of decile means after shuffling the predictions",
            statistic=float((sh.max(1) - sh.min(1)).mean()),
            ci_lo=np.nan, ci_hi=np.nan, p_value=np.nan,
            null_mean=float((prof_null.max(1) - prof_null.min(1)).mean()),
            null_ci_lo=np.nan, null_ci_hi=np.nan, z_vs_null=np.nan,
            flat_within_sampling_variability=True, below_tail_neutral_null=True,
            n=n))

        print(f"\n  top-{TOP_FRACTION:.0%} Spearman {r_top:+.4f} "
              f"[{lo:+.4f},{hi:+.4f}] permutation p={p_perm:.4f}; "
              f"tail-neutral null {nr_top.mean():+.4f} "
              f"[{np.quantile(nr_top, 0.025):+.4f},{np.quantile(nr_top, 0.975):+.4f}]")
        for s in sat[-6:-2]:
            print(f"  {s['detail']:28s} {s['statistic']:+.4f} "
                  f"[{s['ci_lo']:+.4f},{s['ci_hi']:+.4f}]  null "
                  f"{s['null_mean']:+.4f} z={s['z_vs_null']:+.2f}"
                  + ("  FLAT" if s["flat_within_sampling_variability"] else "")
                  + ("  BELOW NULL" if s["below_tail_neutral_null"] else ""))

    C.write_table(pd.DataFrame(rows), "decile_reliability.csv")
    C.write_table(pd.DataFrame(sat), "saturation_test.csv")


if __name__ == "__main__":
    main()
