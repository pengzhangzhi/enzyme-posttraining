"""Experiment F3 -- does the predictor tell good outcomes from bad ones?

F2 shows fine-grained ranking is nearly absent at the top of the predicted
range.  F3 asks the complementary question: how *coarse* does a comparison have
to be before the predictor becomes reliable?

Statistic.  For two groups of variants i and j, the concordance

    AUC(i, j) = P(pred_b > pred_a) + 0.5 P(pred_b = pred_a),
                a drawn from group i, b from group j

is the probability that the predictor ranks a member of j above a member of i.
0.5 is chance; 1.0 is perfect separation.  It is computed exactly over all
n_i * n_j pairs by the Mann-Whitney identity

    AUC = (R_j - n_j (n_j + 1) / 2) / (n_i n_j)

with R_j the sum of group j's midranks in the pooled sample, which handles the
ties that repeated DMS scores produce.  No sampling.

Two conditionings, kept strictly apart because they answer different questions
and routinely disagree (the brief asks for exactly this distinction):

  experimental_quintile -- groups defined by *measured* activity.  "Given two
      variants whose true activities differ by this much, does the predictor
      order them correctly?"  This is the retrospective reliability question.
  predicted_quintile -- groups defined by *predicted* score, scored by whether
      the measured values agree.  "Given that the predictor separates two
      variants by this much, how often is it right?"  This is the question a
      screening pipeline actually faces, because it only ever sees predictions.

Uncertainty.  Pairs are not independent: each variant appears in hundreds of
them.  The CIs therefore resample *variants* with replacement within each
group (a cluster bootstrap) and recompute the AUC, never resampling pairs.

Reference.  The same correlation-matched, tail-neutral Gaussian-copula null as
F2, rank-mapped onto the measured margin.  A cell above the null is a place
where the predictor is better than its global correlation implies; below, worse.

Exports
  tables/pairwise_concordance.csv
  tables/concordance_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import common_f as C
from f2_reliability import null_draws, deciles  # noqa: F401

N_BOOT = 500
N_NULL = 200
SEED = 20261224


def auc(a: np.ndarray, b: np.ndarray) -> float:
    """P(b > a) + 0.5 P(b = a), exactly, over all |a| * |b| pairs."""
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return np.nan
    r = rankdata(np.concatenate([a, b]))
    rb = r[na:].sum()
    return float((rb - nb * (nb + 1) / 2.0) / (na * nb))


def auc_matrix(groups: list[np.ndarray]) -> np.ndarray:
    """Full k x k concordance matrix; entry [i, j] = AUC(group i, group j)."""
    k = len(groups)
    m = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(k):
            if i == j:
                # Within-group concordance has no natural ordering of the two
                # draws, so it is 0.5 by symmetry and carries no information.
                # The diagonal instead reports the within-group Spearman, which
                # is what "fine-grained ranking inside this band" means.
                m[i, j] = np.nan
            else:
                m[i, j] = auc(groups[i], groups[j])
    return m


def main() -> None:
    labels = C.load_labels()
    scale = C.measured_scale(labels)
    p0, _ = C.load_predictions()
    base = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(labels, base.index)

    rows, summary = [], []
    for pop, verdict in ((C.P_HELD, "exploratory_class_B_equals_D"),
                         (C.P_MEASURED, "contaminated_for_reward_predictor")):
        idx = pops[pop]
        pred = p0.loc[idx, "activity"].to_numpy(float)
        meas = C.minmax(labels.loc[idx, "activity_measured"].to_numpy(float),
                        scale["activity_measured_min"], scale["activity_measured_max"])
        n = len(pred)
        rho_g = C.spearman(pred, meas)[0]
        print(f"\n=== {pop} (n={n}, global Spearman {rho_g:+.4f}, {verdict}) ===")

        for cond in ("experimental_quintile", "predicted_quintile"):
            # The grouping variable, and the variable whose ordering is scored.
            key, scored = ((meas, pred) if cond == "experimental_quintile"
                           else (pred, meas))
            edges = C.region_edges(key)
            reg = C.region_of(key, edges)
            grp = [np.flatnonzero(reg == r) for r in range(C.N_REGIONS)]
            obs = auc_matrix([scored[g] for g in grp])
            within = np.array([C.spearman(key[g], scored[g])[0] for g in grp])

            # cluster bootstrap over variants
            rng = np.random.default_rng(SEED)
            boots = np.empty((N_BOOT, C.N_REGIONS, C.N_REGIONS))
            for b in range(N_BOOT):
                res = [g[rng.integers(0, len(g), len(g))] for g in grp]
                boots[b] = auc_matrix([scored[g] for g in res])

            # tail-neutral null, same grouping construction
            nulls = np.empty((N_NULL, C.N_REGIONS, C.N_REGIONS))
            for t, (x, y) in enumerate(null_draws(pred, meas, N_NULL, SEED + 1)):
                nk, ns = ((y, x) if cond == "experimental_quintile" else (x, y))
                nreg = C.region_of(nk, C.region_edges(nk))
                nulls[t] = auc_matrix([ns[nreg == r] for r in range(C.N_REGIONS)])

            for i in range(C.N_REGIONS):
                for j in range(C.N_REGIONS):
                    if i == j:
                        continue
                    bv = boots[:, i, j]
                    nv = nulls[:, i, j]
                    rows.append(dict(
                        population=pop, independence=verdict, conditioning=cond,
                        group_i=i, group_j=j,
                        group_i_label=C.REGION_LABELS[i],
                        group_j_label=C.REGION_LABELS[j],
                        separation=j - i, n_i=len(grp[i]), n_j=len(grp[j]),
                        n_pairs=int(len(grp[i]) * len(grp[j])),
                        concordance=float(obs[i, j]),
                        ci_lo=float(np.quantile(bv, 0.025)),
                        ci_hi=float(np.quantile(bv, 0.975)),
                        null_concordance=float(np.nanmean(nv)),
                        null_ci_lo=float(np.nanquantile(nv, 0.025)),
                        null_ci_hi=float(np.nanquantile(nv, 0.975)),
                        z_vs_null=float((obs[i, j] - np.nanmean(nv))
                                        / np.nanstd(nv, ddof=1)),
                        global_spearman=rho_g, n_bootstrap=N_BOOT,
                        n_null_replicates=N_NULL,
                        uncertainty_unit="variants resampled within group",
                    ))

            # ---- coarse vs fine summary ----
            up = np.array([[obs[i, j] for j in range(C.N_REGIONS)]
                           for i in range(C.N_REGIONS)])
            sep = np.subtract.outer(np.arange(C.N_REGIONS), np.arange(C.N_REGIONS)).T
            for lo_sep, name in ((1, "adjacent_quintiles"), (2, "two_or_more_apart"),
                                 (4, "extremes_bottom_vs_top")):
                m = (sep == lo_sep) if lo_sep < 4 else (sep == 4)
                if lo_sep == 2:
                    m = sep >= 2
                vals = up[m]
                bvals = boots[:, m].mean(1)
                nvals = np.nanmean(nulls[:, m], axis=1)
                summary.append(dict(
                    population=pop, independence=verdict, conditioning=cond,
                    scope=name, n_cells=int(m.sum()),
                    concordance=float(np.nanmean(vals)),
                    ci_lo=float(np.quantile(bvals, 0.025)),
                    ci_hi=float(np.quantile(bvals, 0.975)),
                    null_concordance=float(nvals.mean()),
                    z_vs_null=float((np.nanmean(vals) - nvals.mean())
                                    / nvals.std(ddof=1)),
                ))
            summary.append(dict(
                population=pop, independence=verdict, conditioning=cond,
                scope="within_quintile_spearman_mean", n_cells=C.N_REGIONS,
                concordance=float(np.nanmean(within)), ci_lo=np.nan, ci_hi=np.nan,
                null_concordance=np.nan, z_vs_null=np.nan))

            print(f"\n-- conditioning on {cond}: concordance matrix "
                  f"(row = lower group, col = higher group)")
            hdr = "       " + "".join(f"{lab:>12s}" for lab in C.REGION_LABELS)
            print(hdr)
            for i in range(C.N_REGIONS):
                line = f"  {C.REGION_LABELS[i]:>10s}"
                for j in range(C.N_REGIONS):
                    line += ("        --  " if i == j else f"{obs[i, j]:12.3f}")
                print(line)
            print("  within-group Spearman: "
                  + "  ".join(f"{v:+.3f}" for v in within))
            for s in summary[-4:]:
                if np.isnan(s["ci_lo"]):
                    print(f"  {s['scope']:34s} {s['concordance']:+.4f}")
                else:
                    print(f"  {s['scope']:34s} {s['concordance']:.4f} "
                          f"[{s['ci_lo']:.4f},{s['ci_hi']:.4f}]  null "
                          f"{s['null_concordance']:.4f}  z={s['z_vs_null']:+.2f}")

    C.write_table(pd.DataFrame(rows), "pairwise_concordance.csv")
    C.write_table(pd.DataFrame(summary), "concordance_summary.csv")


if __name__ == "__main__":
    main()
