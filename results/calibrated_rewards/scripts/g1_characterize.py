"""G1: characterise the reward model on DEV, out-of-sample.

PROTOCOL.md confines every characterisation to DEV: the 5109 fold-1..4 test
variants, each scored by the fold that held it out.  That makes G1 a genuine
*replication* of Experiment F's reliability findings, which were computed on
the 1278 fold-0 test variants -- a disjoint population, scored by a different
model.  The estimators are imported from F rather than reimplemented so the
comparison is methodological like-for-like.

Reported per PROTOCOL.md §3 / brief §3:
  * conditional mean measured activity given predicted score (deciles)
  * conditional systematic bias, after the affine identification of §3.2
  * conditional residual variance
  * pairwise ranking accuracy across score regions
  * evidence of saturation in the top predicted scores, against the
    correlation-matched tail-neutral null of Experiment F

Outputs
-------
tables/dev_reliability.csv    per-decile conditional mean / bias / variance
tables/dev_saturation.csv     saturation contrasts vs the matched null
tables/dev_ranking.csv        pairwise AUC between measured quintiles
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common_g as C

sys.path.insert(0, str(C.REPO / "results" / "experimental_mean_analysis" / "scripts"))
import f2_reliability as F2  # noqa: E402  (null_draws, deciles)

N_DECILES = 10
N_NULL = 2000
TOP_FRACTION = 0.30


def main() -> None:
    print("G1  reward-model characterisation on DEV (out-of-sample)")
    oof = C.oof_scores()
    dev = oof[oof.role == "dev"]
    s = dev.score.to_numpy(dtype=np.float64)
    v = dev.v.to_numpy(dtype=np.float64)
    n = s.size
    assert n == C.N_DEV
    rho_all, _ = C.spearman(s, v)
    print(f"  n = {n}, global Spearman = {rho_all:+.4f}")

    # --------------------------------------------------- conditional mean
    d = F2.deciles(s, N_DECILES)
    # Affine identification: the only part of the score training can see is its
    # shape, so systematic bias is defined against the best affine rescaling.
    a, b = np.polyfit(s, v, 1)
    pred_affine = a * s + b

    rows = []
    for j in range(N_DECILES):
        m = d == j
        vj = v[m]
        lo, hi = C.boot_ci(vj, np.mean, n_boot=C.BOOT, seed=C.SEED + j)
        rho_in, _ = C.spearman(s[m], vj)
        rlo, rhi = C.boot_ci_pair(s[m], vj, lambda x, y: C.spearman(x, y)[0],
                                  n_boot=C.BOOT, seed=C.SEED + 100 + j)
        rows.append({
            "population": "dev", "decile": j + 1, "n": int(m.sum()),
            "score_mean": float(s[m].mean()),
            "measured_mean": float(vj.mean()),
            "measured_mean_lo": lo, "measured_mean_hi": hi,
            "measured_sd": float(vj.std(ddof=1)),
            "residual_variance": float(np.var(vj - pred_affine[m], ddof=1)),
            "conditional_bias": float(vj.mean() - pred_affine[m].mean()),
            "within_spearman": rho_in,
            "within_spearman_lo": rlo, "within_spearman_hi": rhi,
            "independence": "variants, exploratory_dev_out_of_sample",
        })
    rel = pd.DataFrame(rows)
    C.write_table(rel, "dev_reliability.csv")
    print("\n  decile  n     score   measured  95% CI             resid.var  bias     within rho")
    for r in rows:
        print(f"    {r['decile']:2d}  {r['n']:4d}  {r['score_mean']:+6.3f}  "
              f"{r['measured_mean']:.4f}  [{r['measured_mean_lo']:.4f},{r['measured_mean_hi']:.4f}]  "
              f"{r['residual_variance']:.5f}   {r['conditional_bias']:+.4f}  "
              f"{r['within_spearman']:+.3f} [{r['within_spearman_lo']:+.3f},{r['within_spearman_hi']:+.3f}]")

    # ------------------------------------------------------- saturation
    # Null: a Gaussian copula matched to the observed Spearman, rank-mapped
    # onto the empirical measured margin, so decile means live on the real
    # scale and the null is tail-neutral by construction.  Identical to
    # Experiment F's e1b/f2 null.
    prof_null = np.array([F2._profile(x, y, N_DECILES)
                          for x, y in F2.null_draws(s, v, N_NULL, C.SEED)])
    obs = F2._profile(s, v, N_DECILES)

    sat = []
    contrasts = [(10, 9), (10, 8), (9, 8), (10, 5)]
    for hi_d, lo_d in contrasts:
        stat = lambda idx, h=hi_d, l=lo_d: (
            v[idx][d[idx] == h - 1].mean() - v[idx][d[idx] == l - 1].mean())
        keep = np.flatnonzero((d == hi_d - 1) | (d == lo_d - 1))
        lo_ci, hi_ci = C.boot_ci(keep, stat, n_boot=C.BOOT, seed=C.SEED + 7)
        null_v = prof_null[:, hi_d - 1] - prof_null[:, lo_d - 1]
        o = obs[hi_d - 1] - obs[lo_d - 1]
        sat.append({
            "population": "dev", "contrast": f"decile{hi_d}_minus_decile{lo_d}",
            "observed": float(o), "ci_lo": lo_ci, "ci_hi": hi_ci,
            "null_mean": float(null_v.mean()), "null_sd": float(null_v.std(ddof=1)),
            "z_vs_null": float((o - null_v.mean()) / null_v.std(ddof=1)),
            "p_null_two_sided": float(2 * min((null_v <= o).mean(), (null_v >= o).mean())),
            "independence": "variants, exploratory_dev_out_of_sample",
        })

    # Residual signal inside the top tercile, against the same null.
    thr = np.quantile(s, 1 - TOP_FRACTION)
    top = s >= thr
    rho_top, _ = C.spearman(s[top], v[top])
    tlo, thi = C.boot_ci_pair(s[top], v[top], lambda x, y: C.spearman(x, y)[0],
                              n_boot=C.BOOT, seed=C.SEED + 11)
    null_top = []
    rng = np.random.default_rng(C.SEED + 23)
    perm_ge = 0
    for x, y in F2.null_draws(s, v, N_NULL, C.SEED + 31):
        t = x >= np.quantile(x, 1 - TOP_FRACTION)
        null_top.append(C.spearman(x[t], y[t])[0])
    null_top = np.asarray(null_top)
    for _ in range(N_NULL):  # permutation test of "no signal at all" in the top
        perm_ge += C.spearman(s[top], rng.permutation(v[top]))[0] >= rho_top
    sat.append({
        "population": "dev", "contrast": f"top{int(TOP_FRACTION*100)}pct_spearman",
        "observed": rho_top, "ci_lo": tlo, "ci_hi": thi,
        "null_mean": float(null_top.mean()), "null_sd": float(null_top.std(ddof=1)),
        "z_vs_null": float((rho_top - null_top.mean()) / null_top.std(ddof=1)),
        "p_null_two_sided": float((perm_ge + 1) / (N_NULL + 1)),
        "independence": "variants, exploratory_dev_out_of_sample",
    })
    C.write_table(pd.DataFrame(sat), "dev_saturation.csv")
    print("\n  saturation contrasts (observed vs correlation-matched tail-neutral null):")
    for r in sat:
        print(f"    {r['contrast']:28s} {r['observed']:+.5f} "
              f"[{r['ci_lo']:+.5f},{r['ci_hi']:+.5f}]  null {r['null_mean']:+.5f}  "
              f"z={r['z_vs_null']:+.2f}")

    # ---------------------------------------------------- ranking accuracy
    # Conditioning stated explicitly (brief F3 carried forward): rows/cols are
    # MEASURED quintiles, so the AUC answers "can the predictor tell these two
    # measured groups apart".
    # Both conditionings are reported, because they answer different
    # questions and a difference between them would mean the result is a
    # conditioning artifact.  Grouping by MEASURED quintile asks "can the
    # predictor tell these two outcome groups apart"; grouping by PREDICTED
    # quintile asks "when the predictor says these differ, do they".
    rank_rows = []
    for grouping, by in (("measured", v), ("predicted", s)):
        q_ = C.region_of(by, C.region_edges(by, 5))
        for i in range(5):
            for j in range(5):
                base = {"population": "dev", "grouping": grouping,
                        "group_i": i + 1, "group_j": j + 1,
                        "n_i": int((q_ == i).sum()), "n_j": int((q_ == j).sum()),
                        "independence": "variants, exploratory_dev_out_of_sample"}
                if i == j:
                    rho_in, _ = C.spearman(s[q_ == i], v[q_ == i])
                    rank_rows.append({**base, "auc": np.nan,
                                      "within_spearman": rho_in})
                else:
                    rank_rows.append({**base,
                                      "auc": C.auc(s[q_ == i], s[q_ == j])
                                      if grouping == "measured"
                                      else C.auc(v[q_ == i], v[q_ == j]),
                                      "within_spearman": np.nan})
    rk = pd.DataFrame(rank_rows)
    C.write_table(rk, "dev_ranking.csv")

    for grouping in ("measured", "predicted"):
        d = rk[(rk.grouping == grouping) & (rk.group_i != rk.group_j)]
        w = rk[(rk.grouping == grouping) & (rk.group_i == rk.group_j)]
        print(f"\n  grouped by {grouping.upper()} quintile: "
              f"adjacent {d[(d.group_j - d.group_i) == 1].auc.mean():.4f}, "
              f"two+ apart {d[(d.group_j - d.group_i) >= 2].auc.mean():.4f}, "
              f"extremes {float(d[(d.group_i == 1) & (d.group_j == 5)].auc.iloc[0]):.4f}, "
              f"within-group rho {w.within_spearman.mean():+.4f}")

    rk = rk[rk.grouping == "measured"]
    off = rk[rk.group_i != rk.group_j]
    adj = off[(off.group_j - off.group_i) == 1].auc.mean()
    far = off[(off.group_j - off.group_i) >= 2].auc.mean()
    ext = float(off[(off.group_i == 1) & (off.group_j == 5)].auc.iloc[0])
    win = rk[rk.group_i == rk.group_j].within_spearman.mean()
    print(f"\n  ranking accuracy, grouped by MEASURED quintile:")
    print(f"    adjacent quintiles          AUC = {adj:.4f}")
    print(f"    two or more apart           AUC = {far:.4f}")
    print(f"    bottom vs top               AUC = {ext:.4f}")
    print(f"    mean within-quintile rho          {win:+.4f}  (global {rho_all:+.4f})")

    print("\nG1 done.")


if __name__ == "__main__":
    main()
