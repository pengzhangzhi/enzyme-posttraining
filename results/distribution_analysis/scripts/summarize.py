"""Print the comparisons that `findings.md` is written from.

Pure reporting: reads `../tables/` and writes nothing.  Every claim in
`findings.md` should be traceable to a line of this output.

Usage:  ./env/bin/python results/distribution_analysis/scripts/summarize.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "tables"
TARGETS = ["OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
           "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN"]
MATCHED = (42, 43, 44)
pd.set_option("display.width", 200, "display.max_columns", 60)


def agg(df, col, target, method, seeds=MATCHED):
    g = df[(df.target == target) & (df.method == method) & df.seed.isin(seeds)][col]
    return g.mean(), (g.std(ddof=1) if len(g) > 1 else 0.0), len(g)


def one(df, col, target, method):
    g = df[(df.target == target) & (df.method == method)][col]
    return float(g.iloc[0]) if len(g) else float("nan")


def rule(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def main():
    s = pd.read_csv(TABLES / "reward_summary.csv")
    b = pd.read_csv(TABLES / "budget_curves.csv")
    j = pd.read_csv(TABLES / "joint_summary.csv")
    c = pd.read_csv(TABLES / "reward_ccdf.csv")

    # ---------------------------------------------------------------- RQ1
    rule("RQ1  Best-of-N vs mean reward: is the gain a mean shift or a tail change?")
    print(f"{'target':<13}{'Dmean(N=1)':>12}{'D@N=10':>10}{'D@N=100':>10}"
          f"{'D@1000':>10}{'tail@10':>10}{'tail@100':>10}  "
          f"{'mean_sd':>9}{'bon_sd':>9}  {'BoN>mean all seeds':>19}")
    for t in TARGETS:
        row = {}
        for N in (1, 10, 100, 1000):
            mb, sb, _ = agg(b[b.N == N], "exact_expected_max_activity", t, "best_of_n")
            mm, sm, _ = agg(b[b.N == N], "exact_expected_max_activity", t, "mean_activity")
            row[N] = (mb - mm, sb, sm)
        # per-seed win check at N=10
        bb = b[(b.target == t) & (b.N == 10) & b.seed.isin(MATCHED)]
        wins = all(
            bb[(bb.method == "best_of_n") & (bb.seed == sd)]["exact_expected_max_activity"].iloc[0]
            > bb[(bb.method == "mean_activity") & (bb.seed == sd)]["exact_expected_max_activity"].iloc[0]
            for sd in MATCHED)
        print(f"{t:<13}{row[1][0]:>12.5f}{row[10][0]:>10.5f}{row[100][0]:>10.5f}"
              f"{row[1000][0]:>10.5f}{row[10][0]-row[1][0]:>10.5f}"
              f"{row[100][0]-row[1][0]:>10.5f}  {row[10][2]:>9.5f}{row[10][1]:>9.5f}"
              f"  {str(wins):>19}")
    print("\n  tail@N = D@N - Dmean : the part of the advantage NOT explained by the mean shift.")

    rule("RQ1  distribution shape: mean, sd, quantiles, entropy, concentration")
    cols = ["activity_mean", "activity_sd", "activity_q0.5", "activity_q0.9",
            "activity_q0.99", "activity_q0.999", "entropy_nats",
            "effective_support_size", "mass_top10_candidates",
            "tv_distance_from_pretrained", "mass_activity_above_pretrained_q0.99"]
    for t in TARGETS:
        print(f"\n--- {t}")
        print(f"{'method':<26}" + "".join(f"{c.replace('activity_','a_').replace('_candidates','')[:13]:>14}" for c in cols))
        for m in ("pretrained", "mean_activity", "best_of_n", "scalarized",
                  "hypervolume", "activity_ceiling", "candidate_space_uniform"):
            vals = []
            for col in cols:
                mu, _, _ = agg(s, col, t, m, MATCHED if m in
                               ("pretrained", "mean_activity", "best_of_n",
                                "scalarized", "hypervolume") else (-1,))
                vals.append(mu)
            print(f"{m:<26}" + "".join(f"{v:>14.5g}" for v in vals))

    rule("RQ1  does the Best-of-N CCDF dominate the mean-reward CCDF everywhere?")
    print(f"{'target':<13}{'frac thresholds BoN>=mean':>26}{'min(CCDF_BoN-CCDF_mean)':>26}"
          f"{'at a':>8}{'max gap':>10}{'at a':>8}")
    for t in TARGETS:
        pb = c[(c.target == t) & (c.method == "best_of_n") & c.seed.isin(MATCHED)
               & (c["property"] == "activity")].groupby("threshold")["ccdf"].mean()
        pm = c[(c.target == t) & (c.method == "mean_activity") & c.seed.isin(MATCHED)
               & (c["property"] == "activity")].groupby("threshold")["ccdf"].mean()
        d = (pb - pm)
        print(f"{t:<13}{(d >= -1e-12).mean():>26.4f}{d.min():>26.3e}"
              f"{d.idxmin():>8.2f}{d.max():>10.3e}{d.idxmax():>8.2f}")

    rule("RQ1  how much of the reachable gain did each method capture?  "
         "(E[max@10], scaled: pretrained=0, ceiling=1)")
    print(f"{'target':<13}{'pretrained':>11}{'mean':>9}{'BoN':>9}{'scalar':>9}"
          f"{'hyperv':>9}{'ceiling':>9}{'floor':>9}   {'raw ceiling E[max@10]':>21}")
    for t in TARGETS:
        b10 = b[b.N == 10]
        p0 = one(b10, "exact_expected_max_activity", t, "pretrained")
        hi = one(b10, "exact_expected_max_activity", t, "activity_ceiling")
        lo = one(b10, "exact_expected_max_activity", t, "activity_floor")
        def f(m):
            mu, _, _ = agg(b10, "exact_expected_max_activity", t, m)
            return (mu - p0) / (hi - p0)
        print(f"{t:<13}{0.0:>11.4f}{f('mean_activity'):>9.4f}{f('best_of_n'):>9.4f}"
              f"{f('scalarized'):>9.4f}{f('hypervolume'):>9.4f}{1.0:>9.4f}"
              f"{(lo-p0)/(hi-p0):>9.4f}   {hi:>21.5f}")

    # ---------------------------------------------------------------- RQ2
    rule("RQ2  Hypervolume vs scalarization: E[HV] and its decomposition")
    print(f"{'target':<13}{'D_HV(N=1)':>11}{'D@N=10':>10}{'D@N=100':>10}"
          f"{'tail@10':>10}{'tail@100':>10}{'scal_sd@10':>12}{'hv_sd@10':>10}"
          f"  {'HV>scal all seeds':>18}")
    for t in TARGETS:
        r = {}
        for N in (1, 10, 100):
            mh, sh, _ = agg(b[b.N == N], "exact_expected_hypervolume", t, "hypervolume")
            ms, ss, _ = agg(b[b.N == N], "exact_expected_hypervolume", t, "scalarized")
            r[N] = (mh - ms, sh, ss)
        bb = b[(b.target == t) & (b.N == 10) & b.seed.isin(MATCHED)]
        wins = all(
            bb[(bb.method == "hypervolume") & (bb.seed == sd)]["exact_expected_hypervolume"].iloc[0]
            > bb[(bb.method == "scalarized") & (bb.seed == sd)]["exact_expected_hypervolume"].iloc[0]
            for sd in MATCHED)
        print(f"{t:<13}{r[1][0]:>11.5f}{r[10][0]:>10.5f}{r[100][0]:>10.5f}"
              f"{r[10][0]-r[1][0]:>10.5f}{r[100][0]-r[1][0]:>10.5f}"
              f"{r[10][2]:>12.5f}{r[10][1]:>10.5f}  {str(wins):>18}")

    rule("RQ2  joint distribution: moments, correlation, coverage")
    cols = ["activity_mean", "property2_mean", "covariance", "correlation",
            "sum_axis_mean", "sum_axis_sd", "diff_axis_mean", "diff_axis_sd",
            "joint_effective_cells", "occupied_cells_mass99",
            "effective_support_size", "mass_both_above_q0.9",
            "mass_both_above_q0.99", "mass_on_pareto_front",
            "n_pareto_front_candidates"]
    for t in TARGETS:
        print(f"\n--- {t}")
        print(f"{'method':<26}" + "".join(f"{c[:13]:>15}" for c in cols))
        for m in ("pretrained", "scalarized", "hypervolume", "mean_activity",
                  "best_of_n", "candidate_space_uniform"):
            seeds = MATCHED if m != "candidate_space_uniform" else (-1,)
            vals = [agg(j, col, t, m, seeds)[0] for col in cols]
            print(f"{m:<26}" + "".join(f"{v:>15.5g}" for v in vals))

    # ----------------------------------------------- objective vs family
    rule("CROSS-CHECK  do the two 'distributional' objectives behave alike?  "
         "(E[max@10] and E[HV@10])")
    print(f"{'target':<13}{'mean':>9}{'scalar':>9}{'BoN':>9}{'hyperv':>9}"
          f"   | {'mean':>9}{'scalar':>9}{'BoN':>9}{'hyperv':>9}")
    for t in TARGETS:
        b10 = b[b.N == 10]
        em = [agg(b10, "exact_expected_max_activity", t, m)[0]
              for m in ("mean_activity", "scalarized", "best_of_n", "hypervolume")]
        hv = [agg(b10, "exact_expected_hypervolume", t, m)[0]
              for m in ("mean_activity", "scalarized", "best_of_n", "hypervolume")]
        print(f"{t:<13}" + "".join(f"{v:>9.5f}" for v in em) + "   | "
              + "".join(f"{v:>9.5f}" for v in hv))
    print("\n  left block: E[max activity @10]   right block: E[HV@10]")

    rule("SEED DEPENDENCE  per-seed E[max@10] and E[HV@10], matched seeds")
    for t in TARGETS:
        print(f"\n--- {t}")
        for m in ("mean_activity", "best_of_n", "scalarized", "hypervolume"):
            e = [b[(b.target == t) & (b.method == m) & (b.N == 10) & (b.seed == sd)]
                 ["exact_expected_max_activity"].iloc[0] for sd in MATCHED]
            h = [b[(b.target == t) & (b.method == m) & (b.N == 10) & (b.seed == sd)]
                 ["exact_expected_hypervolume"].iloc[0] for sd in MATCHED]
            print(f"  {m:<16} E[max@10]=" + " ".join(f"{v:.5f}" for v in e)
                  + f"  (spread {max(e)-min(e):.5f})   E[HV@10]="
                  + " ".join(f"{v:.5f}" for v in h) + f"  (spread {max(h)-min(h):.5f})")

    rule("OXDA hypervolume seed stability (8 seeds, 42-49)")
    g = b[(b.target == "OXDA_RHOTO") & (b.method == "hypervolume") & (b.N == 10)]
    print(g[["seed", "exact_expected_max_activity", "exact_expected_hypervolume"]]
          .sort_values("seed").to_string(index=False))
    print(f"\n  matched 42-44: E[HV@10] mean={g[g.seed.isin(MATCHED)].exact_expected_hypervolume.mean():.5f}"
          f"  all 8: mean={g.exact_expected_hypervolume.mean():.5f}"
          f" sd={g.exact_expected_hypervolume.std(ddof=1):.5f}")


if __name__ == "__main__":
    main()
