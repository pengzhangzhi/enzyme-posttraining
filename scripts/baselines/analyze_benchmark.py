#!/usr/bin/env python3
"""Phase 5 sections 5, 6, 8: analysis of the controlled benchmark.

Produces three tables:

  optimizer_comparison.csv        Experiment A: every arm, per objective
  objective_optimizer_matrix.csv  Experiment B: the 2 x 3 matrix
  statistical_summary.csv         paired tests for both

Three analysis choices worth stating, because each could be made to flatter
a method and is deliberately not:

* **Equal compute and matched drift are reported side by side.**  An arm can
  buy objective value with distributional drift, so a pure equal-step
  comparison rewards whichever arm moves furthest.  `obj_at_kl_*` interpolates
  each run's own trajectory onto a common KL axis, which removes that.

* **Every cell is scored on every downstream metric**, not only the one it
  trained on.  A method that wins its own objective and loses the others has
  not solved the discovery problem, and that has to be visible.

* **Convergence speed is measured against the `exact` arm of the same
  replicate**, so the yardstick is what was reachable on that exact landscape,
  not a cross-landscape average.

    ./env/bin/python scripts/baselines/analyze_benchmark.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "baselines"

DOWNSTREAM = {
    "obj_best_of_n": "E[best-of-10 activity]",
    "obj_hypervolume": "E[hypervolume@10]",
    "obj_mean_activity": "E[activity]",
    "obj_preference_best_of_n": "PAB@10",
}
KL_GRID = (0.5, 1.0, 2.0, 3.0)
REPL = ["landscape", "landscape_seed", "train_seed"]


def obj_at_kl(traj: pd.DataFrame) -> dict:
    """Objective value at fixed KL from the initial distribution.

    Linear interpolation along the run's own (KL, objective) path.  KL is
    monotone in practice but not guaranteed to be, so the path is restricted
    to its running-maximum KL prefix before interpolating -- otherwise a
    non-monotone excursion would make `np.interp` silently meaningless.
    """
    t = traj.sort_values("step")
    kl = t["kl_from_init"].to_numpy()
    val = t["objective_value"].to_numpy()
    keep = kl >= np.maximum.accumulate(kl) - 1e-12
    kl, val = kl[keep], val[keep]
    out = {}
    for target in KL_GRID:
        out[f"obj_at_kl_{target}"] = (
            float(np.interp(target, kl, val)) if kl.max() >= target else np.nan)
    return out


def steps_to_frac(traj: pd.DataFrame, init: float, ceiling: float,
                  frac: float = 0.9) -> float:
    """First step reaching `frac` of the replicate's reachable improvement."""
    if not np.isfinite(ceiling) or ceiling - init <= 1e-12:
        return np.nan
    thresh = init + frac * (ceiling - init)
    hit = traj.loc[traj.objective_value >= thresh, "step"]
    return float(hit.min()) if len(hit) else np.nan


def main() -> None:
    summ = pd.read_csv(OUT / "benchmark_summary.csv")
    traj = pd.read_csv(OUT / "benchmark_trajectories.csv")

    # ---- per-run drift-matched values and convergence speed -----------
    ceil = (summ[summ.arm == "exact"]
            .set_index(REPL + ["objective"])["objective_value"])
    extra = []
    for key, g in traj.groupby(["arm", "objective"] + REPL):
        arm, objective, lsc, ls, ts = key
        row = {"arm": arm, "objective": objective, "landscape": lsc,
               "landscape_seed": ls, "train_seed": ts, **obj_at_kl(g)}
        init = g.sort_values("step")["objective_value"].iloc[0]
        c = ceil.get((lsc, ls, ts, objective), np.nan)
        row["steps_to_90pct"] = steps_to_frac(g, init, c)
        row["frac_of_exact_ceiling"] = (
            (g["objective_value"].max() - init) / (c - init)
            if np.isfinite(c) and c - init > 1e-12 else np.nan)
        extra.append(row)
    summ = summ.merge(pd.DataFrame(extra),
                      on=["arm", "objective"] + REPL, how="left")
    summ.to_csv(OUT / "benchmark_summary_enriched.csv", index=False)

    # ================= Experiment A ====================================
    agg_cols = ["improvement", "objective_value", "kl_from_init",
                "entropy_nats", "grad_var_trace", "grad_cos_to_exact",
                "grad_snr", "train_time_s", "reward_evals",
                "steps_to_90pct", "frac_of_exact_ceiling",
                *[f"obj_at_kl_{k}" for k in KL_GRID],
                *DOWNSTREAM]
    agg_cols = [c for c in agg_cols if c in summ.columns]
    expA = (summ.groupby(["objective", "arm"])[agg_cols]
            .agg(["mean", "std", "count"]))
    expA.columns = ["_".join(c) for c in expA.columns]
    expA = expA.reset_index()
    expA.to_csv(OUT / "optimizer_comparison.csv", index=False)

    print("=== Experiment A: optimizer comparison (mean over 6 landscapes "
          "x 3 landscape seeds x 3 training seeds) ===")
    for obj in ("mean_activity", "best_of_n", "hypervolume"):
        print(f"\n--- objective: {obj} ---")
        s = expA[expA.objective == obj].set_index("arm")
        cols = ["improvement_mean", "kl_from_init_mean", "entropy_nats_mean",
                "frac_of_exact_ceiling_mean", "steps_to_90pct_mean",
                "grad_var_trace_mean", "grad_cos_to_exact_mean",
                "obj_at_kl_1.0_mean", "train_time_s_mean"]
        cols = [c for c in cols if c in s.columns]
        disp = s[cols].rename(columns=lambda c: c.replace("_mean", ""))
        print(disp.to_string(float_format=lambda v: f"{v:.4f}"))

    # ================= Experiment B ====================================
    B_ARMS = ["reinforce", "ours"]
    B_OBJ = ["mean_activity", "best_of_n", "hypervolume"]
    sub = summ[summ.arm.isin(B_ARMS) & summ.objective.isin(B_OBJ)].copy()

    rows = []
    for dcol, dname in DOWNSTREAM.items():
        if dcol not in sub.columns:
            continue
        for arm, obj in itertools.product(B_ARMS, B_OBJ):
            cell = sub[(sub.arm == arm) & (sub.objective == obj)][dcol]
            rows.append({"downstream_metric": dname, "downstream_column": dcol,
                         "optimizer": arm, "trained_objective": obj,
                         "mean": cell.mean(), "std": cell.std(),
                         "n": cell.count()})
    matrix = pd.DataFrame(rows)
    matrix.to_csv(OUT / "objective_optimizer_matrix.csv", index=False)

    print("\n\n=== Experiment B: objective vs optimizer (2 x 3) ===")
    for dcol, dname in DOWNSTREAM.items():
        m = matrix[matrix.downstream_column == dcol]
        if m.empty:
            continue
        piv = m.pivot(index="trained_objective", columns="optimizer",
                      values="mean").reindex(B_OBJ)
        print(f"\ndownstream metric: {dname}")
        print(piv.to_string(float_format=lambda v: f"{v:.5f}"))

    # ---- effect-size decomposition -------------------------------------
    eff = []
    for dcol, dname in DOWNSTREAM.items():
        if dcol not in sub.columns:
            continue
        piv = (sub.groupby(["arm", "objective"])[dcol].mean()
               .unstack("objective").reindex(index=B_ARMS, columns=B_OBJ))
        # Range of cell means attributable to each factor, averaged over the
        # other -- a plain, assumption-light effect size.
        obj_effect = float(piv.mean(axis=0).max() - piv.mean(axis=0).min())
        opt_effect = float(piv.mean(axis=1).max() - piv.mean(axis=1).min())
        grand = float(piv.values.mean())
        resid = piv.values - (piv.mean(axis=1).values[:, None]
                              + piv.mean(axis=0).values[None, :] - grand)
        inter = float(np.abs(resid).max())
        eff.append({"downstream_metric": dname, "downstream_column": dcol,
                    "objective_effect_range": obj_effect,
                    "optimizer_effect_range": opt_effect,
                    "max_abs_interaction": inter,
                    "objective_over_optimizer_ratio":
                        obj_effect / opt_effect if opt_effect > 0 else np.inf})
    eff_df = pd.DataFrame(eff)
    print("\n--- effect sizes (range of marginal cell means) ---")
    print(eff_df.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    # ================= paired statistics ================================
    tests = []

    def paired(a: pd.DataFrame, b: pd.DataFrame, col: str, label: str,
               family: str) -> None:
        j = a.merge(b, on=REPL, suffixes=("_a", "_b"))
        x, y = j[f"{col}_a"], j[f"{col}_b"]
        ok = x.notna() & y.notna()
        x, y = x[ok], y[ok]
        if len(x) < 3:
            return
        d = x - y
        t, p = stats.ttest_rel(x, y)
        try:
            w, pw = stats.wilcoxon(x, y)
        except ValueError:
            w, pw = np.nan, np.nan
        tests.append({
            "family": family, "comparison": label, "metric": col, "n_pairs": len(x),
            "mean_a": float(x.mean()), "mean_b": float(y.mean()),
            "mean_paired_diff": float(d.mean()),
            "sd_paired_diff": float(d.std(ddof=1)),
            "ci95_low": float(d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(len(d))),
            "ci95_high": float(d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d))),
            "cohens_dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan,
            "t_stat": float(t), "p_value_ttest": float(p),
            "wilcoxon_p": float(pw) if np.isfinite(pw) else np.nan,
            "a_wins": int((d > 0).sum()), "b_wins": int((d < 0).sum()),
        })

    # A: every stochastic arm vs `ours`, per objective, on its own objective
    for obj in ("mean_activity", "best_of_n", "hypervolume"):
        o = summ[(summ.arm == "ours") & (summ.objective == obj)]
        for arm in ("rejection", "exp_rwr", "reinforce", "grpo", "exact"):
            a = summ[(summ.arm == arm) & (summ.objective == obj)]
            paired(o, a, "objective_value", f"ours vs {arm} [{obj}]",
                   "A-optimizer")
            paired(o, a, "obj_at_kl_1.0", f"ours vs {arm} [{obj}] @KL=1",
                   "A-matched-drift")

    # B: objective effect, within each optimizer, on each downstream metric
    for arm in B_ARMS:
        for dcol, dname in DOWNSTREAM.items():
            if dcol not in summ.columns:
                continue
            for obj_a, obj_b in (("best_of_n", "mean_activity"),
                                 ("hypervolume", "mean_activity"),
                                 ("hypervolume", "best_of_n")):
                a = summ[(summ.arm == arm) & (summ.objective == obj_a)]
                b = summ[(summ.arm == arm) & (summ.objective == obj_b)]
                paired(a, b, dcol,
                       f"[{arm}] {obj_a} vs {obj_b} -> {dname}",
                       "B-objective-effect")
    # B: optimizer effect, within each objective
    for obj in B_OBJ:
        for dcol, dname in DOWNSTREAM.items():
            if dcol not in summ.columns:
                continue
            a = summ[(summ.arm == "ours") & (summ.objective == obj)]
            b = summ[(summ.arm == "reinforce") & (summ.objective == obj)]
            paired(a, b, dcol, f"[{obj}] ours vs reinforce -> {dname}",
                   "B-optimizer-effect")

    tdf = pd.DataFrame(tests)
    tdf.to_csv(OUT / "statistical_summary.csv", index=False)
    print(f"\nwrote optimizer_comparison.csv, objective_optimizer_matrix.csv, "
          f"statistical_summary.csv ({len(tdf)} paired tests)")

    (OUT / "effect_sizes.json").write_text(
        json.dumps(eff_df.to_dict(orient="records"), indent=2) + "\n")

    print("\n--- headline paired tests (Experiment B) ---")
    key = tdf[tdf.family.isin(["B-objective-effect", "B-optimizer-effect"])]
    show = key[["comparison", "n_pairs", "mean_paired_diff", "ci95_low",
                "ci95_high", "p_value_ttest", "a_wins", "b_wins"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.5f}"))


if __name__ == "__main__":
    main()
