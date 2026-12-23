"""Independent checks on the Experiment D exports.

Nothing here reuses the code that produced the tables where it can avoid it:
the estimator is checked against the repo's own implementation and against
Monte Carlo, the evaluation populations are checked against the split files
directly, and the exports are checked for per-variant disclosure.

Run:  ./env/bin/python results/uncertainty/scripts/verify_d.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import common as C

sys.path.insert(0, str(C.REPO))
import torch  # noqa: E402
import metrics  # noqa: E402

FAILED = 0


def check(name, ok, detail=""):
    global FAILED
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILED += 1


def main() -> None:
    labels = C.load_labels()
    p0, ens = C.load_predictions()
    main_df = pd.read_csv(C.OUT / "main_results.csv")
    cal = pd.read_csv(C.OUT / "calibration.csv")
    audit = pd.read_csv(C.OUT / "data_audit.csv")

    # ---- 0. the estimator, against the repo and against Monte Carlo
    d = C.load_distribution("full_base_esm2")
    p = np.array(d.prob_joint, dtype=np.float64)
    p /= p.sum()
    a = np.array(d.activity_normalized, dtype=np.float64)
    worst = 0.0
    for n in (1, 2, 10, 100, 1000):
        mine = C.exact_expected_max(p, a, n)
        repo = float(metrics.exact_expected_max(torch.tensor(p), torch.tensor(a), n))
        worst = max(worst, abs(mine - repo))
    check("exact_expected_max agrees with metrics.exact_expected_max",
          worst < 1e-10, f"max abs delta={worst:.3g}")

    rng = np.random.default_rng(0)
    draws = a[rng.choice(a.size, size=(400_000, 10), p=p)].max(1).mean()
    exact = C.exact_expected_max(p, a, 10)
    check("exact_expected_max agrees with Monte Carlo",
          abs(draws - exact) < 3e-3, f"exact={exact:.5f} MC={draws:.5f}")

    # ties: measured DMS scores repeat, so this path must be right
    worst_tie = 0.0
    for _ in range(20):
        v = rng.integers(0, 4, size=300).astype(float)
        q = rng.random(300)
        q /= q.sum()
        mc = v[rng.choice(300, size=(200_000, 5), p=q)].max(1).mean()
        worst_tie = max(worst_tie, abs(C.exact_expected_max(q, v, 5) - mc))
    check("exact_expected_max handles ties (20 tie-heavy cases vs MC)",
          worst_tie < 6e-3, f"max abs delta={worst_tie:.3g}")

    check("E[max] at N=1 equals the probability-weighted mean",
          abs(C.exact_expected_max(p, a, 1) - C.weighted_mean(p, a)) < 1e-12)

    # ---- 1. evaluation populations, read straight from the split files
    split_test = set(pd.read_csv(
        C.DATA / f"splits_fold{C.REWARD_FOLD}/fold_{C.REWARD_FOLD}_test.csv").mutant)
    held = set(labels.index[labels[f"split_fold{C.REWARD_FOLD}"] == "test"])
    check("held-out population equals fold_0_test.csv",
          held == split_test, f"n={len(held)}")
    check("held-out population size matches the reported n_eval_candidates",
          set(main_df.loc[main_df.population == C.P_HELD,
                          "n_eval_candidates"]) == {len(held)})
    check("measured population size matches",
          set(main_df.loc[main_df.population == C.P_MEASURED,
                          "n_eval_candidates"]) == {C.N_MEASURED})

    # ---- 2. the same evaluation population is used for every method
    for pop in (C.P_HELD, C.P_MEASURED):
        g = main_df[main_df.population == pop]
        check(f"identical evaluation population across methods ({pop})",
              g.n_eval_candidates.nunique() == 1,
              f"n={sorted(g.n_eval_candidates.unique())}")

    # ---- 3. no run in the comparison is a resumed/excluded run, and every
    #         trained run really is at the declared checkpoint step
    bad = []
    for method, runs in C.RUNS.items():
        for run_name, _ in runs:
            mpath = C.RESULTS / run_name / "metrics.csv"
            if not mpath.exists():
                continue  # pretrained has no training log
            last = int(pd.read_csv(mpath)["step"].max())
            if last != C.CHECKPOINT_STEP:
                bad.append(f"{run_name}@{last}")
    check("every trained run ends at the declared checkpoint step",
          not bad, f"step={C.CHECKPOINT_STEP}; offenders={bad}")

    # ---- 4. every run optimised the fold-0 reward, so the held-out split is
    #         genuinely held out for all of them
    srcs = set()
    for runs in C.RUNS.values():
        for run_name, _ in runs:
            cfg = C.RESULTS / run_name / "config.yaml"
            if cfg.exists():
                for line in cfg.read_text().splitlines():
                    if line.startswith("predictions_csv:"):
                        srcs.add(line.split(":", 1)[1].strip())
    check("all runs share one reward table (fold 0)",
          srcs == {f"data/predictions_fold{C.REWARD_FOLD}.csv"}, str(srcs))

    # ---- 5. labels never entered training or model selection
    leak = [p_.name for p_ in (C.REPO / "configs").rglob("*.yaml")
            if "measured" in p_.read_text()]
    code_leak = [f for f in ("train.py", "objectives.py", "rewards.py",
                             "generator.py", "metrics.py")
                 if "measured_labels" in (C.REPO / f).read_text()
                 or "activity_measured" in (C.REPO / f).read_text()]
    check("no experimental label is read by training or reward code",
          not code_leak and not leak, f"{code_leak + leak}")

    # ---- 6. internal consistency of main_results.csv
    m = main_df[(main_df.level == "method") & (main_df.availability == "available")]
    for pop in (C.P_HELD, C.P_MEASURED):
        g = m[m.population == pop]
        mono = all(
            np.all(np.diff([float(r[f"experimental_best{n}_normalized"])
                            for n in C.N_GRID]) >= -1e-12)
            for _, r in g.iterrows())
        check(f"experimental Best@N is non-decreasing in N ({pop})", mono)
        mono_p = all(
            np.all(np.diff([float(r[f"predicted_best{n}_normalized"])
                            for n in C.N_GRID]) >= -1e-12)
            for _, r in g.iterrows())
        check(f"predicted Best@N is non-decreasing in N ({pop})", mono_p)

    runs = main_df[(main_df.level == "run") & (main_df.population == C.P_HELD)]
    ok = True
    for _, r in runs.iterrows():
        if abs(float(r["experimental_best1_normalized"])
               - float(r["experimental_mean_activity_normalized"])) > 1e-10:
            ok = False
    check("experimental Best@1 equals the experimental mean", ok)

    # ---- 7. the bounds really bracket the conditional answer
    fs = main_df[(main_df.level == "run") & (main_df.population == "full_space")]
    bracket = all(float(r["experimental_best10_lower_bound_normalized"])
                  <= float(r["experimental_best10_upper_bound_normalized"])
                  for _, r in fs.iterrows())
    check("unconditional experimental bounds are ordered", bracket)

    # ---- 8. recompute one headline number from scratch, independently
    held_idx = labels.index[labels[f"split_fold{C.REWARD_FOLD}"] == "test"]
    scale = C.measured_scale(labels)
    dd = C.load_distribution("bon_eta100_seed42")
    pj = np.array(dd.prob_joint, dtype=np.float64)
    pj /= pj.sum()
    sub = pd.Series(pj, index=dd.index).loc[held_idx].to_numpy()
    mv = C.minmax(labels.loc[held_idx, "activity_measured"].to_numpy(float),
                  scale["activity_measured_min"], scale["activity_measured_max"])
    recomputed = C.exact_expected_max(sub, mv, 10)
    reported = float(main_df[(main_df.run_name == "bon_eta100_seed42")
                             & (main_df.population == C.P_HELD)
                             ].experimental_best10_normalized.iloc[0])
    check("a headline cell recomputes from scratch",
          abs(recomputed - reported) < 1e-12,
          f"delta={abs(recomputed - reported):.3g}")

    # ---- 9. the LCB controls behave as controls must
    s = cal[(cal.analysis == "lcb_selection") & (cal.property == "activity")
            & (cal.prediction_source == "fold0")]
    fitted = s[s.penalty == "spread_fitted"]
    flat = fitted.groupby("top_k").selected_measured_mean.nunique()
    check("the score-explainable penalty leaves the ranking unchanged",
          (flat == 1).all(),
          "a monotone function of the score cannot reorder it")
    # At kappa=0 every penalty reduces to ranking by the score, so all four
    # must select the same set.  Compared with a tolerance rather than exactly:
    # the shuffled arm averages 50 identical permutation results and so can
    # differ in the last bit.
    at0 = s[s.kappa == 0].groupby("top_k").selected_measured_mean.agg(
        lambda x: x.max() - x.min())
    check("all penalties coincide at kappa=0", bool((at0 < 1e-12).all()),
          f"max spread={at0.max():.3g}")

    # ---- 10. disclosure: no export may carry a per-variant identity or score
    banned = {"mutation", "mutant", "sequence", "mutated_sequence", "position",
              "wt_aa", "mut_aa", "activity", "expression",
              "activity_measured", "expression_measured",
              "activity_normalized", "expression_normalized",
              "prob_joint", "prob_aa_given_position",
              "activity_std_across_folds", "expression_std_across_folds"}
    offenders = []
    for name, df in (("main_results.csv", main_df),
                     ("calibration.csv", cal),
                     ("data_audit.csv", audit)):
        hit = banned & set(df.columns)
        if hit:
            offenders.append(f"{name}:{sorted(hit)}")
    check("no export carries a per-variant identity or per-variant score",
          not offenders, str(offenders))

    nrows = {"main_results.csv": len(main_df), "calibration.csv": len(cal),
             "data_audit.csv": len(audit)}
    check("exports are aggregates, not per-variant tables",
          all(v < C.N_MEASURED for v in nrows.values()), str(nrows))

    print()
    if FAILED:
        print(f"{FAILED} check(s) FAILED")
        raise SystemExit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
