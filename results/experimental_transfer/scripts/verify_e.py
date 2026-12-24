"""Independent verification of every load-bearing claim in Experiment E.

Each check recomputes something from the raw artifacts and compares it against
what the exported tables say, or asserts a property that must hold if the
analysis is sound.  Checks are deliberately written to be able to FAIL.

Run:  ./env/bin/python results/experimental_transfer/scripts/verify_e.py
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

import common_e as C

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = ""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


def main() -> int:
    labels = C.load_labels()
    p0, ens = C.load_predictions()
    scale = C.measured_scale(labels)
    base = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(labels, base.index)
    held = pops[C.P_HELD]

    bt = pd.read_csv(C.TABLES / "budget_transfer.csv")
    pc = pd.read_csv(C.TABLES / "paired_changes.csv")
    acc = pd.read_csv(C.TABLES / "predictor_accuracy.csv")
    cal = pd.read_csv(C.TABLES / "quantile_calibration.csv")
    tail = pd.read_csv(C.TABLES / "tail_reliability.csv")
    nl = pd.read_csv(C.TABLES / "tail_null_reference.csv")
    ds = pd.read_csv(C.TABLES / "distribution_shift.csv")
    rel = pd.read_csv(C.TABLES / "uncertainty_reliability.csv")
    dec = pd.read_csv(C.TABLES / "error_decomposition.csv")
    ver = pd.read_csv(C.TABLES / "decomposition_verification.csv")
    sens = pd.read_csv(C.TABLES / "sensitivity_identity.csv")
    audit = pd.read_csv(C.OUT / "data_audit.csv")

    print("\n-- estimators --")
    # The hoisted MaxEstimator in e2 must agree with Experiment D's verified
    # exact_expected_max, which was itself checked against metrics.py and MC.
    sys.path.insert(0, str(C.OUT / "scripts"))
    from e2_budget import MaxEstimator
    a_meas = C.minmax(labels.loc[held, "activity_measured"].to_numpy(float),
                      scale["activity_measured_min"], scale["activity_measured_max"])
    est = MaxEstimator(a_meas)
    p, _ = C.restrict(C.load_distribution("bon_eta100_seed42"), held)
    got = est(p, C.N_GRID)
    worst = max(abs(got[n] - C.exact_expected_max(p, a_meas, n)) for n in C.N_GRID)
    check("MaxEstimator agrees with exact_expected_max", worst < 1e-12, f"{worst:.2e}")

    # E[max] at N=1 is the mean.
    d1 = abs(C.exact_expected_max(p, a_meas, 1) - C.weighted_mean(p, a_meas))
    check("E[max] at N=1 equals the weighted mean", d1 < 1e-12, f"{d1:.2e}")

    # Monotone in N, on both scales, for every row of the exported table.
    mono = True
    for (run, pop), g in bt.groupby(["run", "population"]):
        g = g.sort_values("N")
        for col in ("predicted_best_at_n", "experimental_best_at_n"):
            if (np.diff(g[col].to_numpy()) < -1e-9).any():
                mono = False
    check("Best@N is non-decreasing in N for every run and population", mono)

    print("\n-- populations --")
    split = pd.read_csv(C.DATA / "splits_fold0" / "fold_0_test.csv")
    col = "mutation" if "mutation" in split.columns else split.columns[0]
    check("held-out population equals splits_fold0/fold_0_test.csv",
          set(split[col]) == set(held), f"n={len(held)}")
    check("populations are disjoint as declared",
          len(set(pops[C.P_HELD]) & set(pops[C.P_SEEN])) == 0)
    check("held-out + seen equals all measured",
          set(pops[C.P_HELD]) | set(pops[C.P_SEEN]) == set(pops[C.P_MEASURED]))

    # Identical evaluation population across methods: every run must report
    # the same n_eval_candidates for a given population.
    ok = all(g.n_eval_candidates.nunique() == 1
             for _, g in bt.groupby("population"))
    check("identical evaluation population across all runs", ok)

    print("\n-- the headline number --")
    # Recompute the N=10 held-out transfer correlation from scratch.
    recomputed = {}
    for n in (1, 10, 100):
        g = pc[(pc.population == C.P_HELD) & (pc.N == n)]
        recomputed[n] = C.spearman(g.delta_predicted.to_numpy(float),
                                   g.delta_experimental.to_numpy(float))[0]
    check("transfer correlation decays from N=1 to N=10",
          recomputed[1] > 0.6 and abs(recomputed[10]) < 0.25,
          f"N=1 {recomputed[1]:.3f}, N=10 {recomputed[10]:.3f}")

    # Rebuild one run's delta from the raw distribution, end to end.
    run = "bon_eta100_seed42"
    d = C.load_distribution(run)
    pr, _ = C.restrict(d, held)
    pb, _ = C.restrict(base, held)
    a_pred = base.loc[held, "activity_normalized"].to_numpy(float)
    dp = C.exact_expected_max(pr, a_pred, 10) - C.exact_expected_max(pb, a_pred, 10)
    de = C.exact_expected_max(pr, a_meas, 10) - C.exact_expected_max(pb, a_meas, 10)
    row = pc[(pc.run == run) & (pc.population == C.P_HELD) & (pc.N == 10)].iloc[0]
    check("one run's exported deltas rebuild from raw artifacts",
          abs(dp - row.delta_predicted) < 1e-9 and abs(de - row.delta_experimental) < 1e-9,
          f"{abs(dp - row.delta_predicted):.2e}, {abs(de - row.delta_experimental):.2e}")

    print("\n-- scale hygiene --")
    # Predicted and experimental values must never be mixed.  The predicted
    # vector is a property of the reward table and must be identical for all
    # runs; the measured vector must come only from the label file.
    same = all(np.allclose(C.load_distribution(r)
                           .loc[held, "activity_normalized"].to_numpy(float), a_pred)
               for r in ("meanact_eta100", "bon_eta100_seed43", "hv_ref_fixed"))
    check("reward table identical across runs", same)
    check("measured vector derives only from the label file",
          np.allclose(a_meas,
                      C.minmax(labels.loc[held, "activity_measured"].to_numpy(float),
                               scale["activity_measured_min"],
                               scale["activity_measured_max"])))
    # No exported table may contain a column that differences the two scales.
    bad = [c for c in list(bt.columns) + list(pc.columns)
           if re.search(r"(pred.*minus.*exp|exp.*minus.*pred|transfer_gap)", c)]
    check("no exported column differences predicted against experimental",
          not bad, ", ".join(bad) if bad else "")

    print("\n-- saturation diagnostic --")
    n1000 = bt[(bt.population == C.P_HELD) & (bt.N == 1000)
               & (bt.run != "uniform_reference")]
    n10 = bt[(bt.population == C.P_HELD) & (bt.N == 10)
             & (bt.run != "uniform_reference")]
    check("predicted metric is flagged saturated at N=1000 but not at N=10",
          n1000.predicted_at_population_ceiling.mean() > 0.9
          and n10.predicted_at_population_ceiling.mean() < 0.1,
          f"{n1000.predicted_at_population_ceiling.mean():.3f} vs "
          f"{n10.predicted_at_population_ceiling.mean():.3f}")

    print("\n-- E1 / E1b --")
    # Tail Spearman must be computed on the stated subgroup sizes.
    g = acc[(acc.prediction_source == "fold0") & (acc.property == "activity")
            & (acc.population == C.P_HELD) & (acc.statistic == "spearman")
            & (acc.scope == "pred_top_q0.5")]
    check("top-50% subgroup has the expected size",
          int(g.n_subgroup.iloc[0]) == 639, str(int(g.n_subgroup.iloc[0])))
    # The null must reproduce the observed global Spearman by construction.
    gl = nl[nl.statistic == "spearman_global"]
    check("copula null reproduces the matched global Spearman",
          (gl.observed - gl.null_mean).abs().max() < 0.01,
          f"{(gl.observed - gl.null_mean).abs().max():.4f}")
    # The signed-residual-by-decile profile must be increasing (attenuation).
    cg = cal[(cal.prediction_source == "fold0") & (cal.property == "activity")
             & (cal.population == C.P_HELD)].sort_values("bin")
    check("signed residual increases across deciles (attenuation signature)",
          cg.signed_std_residual.iloc[-1] > cg.signed_std_residual.iloc[0])
    # Recall@k must never exceed 1 nor fall below 0.
    check("recall@k is a valid fraction",
          bool(((tail.recall_at_k >= 0) & (tail.recall_at_k <= 1)).all()))

    print("\n-- E3 trajectory --")
    check("trajectory covers 8 runs x 6 steps",
          len(ds) == 48 and ds.run.nunique() == 8 and ds.step.nunique() == 6)
    # Step 0 must be identical for every run (it is the shared pretrained law).
    z = ds[ds.step == 0]
    check("step 0 is identical across runs (shared pretrained model)",
          z.kl_from_init_nats.abs().max() < 1e-12
          and z.experimental_best_at_10_heldout.std() < 1e-12)
    # KL and TV must be non-negative and increasing with step on average.
    check("KL from init is non-negative", bool((ds.kl_from_init_nats >= -1e-12).all()))
    agg = ds.groupby("step").kl_from_init_nats.mean()
    check("mean KL from init increases with step",
          bool((np.diff(agg.to_numpy()) > 0).all()))
    # Recomputed snapshot law must match each run's published distribution.
    worst = 0.0
    for run in C.TRAJECTORY_RUNS:
        pub = C.load_distribution(run)
        cac = pd.read_csv(C.CACHE / run / "step00500.csv").set_index("mutation").sort_index()
        worst = max(worst, float(0.5 * np.abs(pub.prob_joint.to_numpy()
                                              - cac.prob_joint.to_numpy()).sum()))
    check("step-500 enumeration reproduces the published distribution",
          worst < 1e-6, f"max TV {worst:.2e}")
    # Every cached law must be a valid probability distribution.
    ok = True
    for run in C.TRAJECTORY_RUNS:
        for s in (100, 300, 500):
            v = pd.read_csv(C.CACHE / run / f"step{s:05d}.csv").prob_joint.to_numpy()
            if abs(v.sum() - 1) > 1e-6 or (v < -1e-12).any() or len(v) != C.N_CANDIDATES:
                ok = False
    check("every cached snapshot law is a valid distribution over 19L", ok)

    print("\n-- E4 uncertainty --")
    g = rel[(rel.property == "activity") & (rel.prediction_source == "fold0")
            & (rel.analysis == "spread_vs_abs_error")]
    sh = g[g.variant == "shuffled_control"].value.iloc[0]
    sp = g[g.variant == "spread"].value.iloc[0]
    check("shuffled control is near zero and spread is not",
          abs(sh) < 0.05 and sp > 0.3, f"shuffled {sh:+.4f}, spread {sp:+.4f}")
    fit = g[g.variant == "spread_fitted_on_score"].value.iloc[0]
    check("score-only control carries little error information",
          abs(fit) < 0.15, f"{fit:+.4f}")
    par = g[g.variant == "partial_given_score"].value.iloc[0]
    check("uncertainty signal survives conditioning on the score",
          par > 0.3, f"partial {par:+.4f}")
    # The audit must record that no variant has an out-of-sample spread.
    row = audit[audit.check_id == "class_C_n"]
    check("audit records class C as empty",
          int(row.value.iloc[0]) == 0 and row.verdict.iloc[0] == "fail")

    print("\n-- E5 identities --")
    g1 = ver[ver.check == "identity_1_expected_max_from_cdf"]
    check("identity 1 (J_N from the CDF) holds numerically",
          g1.abs_err_predicted.max() < 1e-3 and g1.abs_err_experimental.max() < 1e-3,
          f"{max(g1.abs_err_predicted.max(), g1.abs_err_experimental.max()):.2e}")
    g2 = ver[ver.check == "identity_2_gap_decomposition"]
    check("identity 2 (gap as a CDF integral) holds numerically",
          g2.abs_err_predicted.max() < 1e-3, f"{g2.abs_err_predicted.max():.2e}")
    check("identity 3 (sensitivity) holds to machine precision",
          sens.rel_err.max() < 1e-8 and bool(sens.sign_agrees.all()),
          f"max rel err {sens.rel_err.max():.2e}")
    # Regional contributions must sum to the total gap.
    bad = 0.0
    for (sc, me, n), g in dec.groupby(["scaling", "method", "N"]):
        bad = max(bad, abs(g.contribution.sum() - g.total_gap.iloc[0]))
    check("regional contributions sum to the total gap", bad < 1e-6, f"{bad:.2e}")
    # The gap must migrate upward with N: the top-two regions' share grows.
    sub = dec[(dec.scaling == "minmax") & (dec.method == "best_of_n")]
    share = {n: sub[(sub.N == n) & (sub.region >= 9)].contribution_share.sum()
             for n in (1, 10, 100, 1000)}
    check("upper-tail share of the gap increases with N",
          share[1] < share[10] < share[100] < share[1000],
          ", ".join(f"N={n}:{v:.3f}" for n, v in share.items()))

    print("\n-- disclosure --")
    exported = list(C.TABLES.glob("*.csv")) + [C.OUT / "data_audit.csv"]
    variant_re = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY][0-9]{1,4}[ACDEFGHIKLMNPQRSTVWY]\b")
    seq_re = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{30,}")
    hits = []
    for f in exported:
        txt = f.read_text()
        if variant_re.search(txt) or seq_re.search(txt):
            hits.append(f.name)
        hdr = txt.split("\n", 1)[0]
        if any(c in hdr for c in ("mutation", "sequence", "wt_aa", "mut_aa")):
            hits.append(f"{f.name}:column")
    check("no exported table carries a variant identity or sequence",
          not hits, ", ".join(sorted(set(hits))) if hits else "")
    nrows = {f.name: sum(1 for _ in open(f)) - 1 for f in exported}
    check("exports are aggregates, not per-candidate dumps",
          all(v < 20000 for v in nrows.values()),
          ", ".join(f"{k}:{v}" for k, v in sorted(nrows.items())))

    print("\n" + "=" * 72)
    print(f"{len(PASS)} passed, {len(FAIL)} failed")
    for f in FAIL:
        print(f"  FAILED: {f}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
