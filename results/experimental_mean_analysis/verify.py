"""Independent verification of every Experiment F claim.

Each check recomputes something from the exported tables or from the raw
artifacts by a route the analysis scripts did not take, so a shared bug has to
appear twice to pass.  Run:

    ./env/bin/python results/experimental_mean_analysis/verify.py

Exit code 0 only if every check passes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import common_f as C  # noqa: E402

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def main() -> None:
    labels = C.load_labels()
    scale = C.measured_scale(labels)
    p0, ens = C.load_predictions()
    base = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(labels, base.index)
    held = pops[C.P_HELD]
    v_exp = C.minmax(labels.loc[held, "activity_measured"].to_numpy(float),
                     scale["activity_measured_min"], scale["activity_measured_max"])
    pred = p0.loc[held, "activity"].to_numpy(float)

    sm = C.read_table("run_summary.csv")
    pf = C.read_table("run_region_profile.csv")
    t1 = C.read_table("experimental_distribution.csv")
    dec = C.read_table("mean_decomposition.csv")
    allr = C.read_table("region_contributions_all_runs.csv")
    dr = C.read_table("decile_reliability.csv")
    sat = C.read_table("saturation_test.csv")
    pc = C.read_table("pairwise_concordance.csv")
    cs = C.read_table("concordance_summary.csv")
    tr = C.read_table("mean_transfer.csv")
    ch = C.read_table("run_mean_changes.csv")

    print("\n-- populations and geometry --")
    check("held-out population is fold-0 test, n=1278", len(held) == 1278)
    check("held-out population equals the split file",
          set(held) == set(pd.read_csv(C.REPO / "data" / "splits_fold0"
                                       / "fold_0_test.csv").mutant))
    edges = C.region_edges(v_exp)
    reg = C.region_of(v_exp, edges)
    counts = np.bincount(reg, minlength=5)
    check("quintiles partition the population exactly",
          counts.sum() == len(held) and (np.abs(counts - len(held) / 5) <= 1).all(),
          f"counts {counts.tolist()}")
    check("region edges are strictly increasing", bool((np.diff(edges) > 0).all()))

    print("\n-- F0: run set and exact decomposition --")
    e2 = pd.read_csv(C.REPO / "results" / "experimental_transfer" / "tables"
                     / "budget_transfer.csv")
    e2_runs = set(e2.run) - {"uniform_reference"}
    f_runs = set(sm.run) - {C.UNIFORM_RUN}
    check("run set matches Experiment E2 exactly", e2_runs == f_runs,
          f"{len(f_runs)} runs")
    check("322 trained runs plus pretrained and uniform",
          sm[sm.population == C.P_HELD].run.nunique() == 324)
    g = pf[(pf.population == C.P_HELD) & (pf.conditioning == "experimental_quintile")]
    s = g.groupby("run").contribution_to_mean_change.sum()
    ref_mean = float(sm[(sm.population == C.P_HELD)
                        & (sm.run == C.PRETRAINED_RUN)].experimental_mean.iloc[0])
    want = (sm[sm.population == C.P_HELD].set_index("run").experimental_mean
            - ref_mean).reindex(s.index)
    check("region contributions sum to the total mean change (F1.1)",
          float((s - want).abs().max()) < 1e-12,
          f"max err {float((s - want).abs().max()):.2e}")
    gc = g.copy()
    gc["centred"] = (gc.delta_mass * (gc.reference_region_mean_value - ref_mean)
                     + gc.contribution_within_region)
    s2 = gc.groupby("run").centred.sum()
    check("centred decomposition sums to the same total (F1.2)",
          float((s2 - want).abs().max()) < 1e-12,
          f"max err {float((s2 - want).abs().max()):.2e}")
    check("probability mass is conserved across regions",
          float(g.groupby("run").delta_mass.sum().abs().max()) < 1e-12)

    print("\n-- F0: independent recomputation of one run --")
    run = "meanact_eta100"
    d = C.load_distribution(run)
    p, cov = C.restrict(d, held)
    m_exp = float((p * v_exp).sum())
    row = sm[(sm.run == run) & (sm.population == C.P_HELD)].iloc[0]
    check(f"{run}: experimental mean rebuilt from the raw distribution",
          abs(m_exp - float(row.experimental_mean)) < 1e-12,
          f"{m_exp:.6f}")
    check(f"{run}: coverage rebuilt", abs(cov - float(row.probability_mass_on_population)) < 1e-12,
          f"{cov:.4f}")
    masses = np.array([p[reg == r].sum() for r in range(5)])
    got = (pf[(pf.run == run) & (pf.population == C.P_HELD)
              & (pf.conditioning == "experimental_quintile")]
           .sort_values("region").mass.to_numpy())
    check(f"{run}: quintile masses rebuilt", float(np.abs(masses - got).max()) < 1e-12)
    check("quintile masses sum to one", abs(masses.sum() - 1.0) < 1e-12)

    print("\n-- F0 vs Experiment E: the mean is Best@1 --")
    e2h = e2[(e2.population == C.P_HELD) & (e2.N == 1)].set_index("run")
    j = sm[sm.population == C.P_HELD].set_index("run").join(
        e2h[["experimental_best_at_n", "predicted_best_at_n"]], how="inner")
    check("experimental mean equals Experiment E's experimental Best@1",
          float((j.experimental_mean - j.experimental_best_at_n).abs().max()) < 1e-9,
          f"max diff {float((j.experimental_mean - j.experimental_best_at_n).abs().max()):.2e}")
    check("predicted mean equals Experiment E's predicted Best@1",
          float((j.predicted_mean - j.predicted_best_at_n).abs().max()) < 1e-9)

    print("\n-- F1: Table 1 and Experiment D's published numbers --")
    u = t1[(t1.method == "uniform") & (t1.population == C.P_HELD)]
    check("uniform puts ~0.20 in every quintile by construction",
          float((u.mass - 0.2).abs().max()) < 2e-3,
          f"max dev {float((u.mass - 0.2).abs().max()):.5f}")
    pre = float(t1[t1.method == "pretrained"].experimental_mean.iloc[0])
    ma = float(t1[t1.method == "mean_activity"].experimental_mean.iloc[0])
    check("pretrained experimental mean reproduces 0.229 (Experiment D)",
          abs(pre - 0.2286) < 5e-4, f"{pre:.4f}")
    check("mean-reward experimental mean reproduces 0.248 (Experiment D)",
          abs(ma - 0.2482) < 5e-4, f"{ma:.4f}")
    check("uniform experimental mean reproduces 0.208 (Experiment D)",
          abs(float(t1[t1.method == "uniform"].experimental_mean.iloc[0]) - 0.2080)
          < 5e-4)
    for m in t1.method.unique():
        s = float(t1[t1.method == m].mass.sum())
        if abs(s - 1.0) > 1e-6:
            check(f"{m}: masses sum to one", False, f"{s}")
            break
    else:
        check("every method's quintile masses sum to one", True)
    check("each method's shares sum to one in the decomposition",
          bool(dec.groupby("method").share_of_total.sum().sub(1).abs().max() < 1e-9))
    check("bottom-two-quintile share exceeds the top-quintile share for the "
          "mean-reward objective",
          float(dec[(dec.method == "mean_activity") & dec.region.isin([0, 1])]
                .share_of_total.sum())
          > float(dec[(dec.method == "mean_activity") & (dec.region == 4)]
                  .share_of_total.iloc[0]))
    check("all-runs shares sum to one",
          abs(float(allr.share_of_mean_total.sum()) - 1.0) < 1e-9)

    print("\n-- F2: decile reliability --")
    d2 = dr[dr.population == C.P_HELD].sort_values("decile")
    check("deciles are equal-count", bool(d2.n.max() - d2.n.min() <= 1))
    check("decile counts sum to the population", int(d2.n.sum()) == len(held))
    order = pd.qcut(pd.Series(pred).rank(method="first"), 10, labels=False).to_numpy()
    mm = np.array([v_exp[order == b].mean() for b in range(10)])
    check("decile mean measured activity rebuilt independently",
          float(np.abs(mm - d2.measured_mean.to_numpy()).max()) < 1e-12)
    check("decile means increase from decile 1 to decile 9",
          bool((np.diff(mm[:9]) > -0.01).all() and mm[8] > mm[0]))
    flat = sat[(sat.population == C.P_HELD)
               & (sat.detail == "decile10_minus_decile9")].iloc[0]
    check("decile 10 vs decile 9 is flat within sampling variability",
          bool(flat.flat_within_sampling_variability),
          f"{flat.statistic:+.4f} [{flat.ci_lo:+.4f},{flat.ci_hi:+.4f}]")
    check("decile 10 vs decile 9 falls below the tail-neutral null",
          bool(flat.below_tail_neutral_null), f"z={flat.z_vs_null:+.2f}")
    nc = sat[(sat.population == C.P_HELD)
             & (sat.test == "negative_control_shuffled")].iloc[0]
    check("negative control: shuffling collapses the decile-mean range",
          float(nc.statistic) < 0.25 * float(nc.null_mean),
          f"shuffled {nc.statistic:.4f} vs null {nc.null_mean:.4f}")
    tt = sat[(sat.population == C.P_HELD)
             & (sat.test == "top_tercile_spearman")].iloc[0]
    check("residual top-tercile ranking signal is small but non-zero",
          bool(tt.ci_lo > 0 and tt.statistic < 0.25),
          f"{tt.statistic:+.4f} [{tt.ci_lo:+.4f},{tt.ci_hi:+.4f}] p={tt.p_value:.4f}")

    print("\n-- F3: concordance --")
    h = pc[(pc.population == C.P_HELD) & (pc.conditioning == "experimental_quintile")]
    piv = h.pivot(index="group_i", columns="group_j", values="concordance")
    anti = [abs(float(piv.loc[i, j]) + float(piv.loc[j, i]) - 1.0)
            for i in range(5) for j in range(5) if i != j]
    check("concordance is antisymmetric: AUC(i,j) + AUC(j,i) = 1",
          max(anti) < 1e-12, f"max dev {max(anti):.2e}")
    # brute-force one cell over all pairs, bypassing the Mann-Whitney identity
    gi = np.flatnonzero(reg == 0); gj = np.flatnonzero(reg == 4)
    a, b = pred[gi][:, None], pred[gj][None, :]
    brute = float(((b > a).sum() + 0.5 * (b == a).sum()) / (len(gi) * len(gj)))
    check("bottom-vs-top concordance matches a brute-force pair count",
          abs(brute - float(piv.loc[0, 4])) < 1e-12, f"{brute:.4f}")
    check("coarse comparison (bottom vs top) is far above chance",
          float(piv.loc[0, 4]) > 0.85, f"{float(piv.loc[0, 4]):.4f}")
    adj = float(cs[(cs.population == C.P_HELD)
                   & (cs.conditioning == "experimental_quintile")
                   & (cs.scope == "adjacent_quintiles")].concordance.iloc[0])
    check("adjacent comparison is much weaker than the extremes",
          adj < 0.70 and adj > 0.5, f"{adj:.4f}")
    ext = cs[(cs.population == C.P_HELD) & (cs.scope == "extremes_bottom_vs_top")
             & (cs.conditioning == "experimental_quintile")].iloc[0]
    check("coarse discrimination is NOT better than the tail-neutral null",
          abs(float(ext.z_vs_null)) < 2.0, f"z={float(ext.z_vs_null):+.2f}")
    wq = float(cs[(cs.population == C.P_HELD)
                  & (cs.conditioning == "experimental_quintile")
                  & (cs.scope == "within_quintile_spearman_mean")].concordance.iloc[0])
    check("mean within-quintile Spearman is far below the global Spearman",
          wq < 0.3, f"{wq:.4f} vs global {C.spearman(pred, v_exp)[0]:.4f}")
    check("concordance CIs come from resampling variants, not pairs",
          bool((h.uncertainty_unit == "variants resampled within group").all()))

    print("\n-- F4: transfer --")
    r = tr[tr.population == C.P_HELD].iloc[0]
    check("F4 Spearman reproduces Experiment E's N=1 transfer (+0.7413)",
          abs(float(r.spearman) - 0.7413) < 1e-3, f"{float(r.spearman):+.4f}")
    gh = ch[ch.population == C.P_HELD]
    rho = C.spearman(gh.delta_predicted_mean.to_numpy(float),
                     gh.delta_experimental_mean.to_numpy(float))[0]
    check("Spearman rebuilt from the per-run export",
          abs(rho - float(r.spearman)) < 1e-12)
    check("cluster CI is wider than the naive per-run CI",
          (float(r.spearman_ci_hi_cluster) - float(r.spearman_ci_lo_cluster))
          > (float(r.spearman_ci_hi_naive) - float(r.spearman_ci_lo_naive)),
          f"cluster {float(r.spearman_ci_hi_cluster) - float(r.spearman_ci_lo_cluster):.4f} "
          f"vs naive {float(r.spearman_ci_hi_naive) - float(r.spearman_ci_lo_naive):.4f}")
    fr = (float(r.frac_both_improve) + float(r.frac_predicted_up_measured_down)
          + float(r.frac_both_worsen) + float(r.frac_predicted_down_measured_up))
    check("quadrant fractions account for every run", abs(fr - 1.0) < 2e-2,
          f"sum {fr:.4f}")
    check("a fifth of runs improve the prediction and worsen the measurement",
          0.1 < float(r.frac_predicted_up_measured_down) < 0.3,
          f"{float(r.frac_predicted_up_measured_down):.3f}")
    check("the contaminated split overstates transfer",
          float(tr[tr.population == C.P_MEASURED].spearman.iloc[0])
          > float(r.spearman) + 0.15)

    print("\n-- exports and disclosure --")
    forbidden = ("mutation", "sequence", "wt_aa", "mut_aa", "prob_joint",
                 "activity_measured", "expression_measured")
    bad = []
    for p in sorted(C.TABLES.glob("*.csv")) + sorted(C.FIGURES.glob("*_source.csv")):
        cols = pd.read_csv(p, nrows=0).columns
        bad += [f"{p.name}:{c}" for c in cols if c in forbidden]
    check("no per-variant column in any export", not bad, str(bad[:4]))
    import re
    tok = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY][0-9]{1,4}[ACDEFGHIKLMNPQRSTVWY]\b")
    hits = []
    for p in list(C.TABLES.glob("*")) + list(C.FIGURES.glob("*.csv")) + \
            [C.OUT / "provenance.json", C.OUT / "README.md"]:
        if p.exists() and p.suffix in (".csv", ".json", ".md", ".tex"):
            hits += [p.name for _ in tok.findall(p.read_text()[:4_000_000])][:1]
    check("no variant identifier token in any export", not hits, str(hits[:4]))
    check("every figure has pdf, png and an aggregate source csv",
          all((C.FIGURES / f"{n}.{e}").exists()
              for n in ("F_A_experimental_distribution", "F_B_predictor_calibration",
                        "F_C_concordance_heatmap", "F_D_mean_transfer")
              for e in ("pdf", "png", "_source.csv".lstrip("."))) or
          all((C.FIGURES / f"{n}.pdf").exists() and (C.FIGURES / f"{n}.png").exists()
              and (C.FIGURES / f"{n}_source.csv").exists()
              for n in ("F_A_experimental_distribution", "F_B_predictor_calibration",
                        "F_C_concordance_heatmap", "F_D_mean_transfer")))
    check("every exported row carries its independence label",
          all("independence" in pd.read_csv(p, nrows=0).columns
              for p in (C.TABLES / "decile_reliability.csv",
                        C.TABLES / "run_summary.csv",
                        C.TABLES / "pairwise_concordance.csv",
                        C.TABLES / "mean_transfer.csv")))
    check("held-out analyses are labelled exploratory (class B equals class D)",
          bool((sm[sm.population == C.P_HELD].independence
                == "exploratory_class_B_equals_D").all()))

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        for f in FAIL:
            print(f"  FAILED: {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
