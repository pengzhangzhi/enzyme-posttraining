"""Independent verification of Experiment G.

Recomputes the load-bearing quantities from primary sources wherever it can,
rather than re-reading the exported tables, and checks the protocol's own
premises.  Run:

    ./env/bin/python results/calibrated_rewards/verify.py
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
import common_g as C  # noqa: E402

sys.path.insert(0, str(C.REPO / "results" / "experimental_mean_analysis" / "scripts"))
import f0_run_profiles as F0  # noqa: E402

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def main() -> None:
    print("Experiment G verification\n")
    lab = C.load_labels()
    sp = C.fold_splits()
    p0, ens = C.load_predictions()
    sc = C.measured_scale(lab)
    oof = C.oof_scores()
    dev = oof[oof.role == "dev"]
    ev = oof[oof.role == "eval"]

    # ------------------------------------------------- 1. data roles
    print("data roles")
    test_file = pd.read_csv(C.DATA / "splits_fold0" / "fold_0_test.csv")
    check("EVAL is exactly the fold-0 test split file",
          set(ev.index) == set(test_file["mutant"]) and len(ev) == 1278,
          f"n = {len(ev)}")
    check("DEV has 5109 variants and is disjoint from EVAL",
          len(dev) == 5109 and not (set(dev.index) & set(ev.index)))
    check("DEV + EVAL is the whole measured set",
          set(dev.index) | set(ev.index) == set(lab.index),
          f"{len(lab)} measured")
    tests = [set(sp.index[sp[f"split_fold{k}"] == "test"]) for k in range(5)]
    check("the five test sets partition the measured set",
          sum(len(t) for t in tests) == len(lab)
          and set().union(*tests) == set(lab.index))
    check("DEV is exactly fold-0's train+val",
          set(dev.index) == set(sp.index[sp["split_fold0"] != "test"]))

    # ------------------------------------------------- 2. out-of-fold scores
    print("\nout-of-fold construction")
    bad = 0
    for k in range(5):
        m = (oof.fold == k).to_numpy()
        on_disk = ens.loc[oof.index, f"activity_fold{k}"].to_numpy(np.float64)[m]
        bad += int((~np.isclose(oof.score_raw.to_numpy()[m], on_disk)).sum())
    check("every variant carries the score of the fold that held it out",
          bad == 0, f"{bad} mismatches")
    check("the holding fold is the fold whose test set contains the variant",
          all(bool((sp.loc[oof.index[oof.fold == k], f"split_fold{k}"] == "test").all())
              for k in range(5)))
    stats = [(float(ens[f"activity_fold{k}"].mean()),
              float(ens[f"activity_fold{k}"].std(ddof=0))) for k in range(5)]
    z = []
    for k in range(5):
        m = (oof.fold == k).to_numpy()
        z.append(np.abs((oof.score_raw.to_numpy()[m] - stats[k][0]) / stats[k][1]
                        - oof.score.to_numpy()[m]).max())
    check("standardisation uses each fold's own full-table mean/sd",
          max(z) < 1e-12, f"max dev {max(z):.2e}")
    e_full = C.eval_fold_scores()
    check("the EVAL-side score table is the fold-0 table, standardised",
          len(e_full) == C.N_CANDIDATES
          and abs(float(e_full.score.mean())) < 1e-10
          and abs(float(e_full.score.std(ddof=0)) - 1) < 1e-6)

    # ------------------------------------------------- 3. leakage
    print("\nleakage audit")
    v_all = C.minmax(lab["activity_measured"].to_numpy(np.float64),
                     sc["activity_measured_min"], sc["activity_measured_max"])
    m_eval = (sp.loc[lab.index, "split_fold0"] == "test").to_numpy()
    f0 = p0["activity"].loc[lab.index].to_numpy(np.float64)
    rho_in = C.spearman(f0[~m_eval], v_all[~m_eval])[0]
    rho_out = C.spearman(f0[m_eval], v_all[m_eval])[0]
    check("the fold-0 reward has memorised its training variants",
          rho_in > rho_out + 0.2, f"in-sample {rho_in:+.4f} vs held-out {rho_out:+.4f}")
    rho_ens = C.spearman(ens["activity"].loc[lab.index].to_numpy(np.float64)[m_eval],
                         v_all[m_eval])[0]
    check("the 5-fold ensemble is contaminated on EVAL",
          rho_ens > rho_out + 0.2, f"ensemble {rho_ens:+.4f} vs fold-0 {rho_out:+.4f}")
    n_ens_runs = len([q for q in (C.REPO / "results").glob("*/config.yaml")
                      if "predictions_ensemble" in q.read_text()])
    check("no frozen run uses the contaminated ensemble table as its reward",
          n_ens_runs == 0, f"{n_ens_runs} runs")
    held = [C.spearman(ens[f"activity_fold{k}"].loc[lab.index].to_numpy(np.float64)[
        (sp.loc[lab.index, f"split_fold{k}"] == "test").to_numpy()],
        v_all[(sp.loc[lab.index, f"split_fold{k}"] == "test").to_numpy()])[0]
        for k in range(5)]
    check("the five predictors are exchangeable (cross-fold transfer premise)",
          max(held) - min(held) < 0.10,
          f"held-out rho in [{min(held):+.4f}, {max(held):+.4f}]")

    # ------------------------------------------------- 4. affine invariance
    print("\naffine invariance (the design's load-bearing identity)")
    s_d = dev.score.to_numpy(np.float64)
    v_d = dev.v.to_numpy(np.float64)
    cal = C.fit_calibrators(s_d, v_d)
    r_o = C.apply_calibrator(cal["original"], s_d)
    r_l = C.apply_calibrator(cal["linear"], s_d)
    check("affine_optimal_mse is invariant to a positive affine map",
          abs(C.affine_optimal_mse(r_o, v_d) - C.affine_optimal_mse(r_l, v_d)) < 1e-15)
    rng = np.random.default_rng(0)
    a, b = float(rng.uniform(0.3, 3)), float(rng.uniform(-2, 2))
    check("...for an arbitrary (a > 0, b), not just the fitted one",
          abs(C.affine_optimal_mse(a * r_o + b, v_d)
              - C.affine_optimal_mse(r_o, v_d)) < 1e-12, f"a={a:.3f} b={b:.3f}")
    # The claim that matters for training: minmax_norm is unchanged.
    def minmax(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)
    check("minmax_norm, the quantity train.py actually uses, is unchanged",
          float(np.abs(minmax(r_o) - minmax(a * r_o + b)).max()) < 1e-9)

    # ------------------------------------------------- 5. calibration maps
    print("\ncalibration maps")
    grid = np.linspace(float(s_d.min()), float(s_d.max()), 5000)
    for name in C.METHODS_POST:
        r = C.apply_calibrator(cal[name], grid)
        if not np.all(np.diff(r) >= -1e-12):
            check(f"{name} is non-decreasing in the score", False)
            break
    else:
        check("every representation is non-decreasing in the score", True,
              f"{len(C.METHODS_POST)} maps")
    check("binned has exactly 10 levels, matching the pre-registered bin count",
          np.unique(C.apply_calibrator(cal["binned"], s_d)).size == C.N_BINS)
    check("binary splits at the DEV median",
          abs(float((s_d > cal["binary"]["params"]["tau"]).mean()) - 0.5) < 0.01)
    check("the published-LSC arm has scale fixed at 1 and is not fit to labels",
          cal["lsc_paper"]["params"]["scale"] == 1.0)
    folds = C.kfold_indices(len(s_d), 5, C.SEED)
    flat = np.concatenate(folds)
    check("the DEV cross-validation folds partition DEV exactly",
          len(flat) == len(s_d) and len(set(flat.tolist())) == len(s_d))

    # ------------------------------------------------- 6. selection rule
    print("\npre-registered selection rule")
    cmp = C.read_table("calibration_comparison.csv")
    sel = json.loads((C.TABLES / "selected_method.json").read_text())
    pool = cmp[cmp.method.isin(C.METHODS) & ~cmp.method.isin(["original", "linear"])]
    check("the recorded selection is the argmin of DEV out-of-sample MSE",
          sel["selected_method"] == pool.sort_values("mse_oos").iloc[0]["method"],
          sel["selected_method"])
    check("the post-hoc arm was excluded from the selection pool",
          "lsc_paper" not in sel["candidates_considered"]
          and "lsc_paper" in sel.get("excluded_post_hoc_arms", []))
    check("original and linear have identical DEV out-of-sample MSE",
          abs(float(cmp.set_index("method").loc["original", "mse_oos"])
              - float(cmp.set_index("method").loc["linear", "mse_oos"])) < 1e-15)

    # ------------------------------------------------- 7. reward tables
    print("\ncalibrated reward tables")
    sys.path.insert(0, str(C.REPO))
    from rewards import RewardTable, load_wild_type  # noqa: E402
    _, wt = load_wild_type(C.DATA / "wild_type.fasta")
    for name in C.METHODS_POST:
        path = C.DATA / f"predictions_calibrated_{name}.csv"
        if not path.exists():
            check(f"reward table for {name} exists", False)
            continue
        t = RewardTable(path, wt)  # raises on any schema/coverage violation
        d = pd.read_csv(path)
        same_expr = np.allclose(d.sort_values("mutation")["expression"].to_numpy(),
                                p0.sort_index()["expression"].to_numpy())
        if not same_expr:
            check(f"{name} leaves the expression column untouched", False)
            break
    else:
        check("every calibrated table loads as a valid RewardTable", True,
              f"{len(C.METHODS_POST)} tables, 19L coverage enforced")
        check("every calibrated table leaves the expression column untouched", True)
    tracked = [str(p) for p in C.METHODS_POST
               if (C.DATA / f"predictions_calibrated_{p}.csv").exists()]
    import subprocess
    out = subprocess.run(["git", "ls-files", "--error-unmatch"]
                         + [f"data/predictions_calibrated_{m}.csv" for m in tracked],
                         cwd=C.REPO, capture_output=True, text=True)
    check("no calibrated reward table is tracked by git",
          out.returncode != 0 and not out.stdout.strip())

    # ------------------------------------------------- 8. runs
    print("\npost-training runs")
    import g5_evaluate_runs as G5  # noqa: E402
    g = G5.discover_g_runs()
    check("every arm has the same number of seeds (no arm was extended alone)",
          g.groupby("method").seed.nunique().nunique() == 1,
          f"{len(g)} runs, {g.groupby('method').seed.nunique().iloc[0]} seeds each")
    check("all 7 arms are present", set(g.method) == set(C.METHODS_POST))
    ok_cfg = True
    for _, r in g.iterrows():
        cfg = yaml.safe_load((C.REPO / "results" / r["run"] / "config.yaml").read_text())
        std = yaml.safe_load((C.REPO / "results" / "meanact_eta100" / "config.yaml").read_text())
        for k in ("objective", "eta", "num_steps", "batch_size", "learning_rate",
                  "model_name", "temperature", "weighting"):
            if cfg.get(k) != std.get(k):
                ok_cfg = False
                print(f"       {r['run']}: {k} {cfg.get(k)!r} != {std.get(k)!r}")
    check("every G run matches the standard arm on every field but the reward table",
          ok_cfg)
    check("Experiment E/F's 322-run set is unchanged by the new runs",
          len(F0.discover_runs()) == 322)

    # ------------------------------------------------- 9. evaluation
    print("\nevaluation")
    dist0 = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(lab, dist0.index)
    idx = pops[C.P_HELD]
    v = C.minmax(lab.loc[idx, "activity_measured"].to_numpy(np.float64),
                 sc["activity_measured_min"], sc["activity_measured_max"])
    p_pre, _ = C.restrict(dist0, idx)
    check("the pretrained reference reproduces Experiment D/E/F",
          abs(C.weighted_mean(p_pre, v) - 0.2286) < 5e-4,
          f"{C.weighted_mean(p_pre, v):.4f}")
    check("the uniform reference reproduces Experiment D/E/F",
          abs(float(v.mean()) - 0.2080) < 5e-4, f"{float(v.mean()):.4f}")

    res = C.read_table("primary_results.csv")
    res = res[res.seed_set == "all available"]
    std_row = res[res.method == "standard"].iloc[0]
    check("the standard arm reproduces Experiment F's mean-reward number",
          abs(float(std_row.experimental_mean) - 0.2482) < 1e-3,
          f"{float(std_row.experimental_mean):.4f}")

    # Independent recomputation of one arm from its raw distribution.
    run = g[g.method == "binned"].iloc[0]["run"]
    raw = pd.read_csv(C.REPO / "results" / run / "mutation_distribution.csv")
    raw = raw.set_index("mutation").loc[idx]
    pp = raw["prob_joint"].to_numpy(np.float64)
    mine = float((pp * v).sum() / pp.sum())
    theirs = float(C.read_table("appendix_results.csv")
                   .query("arm == 'binned' and seed == @run[-2:]")
                   .experimental_mean.iloc[0]) if False else None
    ap = C.read_table("appendix_results.csv")
    theirs = float(ap[(ap.arm == "binned") & (ap.seed == int(run.split("seed")[-1]))]
                   .experimental_mean.iloc[0])
    check("one arm's experimental mean rebuilt from its raw distribution",
          abs(mine - theirs) < 1e-12, f"{mine:.6f}")

    vc = C.read_table("variance_components.csv").iloc[0]
    check("the pipeline is bit-reproducible on fixed hardware",
          bool(vc.bit_reproducible_same_hardware),
          f"max TV between identical reruns = {float(vc.max_tv_same_hardware):.2e}")
    # Independently re-derive the affine null from the run outputs, not from
    # G6's table: this is the number every conclusion rests on.
    o = ap[ap.arm == "original"].set_index("seed").experimental_mean
    li = ap[ap.arm == "linear"].set_index("seed").experimental_mean
    common = sorted(set(o.index) & set(li.index))
    d = (li.loc[common] - o.loc[common]).to_numpy(np.float64)
    check("the affine null control is reproduced from the raw run outputs",
          abs(float(d.std(ddof=1)) - float(vc.affine_null_sd)) < 1e-9,
          f"sd = {d.std(ddof=1):.5f} over {len(d)} seeds")
    check("an analytically exact no-op moves the endpoint as much as the "
          "between-arm differences",
          float(np.abs(d).max()) > 0.01,
          f"max |d| = {np.abs(d).max():.5f}; the endpoint moves far more than the reward did")

    # The invariance identity itself, checked exactly where it is claimed: on
    # the training weights, not on a 500-step trajectory.
    tab = {}
    for name in ("original", "linear"):
        d = pd.read_csv(C.DATA / f"predictions_calibrated_{name}.csv")
        tab[name] = d.sort_values("mutation")["activity"].to_numpy(np.float64)
    rs = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        pick = rs.choice(len(tab["original"]), 256, replace=False)
        w = {k: 1 + 100.0 * ((x[pick] - x[pick].min())
                             / (x[pick].max() - x[pick].min() + 1e-8))
             for k, x in tab.items()}
        worst = max(worst, float(np.abs(w["original"] - w["linear"]).max()))
    # The invariance is exact only for the idealised map.  objectives.py:41
    # computes (g - min) / (max - min + 1e-8); the epsilon does not scale with
    # the reward, so compressing the scale by `a` changes the normaliser by a
    # relative 1e-8/range.  Verify both halves: the identity holds at eps = 0,
    # and the epsilon is the entire residual.
    worst0 = 0.0
    rs = np.random.default_rng(C.SEED)
    for _ in range(200):
        pick = rs.choice(len(tab["original"]), 256, replace=False)
        w0 = {k: 1 + 100.0 * ((x[pick] - x[pick].min())
                              / (x[pick].max() - x[pick].min()))
              for k, x in tab.items()}
        worst0 = max(worst0, float(np.abs(w0["original"] - w0["linear"]).max()))
    check("train.py's weights are affine-invariant once minmax_norm's epsilon "
          "is removed", worst0 < 1e-10,
          f"max |weight diff| at eps=0 over 200 batches of 256: {worst0:.2e}")
    check("minmax_norm's epsilon is the entire residual, and it is tiny",
          1e-9 < worst < 1e-4,
          f"{worst:.2e} at eps=1e-8 vs {worst0:.2e} at eps=0")
    # This is the perturbation the training dynamics amplify.
    vc_ = C.read_table("variance_components.csv").iloc[0]
    check("the training trajectory amplifies that perturbation by >100x",
          float(vc_.affine_null_max_abs) / worst > 100,
          f"{worst:.2e} in the reward -> {float(vc_.affine_null_max_abs):.2e} "
          f"in the endpoint ({float(vc_.affine_null_max_abs)/worst:.0f}x)")

    masses = res[[f"mass_q{j+1}" for j in range(5)]].sum(axis=1).to_numpy()
    check("each arm's quintile masses sum to 1 on EVAL",
          float(np.abs(masses - 1).max()) < 1e-12)

    # ------------------------------------------------- 10. decomposition
    print("\nbias decomposition")
    dec = C.read_table("bias_decomposition.csv")
    err = (dec.bias_map_error + dec.bias_proposal_reweighting - dec.bias_total).abs().max()
    check("the bias decomposition is exact", float(err) < 1e-12, f"max err {err:.2e}")
    shared = dec.groupby("run_kind").bias_proposal_reweighting.nunique()
    check("the reweighting term is identical across maps within a run",
          bool((shared == 1).all()))

    comp = C.read_table("arm_comparison.csv")
    pre = comp[comp.seed_set == "preregistered_3_seeds"]
    check("the pre-registered test enumerates all 20 arrangements of 3 vs 3",
          bool((pre.n_permutations == 20).all()))
    check("the pre-registered 3-seed design cannot reach p < 0.1 by construction",
          float(pre.permutation_p_two_sided.min()) >= 0.1,
          f"min p = {pre.permutation_p_two_sided.min():.3f}")
    ext = comp[(comp.seed_set == "extended_all_seeds") & (comp.reference == "original")]
    check("the extended comparison is balanced and uses the same-pipeline reference",
          bool((ext.n_seeds_arm == ext.n_seeds_reference).all()),
          f"{int(ext.n_seeds_arm.iloc[0])} vs {int(ext.n_seeds_reference.iloc[0])} runs")
    mdd = float(vc.mdd_8_runs)
    check("no reported between-arm difference exceeds the minimum detectable "
          "difference without a significant test",
          bool(((ext.delta_vs_reference.abs() < mdd)
                | (ext.permutation_p_two_sided < 0.05)).all()),
          f"MDD at {int(ext.n_seeds_arm.iloc[0])} runs/arm = {mdd:.5f}")
    check("every arm's difference from the reference is inside the affine null",
          bool((ext.delta_vs_reference.abs()
                <= float(vc.affine_null_max_abs)).all()),
          f"largest |delta| = {ext.delta_vs_reference.abs().max():.5f} vs null "
          f"max {float(vc.affine_null_max_abs):.5f}")
    # The null result must not be a failed manipulation: the reward
    # representations did change training.
    dy = C.read_table("training_dynamics.csv")
    w = dy.groupby("method").weight_mean_late.mean()
    check("the reward representations measurably changed training",
          float(w.max() - w.min()) > 10.0,
          f"mean training weight ranges {w.min():.1f} to {w.max():.1f} (of 101)")
    check("the affine-equivalent arm did NOT change training",
          abs(float(w["linear"] - w["original"])) < 1.0,
          f"linear {float(w['linear']):.2f} vs original {float(w['original']):.2f}")
    check("no run degenerated to a flat weight vector",
          int(dy.n_degenerate_steps.sum()) == 0)

    # ------------------------------------------------- 11. disclosure
    print("\ndisclosure")
    exported = sorted(C.TABLES.glob("*.csv")) + sorted(C.FIGURES.glob("*.csv"))
    tok = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY][0-9]{1,4}[ACDEFGHIKLMNPQRSTVWY]\b")
    hits = [p.name for p in exported if tok.search(p.read_text())]
    check("no exported table contains a variant identifier", not hits, str(hits[:3]))
    banned = ("mutation", "mutant", "sequence", "wt_aa", "mut_aa", "prob_joint")
    bad_cols = [p.name for p in exported
                if any(c in p.read_text().split("\n")[0].lower().split(",") for c in banned)]
    check("no exported table has a per-variant column", not bad_cols, str(bad_cols[:3]))
    # Assembled from fragments so that this file does not itself contain the
    # tokens it searches for -- otherwise the scanner flags its own source and
    # the only way to pass is an exclusion, which would hide a real leak here.
    leak = re.compile("|".join([
        "multi" + "fit", "/work/" + "zp70", "pengzhang" + "zhic",
        "raw_" + "predictor", "activity_" + "min", "activity_" + "max",
        "enzyme_e_" + "cache", "best_" + r"model\.pth",
    ]))
    text_files = exported + sorted(C.RESULTS_G.rglob("*.md")) \
        + sorted(C.RESULTS_G.rglob("*.py")) + sorted(C.RESULTS_G.rglob("*.json"))
    hits2 = [p.name for p in text_files if leak.search(p.read_text())]
    check("no exported artifact names an off-repo path or predictor bound",
          not hits2, str(hits2[:4]))
    figs = {p.stem for p in C.FIGURES.glob("*.pdf")}
    check("every figure has a PDF, a PNG and a source CSV",
          all((C.FIGURES / f"{f}.png").exists()
              and (C.FIGURES / f"{f}_source.csv").exists() for f in figs),
          f"{len(figs)} figures")
    missing_ind = [p.name for p in sorted(C.TABLES.glob("*.csv"))
                   if "independence" not in p.read_text().split("\n")[0]]
    check("every results table records its independence structure",
          set(missing_ind) <= {"split_provenance.csv", "reward_tables.csv",
                               "calibration_curve.csv"},
          str(missing_ind))

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        for f in FAIL:
            print(f"  FAILED: {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
