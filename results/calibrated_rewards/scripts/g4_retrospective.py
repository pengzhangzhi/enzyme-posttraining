"""G4: does a calibrated prediction better *estimate* the measured mean?

PROTOCOL.md §6.1, run before any new training.  This needs no new compute: it
reuses the 322 frozen OXDA fold-0 runs of Experiments E and F.  For each run,
the proposal distribution is restricted to EVAL and renormalised, and each
reward representation gives an estimate of that run's measured mean activity.
The question is which representation estimates it best -- the question
`Calibeating Prediction-Powered Inference` (arXiv:2604.21260) poses for
semi-supervised mean estimation.

Identification.  A representation is only defined up to a positive affine map
(PROTOCOL.md §3), so to be an *estimator* of a measured mean it must first be
put on the measured scale.  That rescaling is fit on DEV, never on EVAL.  A
consequence worth stating plainly: `original` and `linear` therefore yield the
numerically identical estimator, so only the nonlinear representations can
improve estimation at all.

Run-level uncertainty uses a cluster bootstrap over configuration families
(every config field but the seed), as in Experiment F: the 322 runs are not
322 independent replicates, and they share one set of measured labels.

Outputs
-------
tables/estimator_quality.csv      bias / RMSE / correlation per representation
tables/run_estimates.csv          per-run estimates (aggregate, no variants)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import yaml

import common_g as C

sys.path.insert(0, str(C.REPO / "results" / "experimental_mean_analysis" / "scripts"))
import f0_run_profiles as F0  # noqa: E402  (discover_runs: the same 322)

FAMILY_KEYS = ["objective", "algorithm", "eta", "num_steps", "learning_rate"]


def main() -> None:
    print("G4  retrospective: calibrated predictions as estimators of the measured mean")
    runs = F0.discover_runs()
    print(f"  {len(runs)} frozen fold-0 runs (Experiment E/F set)")

    lab = C.load_labels()
    sc = C.measured_scale(lab)
    oof = C.oof_scores()
    dev = oof[oof.role == "dev"]
    cal = C.fit_calibrators(dev.score.to_numpy(np.float64), dev.v.to_numpy(np.float64))

    # Put each representation on the measured scale using DEV only.
    es = C.eval_fold_scores()
    scale_fit = {}
    for name in C.METHODS_POST:
        r_dev = C.apply_calibrator(cal[name], dev.score.to_numpy(np.float64))
        if r_dev.std(ddof=0) < 1e-12:
            scale_fit[name] = (0.0, float(dev.v.mean()))
        else:
            a, b = np.polyfit(r_dev, dev.v.to_numpy(np.float64), 1)
            scale_fit[name] = (float(a), float(b))
    est_table = {name: scale_fit[name][0] * C.apply_calibrator(cal[name],
                                                              es["score"].to_numpy(np.float64))
                 + scale_fit[name][1] for name in C.METHODS_POST}
    est_table = pd.DataFrame(est_table, index=es.index)

    # EVAL population and measured values, exactly as in Experiments D/E/F.
    dist0 = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(lab, dist0.index)
    eval_idx = pops[C.P_HELD]
    v_eval = C.minmax(lab.loc[eval_idx, "activity_measured"].to_numpy(np.float64),
                      sc["activity_measured_min"], sc["activity_measured_max"])
    assert len(eval_idx) == C.N_EVAL

    def profile(run: str) -> dict:
        d = C.load_distribution(run)
        p, mass = C.restrict(d, eval_idx)
        out = {"run": run, "measured_mean": C.weighted_mean(p, v_eval),
               "mass_on_eval": mass}
        for name in C.METHODS_POST:
            out[f"est_{name}"] = C.weighted_mean(
                p, est_table.loc[eval_idx, name].to_numpy(np.float64))
        return out

    base = profile(C.PRETRAINED_RUN)
    rows = []
    for _, r in runs.iterrows():
        pr = profile(r["run"])
        pr.update({k: r[k] for k in ("objective", "algorithm", "eta", "seed",
                                     "num_steps", "learning_rate")})
        pr["delta_measured"] = pr["measured_mean"] - base["measured_mean"]
        for name in C.METHODS_POST:
            pr[f"delta_est_{name}"] = pr[f"est_{name}"] - base[f"est_{name}"]
        rows.append(pr)
    run_df = pd.DataFrame(rows)
    C.write_table(run_df.drop(columns=["run"]).assign(
        population="eval",
        independence="one row per frozen run; runs sharing a configuration "
                     "family are not independent (see cluster bootstrap)"),
        "run_estimates.csv")
    print(f"  pretrained measured mean on EVAL = {base['measured_mean']:.4f}")

    # -------------------------------------------- calibration transfer check
    # PROTOCOL.md §2.2 requires this to be reported whatever it shows: is the
    # DEV-fitted conditional mean right on EVAL?  Bins are the DEV score
    # deciles, so the `binned` map is exactly constant on each.
    edges = np.asarray(cal["binned"]["params"]["edges"], dtype=np.float64)
    fitted = np.asarray(cal["binned"]["params"]["means"], dtype=np.float64)
    b_dev = np.searchsorted(edges, dev.score.to_numpy(np.float64), side="right")
    ev = oof[oof.role == "eval"]
    b_ev = np.searchsorted(edges, ev.score.to_numpy(np.float64), side="right")
    tr = []
    for j in range(C.N_BINS):
        md, me = b_dev == j, b_ev == j
        tr.append({"bin": j + 1, "dev_n": int(md.sum()), "eval_n": int(me.sum()),
                   "dev_fitted_mean": float(fitted[j]),
                   "eval_actual_mean": float(ev.v.to_numpy()[me].mean()),
                   "transfer_error": float(ev.v.to_numpy()[me].mean() - fitted[j]),
                   "independence": "variants, exploratory"})
    C.write_table(pd.DataFrame(tr), "calibration_transfer.csv")
    print("\n  cross-fold transfer of the calibration level (PROTOCOL 2.2):")
    print("    bin  n_eval  DEV-fitted  EVAL-actual  error")
    for r in tr:
        print(f"    {r['bin']:3d}  {r['eval_n']:6d}  {r['dev_fitted_mean']:10.4f}  "
              f"{r['eval_actual_mean']:11.4f}  {r['transfer_error']:+.4f}")
    print(f"    mean |error| = {np.mean([abs(r['transfer_error']) for r in tr]):.4f}")

    # ---------------------------------------- where each estimator's bias comes from
    # For a proposal p on EVAL and bins j, the bias splits exactly:
    #   est - truth = SUM_j m_j (cbar_j - vbar_j)   [the map's error on the bin]
    #               + SUM_j m_j (vbar_j - vtilde_j) [proposal reweighting inside it]
    # where m_j is the proposal mass in bin j, cbar_j / vtilde_j are
    # proposal-weighted means of the map / the measured value inside bin j, and
    # vbar_j is the unweighted EVAL mean there.  The second term is identical
    # for every map: it is a property of the proposal, not of the calibration.
    b_eval_all = np.searchsorted(
        edges, es["score"].reindex(eval_idx).to_numpy(np.float64), side="right")
    vbar = np.array([v_eval[b_eval_all == j].mean() for j in range(C.N_BINS)])
    dec_rows = []
    for run in (C.PRETRAINED_RUN, "meanact_eta100"):
        p, _ = C.restrict(C.load_distribution(run), eval_idx)
        mj = np.array([p[b_eval_all == j].sum() for j in range(C.N_BINS)])
        vt = np.array([np.average(v_eval[b_eval_all == j],
                                  weights=p[b_eval_all == j]) for j in range(C.N_BINS)])
        within = float(np.sum(mj * (vbar - vt)))
        for name in C.METHODS_POST:
            c = est_table.loc[eval_idx, name].to_numpy(np.float64)
            cbar = np.array([np.average(c[b_eval_all == j],
                                        weights=p[b_eval_all == j])
                             for j in range(C.N_BINS)])
            between = float(np.sum(mj * (cbar - vbar)))
            total = float(np.sum(mj * cbar) - np.sum(mj * vt))
            assert abs(between + within - total) < 1e-12
            dec_rows.append({"run_kind": run, "method": name,
                             "label": C.METHOD_LABELS[name],
                             "bias_total": total, "bias_map_error": between,
                             "bias_proposal_reweighting": within,
                             "top_bin_proposal_mass": float(mj[-1]),
                             "independence": "single run, exploratory"})
    C.write_table(pd.DataFrame(dec_rows), "bias_decomposition.csv")
    print("\n  bias decomposition for `meanact_eta100` (standard reward optimization):")
    print("    representation          total    map error  proposal reweighting")
    for r in dec_rows:
        if r["run_kind"] != "meanact_eta100":
            continue
        print(f"    {r['label']:22s} {r['bias_total']:+.4f}   {r['bias_map_error']:+.4f}    "
              f"{r['bias_proposal_reweighting']:+.4f}")
    mt = [r for r in dec_rows if r["run_kind"] == "meanact_eta100"][0]
    print(f"    the reweighting term is shared by every map "
          f"({mt['bias_proposal_reweighting']:+.4f}): it is a property of the "
          "proposal,\n    not of the calibration, so no function of the score can "
          "remove it.")

    # --------------------------------------- what the reweighting term is made of
    # The bias is NOT concentrated in the top score bin.  Within almost every
    # bin the proposal selects variants that are *worse* than that bin's
    # average, even though the predictor has essentially no within-bin signal
    # to mislead it.  The generator's within-bin preference is therefore
    # orthogonal to the score -- which is exactly why calibrating the score
    # cannot fix it.
    wb = []
    for run in (C.PRETRAINED_RUN, "meanact_eta100"):
        p, _ = C.restrict(C.load_distribution(run), eval_idx)
        for j in range(C.N_BINS):
            m = b_eval_all == j
            if p[m].sum() <= 0:
                continue
            w = p[m] / p[m].sum()
            s_ev = es["score"].reindex(eval_idx).to_numpy(np.float64)
            wb.append({
                "run_kind": run, "bin": j + 1, "n_eval": int(m.sum()),
                "proposal_mass": float(p[m].sum()),
                "bin_mean": float(v_eval[m].mean()),
                "proposal_weighted_mean": float(np.average(v_eval[m], weights=w)),
                "within_bin_selection_penalty": float(
                    np.average(v_eval[m], weights=w) - v_eval[m].mean()),
                "within_bin_spearman_score_vs_measured": C.spearman(s_ev[m], v_eval[m])[0],
                "population": "eval", "independence": "single run, exploratory",
            })
    wbd = pd.DataFrame(wb)
    C.write_table(wbd, "within_bin_selection.csv")
    mm = wbd[wbd.run_kind == "meanact_eta100"]
    top = mm[mm.bin == C.N_BINS].iloc[0]
    print("\n  what the reweighting term is made of (meanact_eta100):")
    print("    bin  mass   bin mean  proposal-weighted  penalty   within-bin rho")
    for _, r in mm.iterrows():
        print(f"    {int(r['bin']):3d}  {r.proposal_mass:.3f}   {r.bin_mean:.4f}    "
              f"{r.proposal_weighted_mean:.4f}         "
              f"{r.within_bin_selection_penalty:+.4f}   "
              f"{r.within_bin_spearman_score_vs_measured:+.3f}")
    print(f"    the penalty is NOT concentrated at the top (top bin is "
          f"{top.within_bin_selection_penalty:+.4f}, carrying "
          f"{top.proposal_mass:.3f} of the mass);\n    it comes from the middle and "
          "upper-middle bins.  Within-bin Spearman is near zero\n    everywhere, so "
          "the predictor has no within-bin signal to offer and the generator's\n"
          "    own preference inside a bin is what costs the measured mean.")

    # --------------------------------------------------------- estimator quality
    key = run_df[FAMILY_KEYS].astype(str).agg("|".join, axis=1)
    fams = [np.flatnonzero((key == k).to_numpy()) for k in key.unique()]
    print(f"  {len(fams)} configuration families across {len(run_df)} runs")

    m = run_df.measured_mean.to_numpy(np.float64)
    dm = run_df.delta_measured.to_numpy(np.float64)
    out = []
    for name in C.METHODS_POST:
        e = run_df[f"est_{name}"].to_numpy(np.float64)
        de = run_df[f"delta_est_{name}"].to_numpy(np.float64)
        rmse = lambda idx, e=e: float(np.sqrt(np.mean((e[idx] - m[idx]) ** 2)))
        rmse_d = lambda idx, de=de: float(np.sqrt(np.mean((de[idx] - dm[idx]) ** 2)))
        rho_d = lambda idx, de=de: C.spearman(de[idx], dm[idx])[0]
        all_idx = np.arange(len(run_df))
        lo_r, hi_r = C.cluster_boot_ci(fams, rmse, seed=C.SEED)
        lo_d, hi_d = C.cluster_boot_ci(fams, rmse_d, seed=C.SEED + 1)
        lo_s, hi_s = C.cluster_boot_ci(fams, rho_d, seed=C.SEED + 2)
        out.append({
            "method": name, "label": C.METHOD_LABELS[name],
            "n_runs": len(run_df), "n_config_families": len(fams),
            "bias_level": float(np.mean(e - m)),
            "rmse_level": rmse(all_idx), "rmse_level_lo": lo_r, "rmse_level_hi": hi_r,
            "bias_delta": float(np.mean(de - dm)),
            "rmse_delta": rmse_d(all_idx), "rmse_delta_lo": lo_d, "rmse_delta_hi": hi_d,
            "spearman_delta": rho_d(all_idx),
            "spearman_delta_lo": lo_s, "spearman_delta_hi": hi_s,
            "pearson_delta": float(np.corrcoef(de, dm)[0, 1]),
            "population": "eval", "independence": "cluster bootstrap over config families",
        })
    q = pd.DataFrame(out)
    C.write_table(q, "estimator_quality.csv")

    print("\n  estimating each run's measured mean on EVAL (322 runs):")
    print("    representation          bias      RMSE     95% CI (cluster)      "
          "RMSE(delta)  rho(delta)")
    for r in out:
        print(f"    {r['label']:22s} {r['bias_level']:+.4f}  {r['rmse_level']:.5f}  "
              f"[{r['rmse_level_lo']:.5f},{r['rmse_level_hi']:.5f}]  "
              f"{r['rmse_delta']:.5f}      {r['spearman_delta']:+.4f}")

    d = abs(q.set_index("method").loc["original", "rmse_level"]
            - q.set_index("method").loc["linear", "rmse_level"])
    print(f"\n  |RMSE(original) - RMSE(linear)| = {d:.3e}  "
          "(identical estimator by construction)")
    assert d < 1e-12

    best = q[q.method != "original"].sort_values("rmse_level").iloc[0]
    ref = float(q.set_index("method").loc["original", "rmse_level"])
    print(f"  best estimator: {best.label} (RMSE {best.rmse_level:.5f} vs "
          f"original {ref:.5f}, {100*(1-best.rmse_level/ref):+.1f}%)")

    print("\nG4 done.")


if __name__ == "__main__":
    main()
