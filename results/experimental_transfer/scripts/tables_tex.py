"""Manuscript tables for Experiment E.

Reads only the exported aggregate CSVs.  CSVs keep full precision; these
tables round to three decimal places, per the brief.

  main_tables.tex      the three tables that carry the argument
  appendix_tables.tex  supporting detail
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common_e as C

F3 = lambda v: "--" if (v is None or (isinstance(v, float) and not np.isfinite(v))) \
    else f"{v:.3f}"


def header(caption: str, label: str, colspec: str, head: str) -> list[str]:
    return [r"\begin{table}[t]", r"\centering", r"\small",
            rf"\caption{{{caption}}}", rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", head, r"\midrule"]


def footer() -> list[str]:
    return [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]


def table_transfer() -> list[str]:
    """The headline: transfer of predicted gains, by screening budget."""
    pc = pd.read_csv(C.TABLES / "paired_changes.csv")
    bt = pd.read_csv(C.TABLES / "budget_transfer.csv")
    out = header(
        "Transfer of predicted gains to experimental measurement, by screening "
        "budget. Each row pools the 322 frozen OXDA runs; $\\Delta$ is the "
        "change from the pretrained generator, taken within scale. "
        "$\\rho$ is the Spearman correlation between a run's predicted gain and "
        "its measured gain, with a bootstrap 95\\% CI over runs. "
        "At $N=1000$ the predicted metric is at the population ceiling for "
        "99\\% of runs, so $\\rho$ there is not interpretable.",
        "tab:e-transfer", "rrrrrl",
        r"$N$ & mean $\Delta$ pred. & mean $\Delta$ exp. & SD $\Delta$ exp. "
        r"& $\rho$ & 95\% CI \\")
    for n in sorted(pc.N.unique()):
        g = pc[(pc.population == C.P_HELD) & (pc.N == n)]
        x = g.delta_predicted.to_numpy(float)
        y = g.delta_experimental.to_numpy(float)
        rho, _ = C.spearman(x, y)
        lo, hi = C.boot_ci_pair(x, y, lambda a, b: C.spearman(a, b)[0],
                                n_boot=2000, seed=7)
        sat = bt[(bt.population == C.P_HELD) & (bt.N == n)
                 & (bt.run != "uniform_reference")].predicted_at_population_ceiling.mean()
        mark = r"$^{\dagger}$" if sat > 0.5 else ""
        out.append(f"{n} & {F3(x.mean())} & {F3(y.mean())} & {F3(y.std())} & "
                   f"{F3(rho)}{mark} & [{F3(lo)}, {F3(hi)}] \\\\")
    out += [r"\midrule",
            r"\multicolumn{6}{l}{\footnotesize $^{\dagger}$ predicted metric "
            r"saturated; correlation not interpretable.} \\"]
    return out + footer()


def table_tail() -> list[str]:
    """Tail reliability against the correlation-matched null."""
    nl = pd.read_csv(C.TABLES / "tail_null_reference.csv")
    g = nl[(nl.prediction_source == "fold0") & (nl.property == "activity")]
    out = header(
        "Upper-tail reliability of the reward predictor on its held-out split "
        "($n=1278$, activity), against a Gaussian-copula null matched to the "
        "same global Spearman. The null is tail-neutral by construction, so "
        "a value outside its 95\\% interval is a tail effect that the global "
        "correlation does not explain.",
        "tab:e-tail", "lrrrc",
        r"Statistic & observed & null mean & null 95\% interval & outside? \\")
    rows = [("spearman_global", "Spearman, all"),
            ("spearman_pred_top_q0.5", "Spearman, top 50\\%"),
            ("spearman_pred_top_q0.75", "Spearman, top 25\\%"),
            ("spearman_pred_top_q0.9", "Spearman, top 10\\%"),
            ("recall_at_10", "Recall@10"),
            ("recall_at_50", "Recall@50"),
            ("recall_at_100", "Recall@100"),
            ("signed_resid_decile_10", "Signed residual, top decile")]
    for stat, lab in rows:
        r = g[g.statistic == stat]
        if r.empty:
            continue
        r = r.iloc[0]
        mark = r"\textbf{yes}" if r.outside_null_interval else "no"
        out.append(f"{lab} & {F3(r.observed)} & {F3(r.null_mean)} & "
                   f"[{F3(r.null_ci_lo)}, {F3(r.null_ci_hi)}] & {mark} \\\\")
    return out + footer()


def table_trajectory() -> list[str]:
    ds = pd.read_csv(C.TABLES / "distribution_shift.csv")
    num = ds.select_dtypes("number").drop(columns=["step"], errors="ignore")
    a = num.groupby(ds.step).mean()
    out = header(
        "Distribution shift and transfer over training, averaged across the "
        "eight frozen runs that kept numbered snapshots (hypervolume "
        "objective, $\\eta=60$). Predicted and measured columns are on "
        "separate scales and are never differenced. Step 0 is the pretrained "
        "model; nothing is interpolated between snapshots.",
        "tab:e-trajectory", "rrrrrr",
        r"step & KL from init & eff.\ support & pred.\ Best@10 "
        r"& exp.\ Best@10 & exp.\ Best@1000 \\")
    for s in a.index:
        r = a.loc[s]
        out.append(f"{int(s)} & {F3(r.kl_from_init_nats)} & "
                   f"{r.effective_support_size:.0f} & "
                   f"{F3(r.predicted_best_at_10_fullspace)} & "
                   f"{F3(r.experimental_best_at_10_heldout)} & "
                   f"{F3(r.experimental_best_at_1000_heldout)} \\\\")
    return out + footer()


def table_uncertainty() -> list[str]:
    rel = pd.read_csv(C.TABLES / "uncertainty_reliability.csv")
    g = rel[(rel.property == "activity") & (rel.analysis == "spread_vs_abs_error")]
    out = header(
        "Reliability of across-fold disagreement as an error signal, "
        "Spearman against $|z$ error$|$. `Partial' conditions on the "
        "predicted score; the two controls are the spread's least-squares fit "
        "on the score (which carries no information the score does not) and "
        "the spread permuted across variants. Across-fold spread is "
        "cross-validation variability, not epistemic uncertainty: no measured "
        "variant has a fully out-of-sample spread.",
        "tab:e-uncertainty", "lrr",
        r"Penalty & reward predictor, held out & cross-validated held out \\")
    rows = [("spread", "Spread"),
            ("partial_given_score", "Partial, given score"),
            ("spread_residual_of_score", "Spread residual of score"),
            ("spread_fitted_on_score", "Fitted on score (control)"),
            ("shuffled_control", "Shuffled (control)")]
    for v, lab in rows:
        a = g[(g.prediction_source == "fold0") & (g.variant == v)]
        b = g[(g.prediction_source == "cv") & (g.variant == v)]
        out.append(f"{lab} & {F3(a.value.iloc[0]) if not a.empty else '--'} & "
                   f"{F3(b.value.iloc[0]) if not b.empty else '--'} \\\\")
    out.append(r"\midrule")
    out.append(r"$n$ & 1278 & 6387 \\")
    return out + footer()


def table_decomposition() -> list[str]:
    dec = pd.read_csv(C.TABLES / "error_decomposition.csv")
    sub = dec[(dec.scaling == "minmax") & (dec.method == "best_of_n")]
    piv = sub.pivot_table(index="region", columns="N", values="contribution_share")
    out = header(
        "Share of the predicted-minus-measured gap contributed by each region "
        "of the reward axis, for the Best-of-N run on the held-out split "
        "(min-max scaling). Region 1 is the lowest activity. As the screening "
        "budget grows the discrepancy migrates into the upper tail, following "
        "the sensitivity weight $N F(r)^{N-1}$.",
        "tab:e-decomposition", "rrrrr",
        r"region & $N=1$ & $N=10$ & $N=100$ & $N=1000$ \\")
    for r in piv.index:
        out.append(f"{int(r)} & " + " & ".join(F3(piv.loc[r, n])
                                               for n in (1, 10, 100, 1000)) + r" \\")
    return out + footer()


def table_accuracy_by_split() -> list[str]:
    acc = pd.read_csv(C.TABLES / "predictor_accuracy.csv")
    g = acc[(acc.statistic == "spearman") & (acc.scope == "global")]
    out = header(
        "Global agreement between prediction and measurement, by prediction "
        "source and population. The reward predictor's accuracy on data it "
        "was fitted on is not a valid estimate of its accuracy in discovery.",
        "tab:e-accuracy", "llrrl",
        r"source & population & $n$ & Spearman & independence \\")
    for _, r in g.iterrows():
        out.append(f"{r.prediction_source} & {r.population.replace('_', chr(92)+'_')} & "
                   f"{int(r.n)} & {F3(r.value)} & {r.independence} \\\\")
    return out + footer()


def table_regions_quantile() -> list[str]:
    dec = pd.read_csv(C.TABLES / "error_decomposition.csv")
    sub = dec[(dec.scaling == "quantile") & (dec.method == "best_of_n")]
    piv = sub.pivot_table(index="region", columns="N", values="contribution_share")
    out = header(
        "As Table~\\ref{tab:e-decomposition} but under the population-quantile "
        "scaling, in which prediction and measurement have identical marginals "
        "by construction. The total gap is scaling-dependent; the migration "
        "of the discrepancy into the upper tail is not.",
        "tab:e-decomposition-q", "rrrrr",
        r"region & $N=1$ & $N=10$ & $N=100$ & $N=1000$ \\")
    for r in piv.index:
        out.append(f"{int(r)} & " + " & ".join(F3(piv.loc[r, n])
                                               for n in (1, 10, 100, 1000)) + r" \\")
    return out + footer()


def table_by_algorithm() -> list[str]:
    pc = pd.read_csv(C.TABLES / "paired_changes.csv")
    g = pc[(pc.population == C.P_HELD) & (pc.N == 10)]
    out = header(
        "Change in predicted and experimental Best@10 relative to the "
        "pretrained generator, grouped by training algorithm and by discovery "
        "objective (held-out split). No algorithm and no objective converts a "
        "predicted gain into a measured one.",
        "tab:e-by-method", "lrrrr",
        r"grouping & runs & mean $\Delta$ pred. & mean $\Delta$ exp. & SD $\Delta$ exp. \\")
    for key in ("algorithm", "objective"):
        out.append(rf"\multicolumn{{5}}{{l}}{{\emph{{by {key}}}}} \\")
        t = g.groupby(key).agg(n=("run", "size"),
                               dp=("delta_predicted", "mean"),
                               de=("delta_experimental", "mean"),
                               sd=("delta_experimental", "std"))
        for k, r in t.iterrows():
            out.append(f"\\quad {str(k).replace('_', chr(92)+'_')} & {int(r.n)} & "
                       f"{F3(r.dp)} & {F3(r.de)} & {F3(r.sd)} \\\\")
    return out + footer()


def main() -> None:
    main_tex = (table_transfer() + table_tail() + table_trajectory())
    app_tex = (table_uncertainty() + table_decomposition()
               + table_accuracy_by_split() + table_regions_quantile()
               + table_by_algorithm())

    for name, lines in (("main_tables.tex", main_tex),
                        ("appendix_tables.tex", app_tex)):
        path = C.OUT / name
        path.write_text("% Generated by results/experimental_transfer/scripts/"
                        "tables_tex.py -- do not edit by hand.\n"
                        + "\n".join(lines) + "\n")
        print(f"wrote {path.relative_to(C.REPO)}  ({len(lines)} lines)")


if __name__ == "__main__":
    main()
