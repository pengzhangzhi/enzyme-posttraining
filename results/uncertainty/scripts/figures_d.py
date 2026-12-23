"""Experiment D figures.  Reads only the exported CSVs, never a checkpoint or
a per-candidate prediction file, so every panel can be rebuilt from what is
committed.

Run:  ./env/bin/python results/uncertainty/scripts/figures_d.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 400,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "legend.frameon": False, "lines.linewidth": 1.6,
})

# Okabe-Ito, colourblind-safe.
COL = {"uniform_reference": "#BBBBBB", "pretrained": "#4D4D4D",
       "mean_activity": "#0072B2", "best_of_n": "#D55E00",
       "uncertainty_best_of_n": "#CC79A7"}
SHORT = {"uniform_reference": "Uniform", "pretrained": "Pretrained",
         "mean_activity": "Expected\nreward", "best_of_n": "Standard\nBest-of-N",
         "uncertainty_best_of_n": "Bayesian\nBest-of-N"}
ORDER = ["uniform_reference", "pretrained", "mean_activity", "best_of_n"]
POP_LABEL = {C.P_HELD: "Held out from the reward predictor\n(fold-0 test, n=1278)",
             C.P_MEASURED: "All measured variants\n(n=6387; reward predictor saw 5109)"}


def save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf + .png")


def load():
    main = pd.read_csv(C.OUT / "main_results.csv")
    cal = pd.read_csv(C.OUT / "calibration.csv")
    return main, cal


def _bars(ax, g, col, sdcol, title, ylabel):
    xs, vals, errs, cols = [], [], [], []
    for i, m in enumerate(ORDER):
        r = g[g.method == m]
        if r.empty or pd.isna(r.iloc[0][col]):
            continue
        xs.append(i)
        vals.append(float(r.iloc[0][col]))
        sd = r.iloc[0].get(sdcol, np.nan)
        errs.append(0.0 if pd.isna(sd) else float(sd))
        cols.append(COL[m])
    ax.bar(xs, vals, yerr=errs, color=cols, width=0.68, capsize=3,
           error_kw=dict(lw=1.0, ecolor="#333333"))
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([SHORT[m] for m in ORDER])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    lo = min(vals) - 3 * (max(max(errs), 1e-4))
    hi = max(vals) + 3 * (max(max(errs), 1e-4))
    pad = 0.25 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)


def figure_D1(main):
    """The headline: predicted gain is large, experimental gain is not.

    Plotted as a change relative to the pretrained generator on a zero-based
    axis, because that difference -- not the absolute level -- is the claim,
    and because predicted and experimental Best@10 sit at different absolute
    levels and cannot share an axis otherwise.  Error bars are across-seed sd
    (n=3); the uniform reference is a single deterministic distribution and so
    has none.
    """
    m = main[(main.level == "method") & (main.availability == "available")]
    methods = [x for x in ORDER if x != "pretrained"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    width = 0.36
    for ax, pop in zip(axes, (C.P_HELD, C.P_MEASURED)):
        g = m[m.population == pop].set_index("method")
        base = g.loc["pretrained"]
        for off, (col, colr, hatch, lab) in enumerate((
                ("predicted_best10_normalized", "#56B4E9", "",
                 "Predicted (fold-0 reward)"),
                ("experimental_best10_normalized", "#000000", "///",
                 "Experimental (measured)"))):
            xs = np.arange(len(methods)) + (off - 0.5) * width
            ys = [float(g.loc[mm, col] - base[col]) for mm in methods]
            es = [0.0 if pd.isna(g.loc[mm].get(col + "_sd", np.nan))
                  else float(g.loc[mm][col + "_sd"]) for mm in methods]
            ax.bar(xs, ys, width=width, yerr=es, capsize=3, label=lab,
                   color="white" if off else colr,
                   edgecolor="#222222" if off else colr,
                   hatch=hatch, lw=0.8,
                   error_kw=dict(lw=1.0, ecolor="#333333"))
        ax.axhline(0, color="#222222", lw=0.9)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([SHORT[mm] for mm in methods])
        ax.set_title(POP_LABEL[pop])
    axes[0].set_ylabel("Best@10 relative to the\npretrained generator")
    axes[0].legend(loc="lower right")
    for ax, L in zip(axes, "ab"):
        ax.text(-0.02, 1.04, L, transform=ax.transAxes, fontweight="bold",
                va="bottom", ha="right")
    fig.suptitle("Predicted gains do not transfer to measurements the reward "
                 "predictor never saw", y=1.03, fontsize=10)
    fig.tight_layout()
    save(fig, "figure_D1_transfer")


def figure_D2(main):
    """Best@N against screening budget, predicted and experimental."""
    m = main[(main.level == "method") & (main.availability == "available")
             & (main.population == C.P_HELD)]
    ns = list(C.N_GRID)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True)
    for ax, (kind, lab) in zip(axes, (
            ("predicted_best{}_normalized", "Predicted Best@N (fold-0 reward)"),
            ("experimental_best{}_normalized", "Experimental Best@N (measured)"))):
        for meth in ORDER:
            r = m[m.method == meth]
            if r.empty:
                continue
            y = [float(r.iloc[0][kind.format(n)]) for n in ns]
            sd = [r.iloc[0].get(kind.format(n) + "_sd", np.nan) for n in ns]
            sd = np.array([0.0 if pd.isna(s) else float(s) for s in sd])
            ax.plot(ns, y, color=COL[meth], marker="o", ms=2.6,
                    label=SHORT[meth].replace("\n", " "))
            if sd.any():
                ax.fill_between(ns, np.array(y) - sd, np.array(y) + sd,
                                color=COL[meth], alpha=0.18, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("screening budget N")
        ax.set_ylabel(lab)
    axes[0].legend(loc="lower right")
    fig.suptitle("Held out from the reward predictor (fold-0 test, n=1278)",
                 y=1.02, fontsize=9.5)
    fig.tight_layout()
    save(fig, "figure_D2_budget")


def figure_D3(cal):
    """Is across-fold disagreement a usable uncertainty signal?"""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    b = cal[(cal.analysis == "uncertainty_bins") & (cal.property == "activity")
            & (cal.bin_index >= 0)]
    for src, colr, mk in (("fold0", "#0072B2", "o"), ("cv", "#D55E00", "s")):
        g = b[b.prediction_source == src].sort_values("bin_index")
        axes[0].plot(g.spread_mean, g.abs_z_error_mean, color=colr, marker=mk,
                     ms=3.2, label=f"{src} (n={int(g.n.sum())})")
        axes[1].plot(g.spread_mean, g.spearman_pred_vs_measured, color=colr,
                     marker=mk, ms=3.2, label=src)
    axes[0].set_xlabel("across-fold spread (decile mean)")
    axes[0].set_ylabel("mean |standardised error|")
    axes[0].set_title("Disagreement tracks error")
    axes[0].legend(loc="upper left")
    axes[1].set_xlabel("across-fold spread (decile mean)")
    axes[1].set_ylabel(r"Spearman($\hat{y}$, measured)")
    axes[1].set_title("Accuracy falls where folds disagree")
    axes[1].axhline(0, color="#999999", lw=0.8, ls=":")

    a = cal[(cal.analysis == "accuracy_vs_confidence")
            & (cal.property == "activity")]
    for src, colr, mk in (("fold0", "#0072B2", "o"), ("cv", "#D55E00", "s")):
        g = a[a.prediction_source == src].sort_values("confident_fraction")
        axes[2].plot(g.confident_fraction, g.spearman_pred_vs_measured,
                     color=colr, marker=mk, ms=3.2, label=src)
    axes[2].set_xlabel("most-confident fraction retained")
    axes[2].set_ylabel(r"Spearman($\hat{y}$, measured)")
    axes[2].set_title("Filtering by confidence\nbuys accuracy")
    for ax, L in zip(axes, "abc"):
        ax.text(-0.02, 1.04, L, transform=ax.transAxes, fontweight="bold",
                va="bottom", ha="right")
    fig.suptitle("Across-fold spread is informative about error, but is itself "
                 "computed from 4 in-sample folds", y=1.04, fontsize=9)
    fig.tight_layout()
    save(fig, "figure_D3_calibration")


def figure_D4(cal):
    """Retrospective LCB selection, with the controls that make it meaningful.

    Plotted as the change relative to kappa=0 (ranking by the predicted score
    alone) so all five budgets share one zero-based axis; the absolute levels
    are in calibration.csv.  The shuffled control is a mean over 50
    permutations with its own +/-1 sd band.
    """
    s = cal[(cal.analysis == "lcb_selection") & (cal.property == "activity")
            & (cal.prediction_source == "fold0")]
    ks = sorted(s.top_k.unique())
    styles = [("spread", "#0072B2", "-", "o", "across-fold spread"),
              ("spread_resid", "#009E73", "--", "^",
               "spread, score-explainable part removed"),
              ("spread_fitted", "#CC79A7", ":", "v",
               "only the score-explainable part"),
              ("shuffled", "#999999", "-.", "s", "spread, shuffled (control)")]
    fig, axes = plt.subplots(1, len(ks), figsize=(7.4, 2.4), sharey=True)
    for ax, k in zip(axes, ks):
        for pen, colr, ls, mk, lab in styles:
            g = s[(s.penalty == pen) & (s.top_k == k)].sort_values("kappa")
            if g.empty:
                continue
            base = float(g[g.kappa == 0].selected_measured_mean.iloc[0])
            y = g.selected_measured_mean.to_numpy() - base
            ax.plot(g.kappa, y, color=colr, ls=ls, marker=mk, ms=3.0, label=lab)
            sd = g.get("selected_measured_mean_sd")
            if sd is not None and sd.notna().any():
                sd = sd.to_numpy()
                ax.fill_between(g.kappa, y - sd, y + sd, color=colr,
                                alpha=0.22, lw=0)
        ax.axhline(0, color="#222222", lw=0.9)
        ax.set_title(f"top {int(k)}")
        ax.set_xlabel(r"$\kappa$")
    axes[0].set_ylabel("change in mean measured\nactivity of the selected set")
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=2, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.20))
    fig.suptitle("Penalising predictor disagreement improves retrospective "
                 "selection on held-out measurements\n"
                 "(fold-0 test split, n=1278; relative to ranking by the "
                 "predicted score alone)", y=1.10, fontsize=9)
    fig.tight_layout()
    save(fig, "figure_D4_lcb_selection")


def main() -> None:
    m, cal = load()
    figure_D1(m)
    figure_D2(m)
    figure_D3(cal)
    figure_D4(cal)


if __name__ == "__main__":
    main()
