#!/usr/bin/env python3
"""Phase 4 figures.  Each writes PDF, PNG and the CSV it was drawn from.

    fig1_best_of_n        Experiment A across targets
    fig2_multiobjective   Experiment B across targets
    fig3_predictor        predictor reliability and measurement coverage

Scores are NOT comparable across targets -- different assays, no shared unit --
so no panel puts two targets on one axis.  Every panel is either per-target
(grouped bars within a target) or a unitless quantity (rank, Spearman,
coverage fraction).  The development target is drawn in a distinct style and
labelled, so no reader mistakes it for a held-out enzyme.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from targets import TARGETS  # noqa: E402

OUT = REPO / "results" / "cross_enzyme" / "figures"
RES = REPO / "results" / "cross_enzyme"

COLORS = {"Base": "#9aa3ad", "Mean reward": "#d1655b", "Best-of-N": "#1f6fb4",
          "Scalarization": "#d1655b", "Hypervolume": "#1f6fb4"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "legend.fontsize": 7.2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, stem: str, data: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    data.to_csv(OUT / f"{stem}.csv", index=False)
    plt.close(fig)
    print(f"wrote {OUT.relative_to(REPO)}/{stem}.{{pdf,png,csv}}")


def _grouped(ax, t: pd.DataFrame, methods: list[str], ylabel: str) -> None:
    """One group of bars per target; y is that target's own metric scale."""
    comp = t[t["complete"] == 1].reset_index(drop=True)
    x = np.arange(len(comp))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        vals = comp[m].to_numpy(dtype=float)
        sd = comp[f"{m} sd"].to_numpy(dtype=float)
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=m, color=COLORS[m],
               yerr=np.where(np.isnan(sd), 0.0, sd), capsize=2,
               error_kw={"lw": 0.8})
    labels = []
    for _, r in comp.iterrows():
        n = r["target"].split("_")[0]
        labels.append(f"{n}\n(dev)" if r["development_dataset"] else n)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    top = float(np.nanmax([comp[m].max() for m in methods]))
    ax.set_ylim(0, top * 1.28)
    ax.legend(frameon=False, ncol=len(methods), loc="upper center",
              handlelength=1.2, columnspacing=1.1)


def _wins(agg: pd.DataFrame, exp: str, method: str) -> tuple[int, int, int, int]:
    a_ = agg[(agg["experiment"] == exp) & (agg["method"] == method)]
    al = a_[a_["scope"] == "all_targets"].iloc[0]
    ex = a_[a_["scope"] == "excluding_OXDA"].iloc[0]
    return (int(al["wins"]), int(al["n_targets_complete"]),
            int(ex["wins"]), int(ex["n_targets_complete"]))


def _delta(ax, t: pd.DataFrame, base: str, methods: list[str]) -> None:
    """Gain over the pretrained generator, within each target's own units."""
    comp = t[t["complete"] == 1].reset_index(drop=True)
    x = np.arange(len(comp))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        d = (comp[m].to_numpy(dtype=float) - comp[base].to_numpy(dtype=float))
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, d, w, color=COLORS[m], label=m)
    labels = [r["target"].split("_")[0] + ("\n(dev)" if r["development_dataset"] else "")
              for _, r in comp.iterrows()]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6.6)
    ax.axhline(0, c="#0f172a", lw=0.8)
    ax.set_ylabel("gain over pretrained\n(per-target normalized units)")


def fig1(a) -> None:
    t = pd.read_csv(RES / "best_of_n_results.csv")
    agg = pd.read_csv(RES / "aggregate_statistics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1),
                             gridspec_kw={"width_ratios": [1.75, 1]})
    _grouped(axes[0], t, ["Base", "Mean reward", "Best-of-N"],
             "Expected best-of-10 activity\n(per-target normalized units)")
    axes[0].set_title("a  Per-target discovery", loc="left", fontweight="bold")

    _delta(axes[1], t, "Base", ["Mean reward", "Best-of-N"])
    axes[1].set_title("b  Gain over pretrained", loc="left", fontweight="bold")
    w = _wins(agg, "A_best_of_n", "Best-of-N")
    fig.suptitle("Does optimizing expected best-of-N transfer across enzymes?\n"
                 f"Best-of-N ranks first on {w[0]}/{w[1]} targets "
                 f"({w[2]}/{w[3]} excluding the development target)",
                 fontsize=9, fontweight="bold", y=1.10)
    _save(fig, "fig1_best_of_n", t)


def fig2(a) -> None:
    t = pd.read_csv(RES / "hypervolume_results.csv")
    agg = pd.read_csv(RES / "aggregate_statistics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1),
                             gridspec_kw={"width_ratios": [1.75, 1]})
    _grouped(axes[0], t, ["Base", "Scalarization", "Hypervolume"],
             "Exact expected hypervolume@10\n(per-target normalized units)")
    axes[0].set_title("a  Per-target candidate-set quality", loc="left",
                      fontweight="bold")
    _delta(axes[1], t, "Base", ["Scalarization", "Hypervolume"])
    axes[1].set_title("b  Gain over pretrained", loc="left", fontweight="bold")
    w = _wins(agg, "B_hypervolume", "Hypervolume")
    fig.suptitle("Does distribution-level multi-objective training transfer?\n"
                 f"Hypervolume ranks first on {w[0]}/{w[1]} targets "
                 f"({w[2]}/{w[3]} excluding the development target)",
                 fontsize=9, fontweight="bold", y=1.10)
    _save(fig, "fig2_multiobjective", t)


def fig3(a) -> None:
    """dataset_summary.csv is long: one row per (target, predictor head)."""
    d = pd.read_csv(RES / "dataset_summary.csv")
    act = d[d["is_activity"] == 1].reset_index(drop=True)
    order = list(TARGETS)
    act = act.set_index("target").loc[[t for t in order if t in set(act["target"])]]
    act = act.reset_index()
    names = [t.split("_")[0] for t in act["target"]]
    dev = act["development_dataset"].to_numpy(dtype=bool)
    x = np.arange(len(act))
    cols = np.where(dev, "#0f172a", "#1f6fb4")

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
    fig.subplots_adjust(wspace=0.42)

    # a: every head, so the weak activity heads are visible next to strong
    # abundance heads on the same target.
    tnames = list(act["target"])
    for _, row in d.iterrows():
        if row["target"] not in tnames:
            continue
        xi = tnames.index(row["target"])
        n = int(row["n_assays"])          # centre each target's own heads
        w = 0.8 / n
        k = int(row["head_index"])
        c = "#1f6fb4" if row["is_activity"] == 1 else "#c9ced6"
        axes[0].bar(xi + (k - (n - 1) / 2) * w, float(row["spearman_fold0"]), w,
                    color=c,
                    edgecolor="#0f172a" if row["development_dataset"] else "none",
                    lw=0.7)
    axes[0].axhline(0.5, ls=":", c="#d1655b", lw=1)
    axes[0].set_ylabel("fold-0 test Spearman")
    axes[0].set_title("a  Predictor accuracy per head", loc="left", fontweight="bold")
    axes[0].legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color="#1f6fb4", label="activity head"),
        plt.Rectangle((0, 0), 1, 1, color="#c9ced6", label="other head(s)")],
        frameon=False, loc="upper left", ncol=2, fontsize=6.5,
        handlelength=1.2, columnspacing=1.0)
    axes[0].set_ylim(0, 1.18)

    axes[1].bar(x, act["pct_mutation_space_measured"].to_numpy(dtype=float), color=cols)
    axes[1].set_ylabel("% of the 19L generation\nspace ever measured")
    axes[1].set_title("b  Measurement coverage", loc="left", fontweight="bold")

    axes[2].bar(x, act["n_variants"].to_numpy(dtype=float), color=cols)
    axes[2].set_ylabel("measured variants")
    axes[2].set_title("c  Dataset size", loc="left", fontweight="bold")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n}\n(dev)" if dv else n
                            for n, dv in zip(names, dev)],
                           rotation=45, ha="right", fontsize=6.8)
    fig.suptitle("Predictor reliability and coverage differ sharply across "
                 "targets (outlined = development target)",
                 fontsize=9.5, fontweight="bold", y=1.10)
    _save(fig, "fig3_predictor", d)


FIGS = {"fig1_best_of_n": fig1, "fig2_multiobjective": fig2,
        "fig3_predictor": fig3}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("figures", nargs="*", default=list(FIGS))
    a = ap.parse_args()
    for f in (a.figures or list(FIGS)):
        FIGS[f](a)
