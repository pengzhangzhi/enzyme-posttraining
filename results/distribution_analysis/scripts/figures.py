"""Build every figure in `results/distribution_analysis/figures/`.

Reads **only** the aggregated tables in `../tables/`.  Nothing here touches a
run directory, a checkpoint or a per-candidate file, which is the point: the
exported tables are sufficient to reconstruct every panel.

Usage:  ./env/bin/python results/distribution_analysis/scripts/figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
TABLES, FIGS = HERE / "tables", HERE / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Okabe-Ito: safe under deuteranopia, protanopia and tritanopia, and still
# distinguishable in greyscale.  (The repository's older `plot_results.py`
# uses a red/green pair; this analysis does not, per the figure brief.)
C = {
    "pretrained": "#4D4D4D",
    "mean_activity": "#0072B2",
    "best_of_n": "#D55E00",
    "scalarized": "#009E73",
    "hypervolume": "#CC79A7",
    "activity_ceiling": "#999999",
    "candidate_space_uniform": "#BBBBBB",
}
LBL = {
    "pretrained": "Pretrained",
    "mean_activity": "Mean reward",
    "best_of_n": "Best-of-$N$",
    "scalarized": "Scalarization (0.5/0.5)",
    "hypervolume": "Hypervolume",
    "activity_ceiling": "Reachable ceiling",
    "candidate_space_uniform": "Uniform over candidates",
}
DEV = "OXDA_RHOTO"
TARGETS = ["OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
           "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN"]
MATCHED = (42, 43, 44)

# Six-target qualitative palette, also Okabe-Ito (yellow dropped: too low
# contrast on white).  Never leave target colours to the matplotlib default
# cycle -- it is not colourblind-safe and it collides with the method colours.
TC = dict(zip(TARGETS, ["#0072B2", "#D55E00", "#009E73",
                        "#CC79A7", "#56B4E9", "#E69F00"]))
SHORT = {t: t.replace("_HUMAN", "").replace("_RHOTO", "") for t in TARGETS}

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 400, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "lines.solid_capstyle": "round",
})


def load():
    return (pd.read_csv(TABLES / "reward_summary.csv"),
            pd.read_csv(TABLES / "budget_curves.csv"),
            pd.read_csv(TABLES / "reward_histograms.csv"),
            pd.read_csv(TABLES / "reward_ccdf.csv"),
            pd.read_csv(TABLES / "joint_histograms.csv"),
            pd.read_csv(TABLES / "joint_summary.csv"))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf and .png")


def matched(df, methods, target=None, prop=None):
    m = df[df.method.isin(methods) & df.seed.isin(MATCHED)]
    if target is not None:
        m = m[m.target == target]
    if prop is not None:
        m = m[m["property"] == prop]
    return m


def band(ax, x, mat, color, label, ls="-"):
    """Mean across seeds with a min-max band."""
    mu = mat.mean(axis=0)
    ax.plot(x, mu, ls, color=color, lw=1.6, label=label, zorder=3)
    if mat.shape[0] > 1:
        ax.fill_between(x, mat.min(axis=0), mat.max(axis=0),
                        color=color, alpha=0.18, lw=0, zorder=2)
    return mu


def ccdf_mat(ccdf, target, method):
    g = matched(ccdf, [method], target, "activity")
    piv = g.pivot_table(index="seed", columns="threshold", values="ccdf")
    return piv.columns.to_numpy(), piv.to_numpy()


def budget_mat(budget, target, method, col):
    g = budget[(budget.target == target) & (budget.method == method)
               & budget.seed.isin(MATCHED)]
    piv = g.pivot_table(index="seed", columns="N", values=col)
    return piv.columns.to_numpy(), piv.to_numpy()


def ref_curve(budget, target, method, col):
    g = budget[(budget.target == target) & (budget.method == method)]
    g = g.sort_values("N")
    return g.N.to_numpy(), g[col].to_numpy()


# ------------------------------------------------------------- Figure A

def figure_A(ccdf, budget, summary):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

    # Linear y, deliberately: the mean-for-tail trade shows up as a single
    # crossing at Pr ~ 0.8, which a log axis squeezes into an invisible sliver
    # at the top of the panel.  The far tail is the job of panel (b).
    ax = axes[0]
    for m in ("pretrained", "mean_activity", "best_of_n"):
        x, mat = ccdf_mat(ccdf, DEV, m)
        band(ax, x, mat, C[m], LBL[m])
    xx, mb = ccdf_mat(ccdf, DEV, "best_of_n")
    _, mm = ccdf_mat(ccdf, DEV, "mean_activity")
    d = mb.mean(axis=0) - mm.mean(axis=0)
    sign = np.sign(d)
    cross = xx[np.flatnonzero((sign[:-1] < 0) & (sign[1:] > 0)) + 1]
    if cross.size:
        ax.axvline(cross[0], ls=":", lw=1.1, color="#555555", zorder=1)
        ax.annotate(f"crossing\n$a$={cross[0]:.2f}", xy=(cross[0], 0.55),
                    xytext=(cross[0] + 0.07, 0.72), fontsize=7, color="#555555",
                    arrowprops=dict(arrowstyle="-", lw=0.7, color="#555555"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("normalised predicted activity $a$")
    ax.set_ylabel(r"$\Pr[\,A > a\,]$")
    ax.set_title("(a)  Learned reward distribution (CCDF)", loc="left")
    ax.legend(loc="upper right")

    ax = axes[1]
    for m in ("pretrained", "mean_activity", "best_of_n"):
        x, mat = budget_mat(budget, DEV, m, "exact_expected_max_activity")
        band(ax, x, mat, C[m], LBL[m])
    x, y = ref_curve(budget, DEV, "activity_ceiling", "exact_expected_max_activity")
    ax.plot(x, y, ls=":", color=C["activity_ceiling"], lw=1.4,
            label=LBL["activity_ceiling"], zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("screening budget $N$")
    ax.set_ylabel(r"$\mathbb{E}[\max_{i \leq N} A_i]$")
    ax.set_title("(b)  Expected best reward vs budget", loc="left")
    ax.legend(loc="lower right")

    fig.suptitle(f"Best-of-$N$ vs mean-reward post-training — {DEV} "
                 "(exact, over the complete $19L$ candidate space)",
                 fontsize=9, y=1.04)
    save(fig, "figure_A_reward_distribution")


# ------------------------------------------------------------- Figure B

def figure_B(jhist, jsummary):
    methods = ("pretrained", "scalarized", "hypervolume")
    sub = jhist[(jhist.target == DEV) & (jhist.method.isin(methods))
                & (jhist.seed == 42)]
    nb = int(max(sub.activity_bin.max(), sub.property2_bin.max())) + 1
    grids = {}
    for m in methods:
        g = np.zeros((nb, nb))
        s = sub[sub.method == m]
        g[s.activity_bin, s.property2_bin] = s.probability_mass
        grids[m] = g
    vmax = max(g.max() for g in grids.values())
    vmin = 1e-7

    fig, axes = plt.subplots(1, 4, figsize=(8.4, 2.5),
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.055]})
    for ax, m in zip(axes[:3], methods):
        im = ax.imshow(grids[m].T, origin="lower", extent=(0, 1, 0, 1),
                       cmap="magma_r", norm=LogNorm(vmin=vmin, vmax=vmax),
                       aspect="equal", interpolation="nearest")
        ax.set_title(LBL[m], loc="left", color=C[m])
        ax.set_xlabel("normalised activity")
        ax.grid(False)
    axes[0].set_ylabel("normalised expression")
    for ax in axes[1:3]:
        ax.set_yticklabels([])
    cb = fig.colorbar(im, cax=axes[3])
    cb.set_label("probability mass per bin", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle(f"Joint distribution over the two predicted properties — {DEV}"
                 "  (shared bins, shared log colour scale, seed 42)",
                 fontsize=9, y=1.06)
    save(fig, "figure_B_joint_panels")


# ------------------------------------------------------------- Figure C

def _delta_vs_budget(ax, budget, meth_a, meth_b, col, ylabel, title):
    """Delta(meth_a - meth_b) vs N, one line per target.

    N=1 *is* the mean, so a curve that starts below zero and rises is direct
    evidence of a mean-for-tail trade.
    """
    for t in TARGETS:
        x, ma = budget_mat(budget, t, meth_a, col)
        _, mb = budget_mat(budget, t, meth_b, col)
        ax.plot(x, ma.mean(axis=0) - mb.mean(axis=0), "-o", ms=2.6, lw=1.3,
                color=TC[t], label=SHORT[t],
                zorder=3 if t == DEV else 2)
    ax.axhline(0, ls="--", lw=1, color="#777777", zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("screening budget $N$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")


def figure_C(ccdf, budget, summary, jsummary):
    """The compact main-text figure.  Panel choice is justified in findings.md."""
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=0.66, wspace=0.34)

    # (a) CCDF on a LINEAR axis: the crossing lives near Pr ~ 0.8 and a log
    # axis would compress it to nothing.  This panel is the mechanism.
    ax = fig.add_subplot(gs[0, 0])
    for m in ("pretrained", "mean_activity", "best_of_n"):
        x, mat = ccdf_mat(ccdf, DEV, m)
        band(ax, x, mat, C[m], LBL[m])
    xx, mb = ccdf_mat(ccdf, DEV, "best_of_n")
    _, mm = ccdf_mat(ccdf, DEV, "mean_activity")
    d = mb.mean(axis=0) - mm.mean(axis=0)
    sign = np.sign(d)
    cross = xx[np.flatnonzero((sign[:-1] < 0) & (sign[1:] > 0)) + 1]
    if cross.size:
        ax.axvline(cross[0], ls=":", lw=1.1, color="#555555", zorder=1)
        ax.annotate("mass moves\nright of here", xy=(cross[0], 0.50),
                    xytext=(cross[0] + 0.06, 0.70), fontsize=6.8,
                    color="#555555",
                    arrowprops=dict(arrowstyle="-", lw=0.7, color="#555555"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("normalised predicted activity $a$")
    ax.set_ylabel(r"$\Pr[\,A > a\,]$")
    ax.set_title("(a)  Reward CCDF (OXDA)", loc="left")
    ax.legend(loc="lower left")

    # (b) RQ1 decomposition.
    ax = fig.add_subplot(gs[0, 1])
    _delta_vs_budget(ax, budget, "best_of_n", "mean_activity",
                     "exact_expected_max_activity",
                     r"$\Delta\,\mathbb{E}[\max_{i\leq N} A_i]$",
                     "(b)  Best-of-$N$ $-$ mean reward")
    ax.legend(ncol=2, loc="lower right", fontsize=6.2, handlelength=1.2,
              columnspacing=0.9, handletextpad=0.5)

    # (c) RQ2 decomposition, deliberately the same construction as (b).
    ax = fig.add_subplot(gs[1, 0])
    _delta_vs_budget(ax, budget, "hypervolume", "scalarized",
                     "exact_expected_hypervolume",
                     r"$\Delta\,\mathbb{E}[\mathrm{HV}_N]$",
                     "(c)  Hypervolume $-$ scalarization")

    # (d) The control that matters: best-of-N never sees property 2, yet it
    # recovers much of hypervolume's advantage on hypervolume's own metric.
    ax = fig.add_subplot(gs[1, 1])
    order = ("mean_activity", "scalarized", "best_of_n", "hypervolume")
    xs = np.arange(len(TARGETS))
    w = 0.20

    def hv10(t, m):
        return budget[(budget.target == t) & (budget.method == m)
                      & (budget.N == 10) & budget.seed.isin(MATCHED)
                      ]["exact_expected_hypervolume"].mean()

    # Gain over the pretrained model, so the bars start at a true zero.
    base = {t: budget[(budget.target == t) & (budget.method == "pretrained")
                      & (budget.N == 10)]["exact_expected_hypervolume"].mean()
            for t in TARGETS}
    for k, m in enumerate(order):
        vals = [hv10(t, m) - base[t] for t in TARGETS]
        ax.bar(xs + (k - 1.5) * w, vals, w, color=C[m],
               label="Best-of-$N$ (single-obj.)" if m == "best_of_n" else LBL[m],
               edgecolor="white", linewidth=0.3,
               hatch="///" if m == "best_of_n" else None)
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[t] for t in TARGETS], rotation=30, ha="right")
    ax.set_ylabel(r"$\mathbb{E}[\mathrm{HV}_{10}]$ $-$ pretrained")
    ax.set_title("(d)  A single-objective control on the HV metric", loc="left")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02),
              fontsize=5.9, handlelength=1.1, columnspacing=0.8,
              handletextpad=0.4)

    save(fig, "figure_C_main")


# -------------------------------------------------------- supplementary

def figure_S1(ccdf):
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 4.8), sharex=True, sharey=True)
    for ax, t in zip(axes.ravel(), TARGETS):
        for m in ("pretrained", "mean_activity", "best_of_n"):
            x, mat = ccdf_mat(ccdf, t, m)
            band(ax, x, mat, C[m], LBL[m])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_title(t, loc="left", fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("normalised predicted activity $a$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\Pr[\,A > a\,]$")
    axes[0, 0].legend(loc="upper right", fontsize=6.8)
    fig.suptitle("Reward CCDF, all six targets (mean over seeds 42-44, min-max band)",
                 fontsize=9, y=0.98)
    save(fig, "figure_S1_ccdf_all_targets")


def figure_S4(ccdf):
    """The crossing itself, as a difference, on every target."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharex=True)
    pairs = [("best_of_n", "mean_activity", "Best-of-$N$ $-$ mean reward"),
             ("hypervolume", "scalarized", "Hypervolume $-$ scalarization")]
    for ax, (ma, mb, title) in zip(axes, pairs):
        for t in TARGETS:
            x, A = ccdf_mat(ccdf, t, ma)
            _, B = ccdf_mat(ccdf, t, mb)
            ax.plot(x, A.mean(axis=0) - B.mean(axis=0), lw=1.4,
                    color=TC[t], label=SHORT[t])
        ax.axhline(0, ls="--", lw=1, color="#777777")
        ax.set_xlim(0, 1)
        ax.set_xlabel("normalised predicted activity $a$")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel(r"$\Delta\,\Pr[\,A > a\,]$")
    axes[0].legend(ncol=2, loc="lower right", fontsize=6.5, handlelength=1.2)
    fig.suptitle("Where the probability mass moves (activity marginal, both panels): "
                 "a single crossing on every target\nnegative through the middle of "
                 "the reward range, positive in the upper tail", fontsize=8.8, y=1.10)
    save(fig, "figure_S4_ccdf_difference")


def figure_S2(budget):
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 4.8), sharex=True)
    for ax, t in zip(axes.ravel(), TARGETS):
        for m in ("pretrained", "mean_activity", "best_of_n"):
            x, mat = budget_mat(budget, t, m, "exact_expected_max_activity")
            band(ax, x, mat, C[m], LBL[m])
        x, y = ref_curve(budget, t, "activity_ceiling", "exact_expected_max_activity")
        ax.plot(x, y, ls=":", lw=1.3, color=C["activity_ceiling"],
                label=LBL["activity_ceiling"])
        ax.set_xscale("log")
        ax.set_title(t, loc="left", fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("screening budget $N$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\mathbb{E}[\max_{i\leq N} A_i]$")
    axes[0, 0].legend(loc="lower right", fontsize=6.8)
    fig.suptitle("Expected best predicted activity vs screening budget, all six targets",
                 fontsize=9, y=0.98)
    save(fig, "figure_S2_budget_all_targets")


def figure_S3(jhist):
    methods = ("pretrained", "scalarized", "hypervolume")
    fig, axes = plt.subplots(len(TARGETS), 3, figsize=(6.6, 2.05 * len(TARGETS)))
    for row, t in enumerate(TARGETS):
        sub = jhist[(jhist.target == t) & jhist.method.isin(methods)
                    & (jhist.seed == 42)]
        nb = int(max(sub.activity_bin.max(), sub.property2_bin.max())) + 1
        grids = {}
        for m in methods:
            g = np.zeros((nb, nb))
            s = sub[sub.method == m]
            g[s.activity_bin, s.property2_bin] = s.probability_mass
            grids[m] = g
        vmax = max(g.max() for g in grids.values())
        for col, m in enumerate(methods):
            ax = axes[row, col]
            im = ax.imshow(grids[m].T, origin="lower", extent=(0, 1, 0, 1),
                           cmap="magma_r", norm=LogNorm(vmin=1e-7, vmax=vmax),
                           aspect="equal", interpolation="nearest")
            ax.grid(False)
            ax.tick_params(labelsize=6)
            if row == 0:
                ax.set_title(LBL[m], loc="left", fontsize=8, color=C[m])
            if col == 0:
                ax.set_ylabel(f"{t}\nproperty 2", fontsize=7)
            else:
                ax.set_yticklabels([])
            if row == len(TARGETS) - 1:
                ax.set_xlabel("normalised activity", fontsize=7)
        fig.colorbar(im, ax=axes[row, :].tolist(), fraction=0.025, pad=0.02
                     ).ax.tick_params(labelsize=6)
    fig.suptitle("Joint objective distributions, all six targets "
                 "(per-target shared bins and colour scale, seed 42)",
                 fontsize=9, y=0.995)
    save(fig, "figure_S3_joint_all_targets")


def main():
    summary, budget, hist, ccdf, jhist, jsummary = load()
    figure_A(ccdf, budget, summary)
    figure_B(jhist, jsummary)
    figure_C(ccdf, budget, summary, jsummary)
    figure_S1(ccdf)
    figure_S2(budget)
    figure_S3(jhist)
    figure_S4(ccdf)


if __name__ == "__main__":
    main()
