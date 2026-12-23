#!/usr/bin/env python3
"""Phase 5 section 9: the four required figures.  PDF + PNG + source CSV each.

    fig1_objective_vs_optimizer   objective choice across optimizers
    fig2_performance_vs_drift     utility against KL from the initial model
    fig3_learning_efficiency      utility against reward observations / compute
    fig4_cross_target             per-target results with uncertainty

Style follows `scripts/cross_enzyme/plot_cross_enzyme.py` so Phase 4 and
Phase 5 figures sit together in one manuscript.  As there, no panel puts two
enzyme targets on a shared reward axis -- scores have no common unit across
proteins.  The controlled-benchmark panels *can* share an axis, because every
landscape's rewards are on [0, 1] by construction; they are still drawn per
landscape rather than averaged, so a method that wins only on average does not
look uniformly good.

The `exact` arm is drawn as a dashed ceiling line, never as a competing bar:
it sees no samples and is not a method.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results" / "baselines"
OUT = RES / "figures"

ARM_LABEL = {
    "uniform": "Uniform", "initial": "Pretrained", "rejection": "Rejection FT",
    "exp_rwr": "Exp. RWR", "reinforce": "REINFORCE", "grpo": "GRPO",
    "ours": "Ours (pos. weighting)", "exact": "Exact gradient (ceiling)",
}
ARM_COLOR = {
    "uniform": "#c9ced6", "initial": "#9aa3ad", "rejection": "#e8a33d",
    "exp_rwr": "#7b5aa6", "reinforce": "#d1655b", "grpo": "#c23b8f",
    "ours": "#1f6fb4", "exact": "#2d2d2d",
}
ARM_MARKER = {"rejection": "s", "exp_rwr": "^", "reinforce": "v",
              "grpo": "D", "ours": "o", "exact": "", "uniform": "x",
              "initial": "P"}
OBJ_LABEL = {"mean_activity": "Expected reward", "best_of_n": "Best-of-$N$",
             "hypervolume": "Hypervolume"}
LANDSCAPES = ("dense", "sparse", "heavy_tail", "correlated",
              "conflicting", "multimodal")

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


# ---------------------------------------------------------------- figure 1
def fig1(summ: pd.DataFrame) -> None:
    """Does changing the objective help under *both* optimizers?"""
    arms = ["reinforce", "ours"]
    objs = ["mean_activity", "best_of_n", "hypervolume"]
    downstream = [("obj_best_of_n", "E[best-of-10 activity]"),
                  ("obj_hypervolume", "E[hypervolume@10]")]
    sub = summ[summ.arm.isin(arms) & summ.objective.isin(objs)]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rows = []
    for ax, (dcol, dname) in zip(axes, downstream):
        x = np.arange(len(objs))
        w = 0.36
        for i, arm in enumerate(arms):
            m = [sub[(sub.arm == arm) & (sub.objective == o)][dcol].mean()
                 for o in objs]
            s = [sub[(sub.arm == arm) & (sub.objective == o)][dcol].sem()
                 for o in objs]
            ax.bar(x + (i - 0.5) * w, m, w, yerr=s, capsize=2,
                   color=ARM_COLOR[arm], label=ARM_LABEL[arm],
                   error_kw={"lw": 0.8})
            for o, mm, ss in zip(objs, m, s):
                rows.append({"downstream_metric": dname, "optimizer": arm,
                             "trained_objective": o, "mean": mm, "sem": ss})
        ax.set_xticks(x)
        ax.set_xticklabels([OBJ_LABEL[o] for o in objs])
        ax.set_xlabel("training objective")
        ax.set_ylabel(dname)
        ax.set_title(dname, fontsize=8.5)
        lo = min(r["mean"] for r in rows if r["downstream_metric"] == dname)
        hi = max(r["mean"] for r in rows if r["downstream_metric"] == dname)
        ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.10 * (hi - lo))
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Objective choice transfers across optimizers "
                 "(controlled categorical benchmark)", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig1_objective_vs_optimizer", pd.DataFrame(rows))


# ---------------------------------------------------------------- figure 2
def fig2(traj: pd.DataFrame) -> None:
    """Utility against distributional drift: who buys value most cheaply."""
    objs = ["best_of_n", "hypervolume"]
    arms = ["rejection", "exp_rwr", "reinforce", "grpo", "ours", "exact"]
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.0), sharex=False)
    rows = []
    for r, obj in enumerate(objs):
        for c, lsc in enumerate(("dense", "conflicting", "multimodal")):
            ax = axes[r, c]
            for arm in arms:
                g = traj[(traj.arm == arm) & (traj.objective == obj)
                         & (traj.landscape == lsc)]
                if g.empty:
                    continue
                p = (g.groupby("step")[["kl_from_init", "objective_value"]]
                       .mean().sort_values("kl_from_init"))
                ax.plot(p["kl_from_init"], p["objective_value"],
                        color=ARM_COLOR[arm], label=ARM_LABEL[arm],
                        lw=1.6 if arm == "ours" else 1.0,
                        ls="--" if arm == "exact" else "-",
                        marker=ARM_MARKER[arm], markersize=2.5,
                        markevery=4, zorder=3 if arm == "ours" else 2)
                for _, q in p.iterrows():
                    rows.append({"objective": obj, "landscape": lsc,
                                 "arm": arm, "kl": q["kl_from_init"],
                                 "objective_value": q["objective_value"]})
            if r == 1:
                ax.set_xlabel("KL$(p\\,\\|\\,p_0)$  (nats)")
            if c == 0:
                ax.set_ylabel(f"{OBJ_LABEL[obj]}\nexact objective value")
            ax.set_title(lsc, fontsize=8.5)
    axes[0, 0].legend(frameon=False, fontsize=6.4, loc="lower right")
    fig.suptitle("Utility versus distributional drift from the pretrained "
                 "model", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig2_performance_vs_drift", pd.DataFrame(rows))


# ---------------------------------------------------------------- figure 3
def fig3(traj: pd.DataFrame) -> None:
    """Learning efficiency: utility per reward observation and per second."""
    arms = ["rejection", "exp_rwr", "reinforce", "grpo", "ours"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rows = []
    for ax, xcol, xlabel in (
            (axes[0], "reward_evals", "reward observations"),
            (axes[1], "train_time_s", "training wall-clock (s)")):
        for arm in arms:
            g = traj[(traj.arm == arm) & (traj.objective == "hypervolume")]
            if g.empty:
                continue
            p = g.groupby("step")[[xcol, "objective_value"]].mean()
            e = g.groupby("step")["objective_value"].sem()
            ax.plot(p[xcol], p["objective_value"], color=ARM_COLOR[arm],
                    label=ARM_LABEL[arm], lw=1.6 if arm == "ours" else 1.0,
                    marker=ARM_MARKER[arm], markersize=2.5, markevery=4)
            ax.fill_between(p[xcol], p["objective_value"] - e,
                            p["objective_value"] + e, color=ARM_COLOR[arm],
                            alpha=0.15, lw=0)
            for st, q in p.iterrows():
                rows.append({"arm": arm, "step": st, xcol: q[xcol],
                             "objective_value": q["objective_value"]})
        ax.set_xlabel(xlabel)
        ax.set_ylabel("E[hypervolume@10] (exact)")
    axes[0].legend(frameon=False, fontsize=6.8, loc="lower right")
    fig.suptitle("Learning efficiency on the hypervolume objective "
                 "(mean over 6 landscapes, 9 replicates)", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig3_learning_efficiency", pd.DataFrame(rows))


# ---------------------------------------------------------------- figure 4
def fig4() -> None:
    """Per-target enzyme results with seed uncertainty."""
    targets = ["OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
               "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN"]
    short = {t: t.split("_")[0] for t in targets}
    methods = ["Uniform random sampling", "Pretrained generator",
               "Expected reward maximization", "Equal-weight scalarization",
               "Max@k / Best-of-N optimization", "Hypervolume fine-tuning"]
    mcol = {"Uniform random sampling": "#c9ced6",
            "Pretrained generator": "#9aa3ad",
            "Expected reward maximization": "#e8a33d",
            "Equal-weight scalarization": "#7b5aa6",
            "Max@k / Best-of-N optimization": "#1f6fb4",
            "Hypervolume fine-tuning": "#2a9d6f"}
    mshort = {"Uniform random sampling": "Uniform",
              "Pretrained generator": "Pretrained",
              "Expected reward maximization": "Mean reward",
              "Equal-weight scalarization": "Scalarization",
              "Max@k / Best-of-N optimization": "Max@k",
              "Hypervolume fine-tuning": "Hypervolume FT"}

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2))
    rows = []
    for ax, (key, name) in zip(axes, [
            ("best_of_n", "Expected Best-of-10 activity"),
            ("hypervolume", "Expected Hypervolume@10")]):
        t = pd.read_csv(RES / f"cross_enzyme_{key}.csv").set_index("method")
        x = np.arange(len(targets))
        w = 0.8 / len(methods)
        for i, m in enumerate(methods):
            v = np.array([t.loc[m, tg] if m in t.index else np.nan
                          for tg in targets], dtype=float)
            sd = np.array([t.loc[m, f"{tg}_sd"] if m in t.index else np.nan
                           for tg in targets], dtype=float)
            ax.bar(x + (i - (len(methods) - 1) / 2) * w, v, w,
                   yerr=np.nan_to_num(sd), capsize=1.5, color=mcol[m],
                   label=mshort[m], error_kw={"lw": 0.7})
            for tg, vv, ss in zip(targets, v, sd):
                rows.append({"metric": name, "target": tg, "method": m,
                             "mean": vv, "sd": ss})
        ax.set_xticks(x)
        ax.set_xticklabels([short[t] + ("\n(dev.)" if t == "OXDA_RHOTO" else "")
                            for t in targets])
        ax.set_ylabel(name)
        ax.set_ylim(bottom=min(np.nanmin([r["mean"] for r in rows
                                          if r["metric"] == name]) * 0.95, 0.38))
        ax.set_title(name + "  (predictor units; not comparable across targets)",
                     fontsize=8.5)
    axes[0].legend(frameon=False, ncol=3, fontsize=6.8, loc="upper center",
                   bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    _save(fig, "fig4_cross_target", pd.DataFrame(rows))


def main() -> None:
    summ = pd.read_csv(RES / "benchmark_summary.csv")
    traj = pd.read_csv(RES / "benchmark_trajectories.csv")
    fig1(summ)
    fig2(traj)
    fig3(traj)
    fig4()


if __name__ == "__main__":
    main()
