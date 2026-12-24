#!/usr/bin/env python3
"""Phase 6 figures.  PDF + PNG + the source CSV behind each panel.

    fig1_objective_vs_algorithm   the objective x algorithm factorial
    fig2_performance_vs_drift     utility against KL from the pretrained model
    fig3_effect_decomposition     objective effect vs algorithm effect, with CIs
    fig4_cross_target             per-target results with uncertainty
    fig5_computational_cost       reward evaluations vs gradient evaluations

Style follows scripts/baselines/plot_baselines.py so Phase 4, 5 and 6 figures
sit together in one manuscript.  Two rules carried over and one added:

* No panel puts two enzyme targets on a shared reward axis -- the assay scores
  have no common unit across proteins.  Cross-target panels are faceted.
* Nothing is averaged across targets; aggregates are ranks and win counts.
* **The algorithm main effect is drawn in all three readings** (cancelling,
  non-cancelling, worst-objective), because the cancelling one is the figure
  that made Phase 5's ratio look larger than it is.

    ./env/bin/python scripts/benchmark/plot_benchmark.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results" / "benchmark"
OUT = RES / "figures"

ALG_LABEL = {"uniform": "Uniform", "pretrained": "Pretrained",
             "rejection": "Rejection FT", "dpo": "DPO (ours, DPO-style)",
             "reinforce": "REINFORCE", "grpo": "GRPO",
             "affine_rwr": "Affine RWR (ours)"}
ALG_COLOR = {"uniform": "#c9ced6", "pretrained": "#9aa3ad",
             "rejection": "#e8a33d", "dpo": "#7b5aa6",
             "reinforce": "#d1655b", "grpo": "#c23b8f",
             "affine_rwr": "#1f6fb4"}
ALG_MARKER = {"rejection": "s", "dpo": "^", "reinforce": "v", "grpo": "D",
              "affine_rwr": "o", "uniform": "x", "pretrained": "P"}
OBJ_LABEL = {"mean_activity": "Individual reward", "best_of_n": "Best-of-$N$",
             "scalarized": "Scalarization", "hypervolume": "Hypervolume",
             "-": "reference"}
OBJ_HATCH = {"mean_activity": "", "best_of_n": "///",
             "scalarized": "", "hypervolume": "///"}
TARGETS = ("OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
           "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN")
SHORT = {"OXDA_RHOTO": "OXDA*", "CP2C9_HUMAN": "CP2C9", "HXK4_HUMAN": "HXK4",
         "PTEN_HUMAN": "PTEN", "VKOR1_HUMAN": "VKOR1", "SRC_HUMAN": "SRC"}
BLOCKS = (("best_of_10", "expected_max_activity_N10",
           ("mean_activity", "best_of_n"), r"$\mathbb{E}$[best-of-10 activity]"),
          ("hypervolume_10", "expected_hypervolume_N10",
           ("scalarized", "hypervolume"), r"$\mathbb{E}$[hypervolume@10]"))
ALGS = ("rejection", "dpo", "reinforce", "grpo", "affine_rwr")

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
    print(f"wrote results/benchmark/figures/{stem}.{{pdf,png,csv}}")


def _enzyme() -> pd.DataFrame:
    f = RES / "enzyme_per_run.csv"
    if not f.exists():
        return pd.DataFrame()
    d = pd.read_csv(f)
    return d[d.variant == "primary"]


# ---------------------------------------------------------------- figure 1


def fig1(df: pd.DataFrame) -> None:
    """Paired per-target effects: objective switch, and algorithm contrast.

    An earlier version of this figure plotted levels averaged over the six
    targets.  That is exactly what the protocol forbids: the six assay scores
    are log-ratios with no shared scale, so their mean is not a quantity.  It
    also made every bar look alike, because a 0.01 effect is invisible on an
    axis that has to span 0.4 to 0.8 of pooled, incommensurable levels.

    This version plots only *differences taken within a target*, which is the
    quantity the paired tests in effects.py actually test.  Each dot is one
    enzyme; the bar is the mean across enzymes.  Left: the gain from switching
    the individual-reward objective to the discovery objective, algorithm held
    fixed.  Right: each algorithm minus affine RWR under the discovery
    objective, i.e. the algorithm contrast in the setting the method is
    designed for.
    """
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.4))
    for r, (name, metric, objs, ylab) in enumerate(BLOCKS):
        indiv, disc = objs
        algs = [a for a in ALGS
                if not df[df.objective.isin(objs) & (df.algorithm == a)].empty]

        def per_target(obj, alg):
            return (df[(df.objective == obj) & (df.algorithm == alg)]
                    .groupby("target")[metric].mean())

        # --- left: objective effect, algorithm held fixed
        ax = axes[r, 0]
        for i, a in enumerate(algs):
            x, y = per_target(indiv, a), per_target(disc, a)
            common = x.index.intersection(y.index)
            d = (y.loc[common] - x.loc[common])
            ax.bar(i, d.mean(), 0.6, color=ALG_COLOR[a], alpha=0.85,
                   edgecolor="white", linewidth=0.6)
            ax.scatter(np.full(len(d), i) + np.linspace(-.17, .17, len(d)),
                       d.to_numpy(), s=11, color="#2b2b2b", zorder=3,
                       linewidth=0)
            for t, v in d.items():
                rows.append({"panel": name, "contrast": "objective",
                             "metric": metric, "algorithm": a, "target": t,
                             "value": float(v)})
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_ylabel(f"$\\Delta$ {ylab}")
        ax.set_title(f"Objective: {OBJ_LABEL[disc]} $-$ {OBJ_LABEL[indiv]}",
                     fontsize=8.5)

        # --- right: algorithm contrast under the discovery objective
        ax = axes[r, 1]
        base = per_target(disc, "affine_rwr")
        others = [a for a in algs if a != "affine_rwr"]
        for i, a in enumerate(others):
            y = per_target(disc, a)
            common = y.index.intersection(base.index)
            d = (y.loc[common] - base.loc[common])
            ax.bar(i, d.mean(), 0.6, color=ALG_COLOR[a], alpha=0.85,
                   edgecolor="white", linewidth=0.6)
            ax.scatter(np.full(len(d), i) + np.linspace(-.17, .17, len(d)),
                       d.to_numpy(), s=11, color="#2b2b2b", zorder=3,
                       linewidth=0)
            for t, v in d.items():
                rows.append({"panel": name, "contrast": "algorithm",
                             "metric": metric, "algorithm": a, "target": t,
                             "value": float(v)})
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_title(f"Algorithm $-$ Affine RWR, under {OBJ_LABEL[disc]}",
                     fontsize=8.5)
        ax.set_xticks(range(len(others)))
        ax.set_xticklabels([ALG_LABEL[a].split(" (")[0] for a in others],
                           rotation=20, ha="right")
        axes[r, 0].set_xticks(range(len(algs)))
        axes[r, 0].set_xticklabels([ALG_LABEL[a].split(" (")[0] for a in algs],
                                   rotation=20, ha="right")
    fig.suptitle("Both effects, measured within each enzyme "
                 "(one dot = one enzyme, bar = mean of six)",
                 y=1.01, fontsize=9)
    fig.tight_layout()
    _save(fig, "fig1_objective_vs_algorithm", pd.DataFrame(rows))


# ---------------------------------------------------------------- figure 2


def fig2(df: pd.DataFrame) -> None:
    """Utility against distributional drift, faceted by target."""
    rows = []
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(13.2, 4.6),
                             sharex="col")
    for r, (name, metric, objs, ylab) in enumerate(BLOCKS):
        for c, t in enumerate(TARGETS):
            ax = axes[r, c]
            for obj in objs:
                for a in ALGS:
                    s = df[(df.target == t) & (df.objective == obj)
                           & (df.algorithm == a)]
                    if s.empty or s.kl_from_pretrained.isna().all():
                        continue
                    ax.scatter(s.kl_from_pretrained, s[metric], s=16,
                               color=ALG_COLOR[a],
                               marker=ALG_MARKER[a],
                               facecolors="none" if obj == objs[0] else ALG_COLOR[a],
                               edgecolors=ALG_COLOR[a], linewidths=0.9,
                               label=f"{ALG_LABEL[a]} / {OBJ_LABEL[obj]}"
                                     if (r == 0 and c == 0) else None)
                    for _, x in s.iterrows():
                        rows.append({"panel": name, "target": t,
                                     "objective": obj, "algorithm": a,
                                     "seed": x.seed,
                                     "kl_from_pretrained": x.kl_from_pretrained,
                                     "value": x[metric]})
            base = df[(df.target == t) & (df.algorithm == "pretrained")]
            if not base.empty:
                ax.scatter([0.0], [base[metric].iloc[0]], s=22, marker="P",
                           color=ALG_COLOR["pretrained"], zorder=3)
            if r == 0:
                ax.set_title(SHORT[t])
            if c == 0:
                ax.set_ylabel(ylab)
            if r == 1:
                ax.set_xlabel("KL from pretrained (nats)")
    h, l = axes[0, 0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, frameon=False, ncol=5, loc="lower center",
                   bbox_to_anchor=(0.5, -0.11))
    fig.suptitle("Performance against distributional drift.  Open markers: "
                 "individual-reward objective.  Filled: discovery objective.",
                 y=1.02, fontsize=9)
    fig.tight_layout()
    _save(fig, "fig2_performance_vs_drift", pd.DataFrame(rows))


# ---------------------------------------------------------------- figure 3


def fig3() -> None:
    """Objective effect vs the three readings of the algorithm effect."""
    f = RES / "effect_verdicts.json"
    if not f.exists():
        print("skip fig3: no effect_verdicts.json")
        return
    v = json.loads(f.read_text())
    rows = []
    for bench, blocks in v.items():
        for name, d in blocks.items():
            if "objective_main_effect" not in d:
                continue
            rows.append({"benchmark": bench, "block": name,
                         "status": d["status"],
                         "objective": d["objective_main_effect"],
                         "alg_cancelling": d["algorithm_main_effect_cancelling"],
                         "alg_noncancelling": d["algorithm_main_effect_noncancelling"],
                         "alg_worst": d["algorithm_main_effect_worst_objective"],
                         "n_replicates": d["n_replicates"]})
    data = pd.DataFrame(rows)
    if data.empty:
        print("skip fig3: no complete factorial blocks")
        return
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    labels = [f"{r.benchmark}\n{r.block}" for r in data.itertuples()]
    x = np.arange(len(data))
    w = 0.2
    for k, (col, lab, col_c) in enumerate((
            ("objective", "Objective effect", "#1f6fb4"),
            ("alg_cancelling", "Algorithm effect (marginal / cancelling)", "#c9ced6"),
            ("alg_noncancelling", "Algorithm effect (mean per-objective range)", "#e8a33d"),
            ("alg_worst", "Algorithm effect (worst objective)", "#c23b8f"))):
        ax.bar(x + (k - 1.5) * w, data[col], w, label=lab, color=col_c,
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("effect size (metric units)")
    ax.set_title("Objective effect vs algorithm effect.  The marginal reading "
                 "lets opposite-signed algorithm gaps cancel.")
    ax.legend(frameon=False, fontsize=6.8)
    for i, r in enumerate(data.itertuples()):
        ax.text(i, 0, f"  {r.status}  n={r.n_replicates}", fontsize=6.2,
                rotation=90, va="bottom", ha="center", color="#333")
    fig.tight_layout()
    _save(fig, "fig3_effect_decomposition", data)


# ---------------------------------------------------------------- figure 4


def fig4() -> None:
    """Per-target results with uncertainty, faceted (never a shared axis)."""
    frames = []
    for name, stem in (("best_of_10", "enzyme_best_of_n"),
                       ("hypervolume_10", "enzyme_hypervolume")):
        f = RES / f"{stem}.csv"
        if f.exists():
            d = pd.read_csv(f)
            d.insert(0, "panel", name)
            frames.append(d)
    if not frames:
        print("skip fig4: no table CSVs")
        return
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(13.2, 5.0))
    for r, d in enumerate(frames):
        for c, t in enumerate(TARGETS):
            ax = axes[r, c]
            m = d[f"{t}_mean"]
            sd = d[f"{t}_sd"].fillna(0.0)
            ok = m.notna()
            ax.barh(np.arange(len(d))[ok], m[ok], xerr=sd[ok], capsize=1.6,
                    color=[ALG_COLOR.get(a, "#888") for a in d.algorithm[ok]],
                    edgecolor="white", linewidth=0.5, height=0.72)
            ax.set_yticks(np.arange(len(d)))
            ax.set_yticklabels(d.method if c == 0 else [], fontsize=6.4)
            ax.invert_yaxis()
            lo = float(m[ok].min()) if ok.any() else 0.0
            hi = float(m[ok].max()) if ok.any() else 1.0
            ax.set_xlim(lo - 0.05 * (hi - lo + 1e-9), hi + 0.08 * (hi - lo + 1e-9))
            if r == 0:
                ax.set_title(SHORT[t])
            ax.set_xlabel(d.metric.iloc[0].replace("_", " ") if r == 1 else "")
            ax.tick_params(axis="x", labelsize=6)
    fig.suptitle("Per-target results, mean $\\pm$ s.d. over seeds 42/43/44.  "
                 "Axes are per target: assay scores share no scale.  "
                 "A missing bar is a cell with no run, not a zero.",
                 y=1.02, fontsize=9)
    fig.tight_layout()
    _save(fig, "fig4_cross_target", pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------- figure 5


def fig5() -> None:
    f = RES / "computational_cost.csv"
    if not f.exists():
        print("skip fig5: no cost table")
        return
    d = pd.read_csv(f)
    g = (d.groupby("algorithm")
           .agg(reward=("reward_evals", "mean"),
                grad=("sampled_backwards", "mean"),
                ref=("reference_forwards", "mean"),
                wall=("wall_clock_ratio_vs_affine_rwr", "mean"))
           .reindex([a for a in ALGS if a in set(d.algorithm)]))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
    x = np.arange(len(g))
    axes[0].bar(x - 0.2, g.reward, 0.4, label="reward evaluations",
                color="#9aa3ad", edgecolor="white", linewidth=0.5)
    axes[0].bar(x + 0.2, g.grad, 0.4, label="gradient evaluations",
                color="#1f6fb4", edgecolor="white", linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([ALG_LABEL[a].split(" (")[0] for a in g.index],
                            rotation=20, ha="right")
    axes[0].set_ylabel("sampled items over a 500-step run")
    axes[0].set_title("Reward budget is matched; gradient budget is not")
    axes[0].legend(frameon=False)
    axes[1].bar(x, g.wall, 0.55, color=[ALG_COLOR[a] for a in g.index],
                edgecolor="white", linewidth=0.5)
    axes[1].axhline(1.0, ls="--", lw=0.9, color="#555")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([ALG_LABEL[a].split(" (")[0] for a in g.index],
                            rotation=20, ha="right")
    axes[1].set_ylabel("wall clock / affine RWR")
    axes[1].set_title("Wall clock, within target and objective\n"
                      "(mixes A100 and H200 nodes)")
    fig.tight_layout()
    _save(fig, "fig5_computational_cost", g.reset_index())


def main() -> None:
    df = _enzyme()
    if not df.empty:
        fig1(df)
        fig2(df)
    fig3()
    fig4()
    fig5()


if __name__ == "__main__":
    main()
