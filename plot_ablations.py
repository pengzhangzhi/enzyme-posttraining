#!/usr/bin/env python
"""Figures for the Phase-2 tuning sweep and the Phase-3 ablations.

Kept separate from `plot_results.py`, which is organised around the four
objectives.  This module is organised around the hyperparameters and ablation
axes instead.  Like `plot_results.py` it only reads saved run artefacts and
never re-runs a model; every figure is written as both PDF and PNG.

    python plot_ablations.py eta --runs results/bon_eta* --out results/figures
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parent

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 8,
})

# Sequential ramp for ordered hyperparameters (eta, N, M, batch size).
RAMP = ["#dbeafe", "#93c5fd", "#3b82f6", "#1d4ed8", "#1e3a8a", "#0f172a"]
# Qualitative, colour-blind-safe, matching plot_results.py where they overlap.
QUAL = {"onpolicy": "#dc2626", "fixed": "#2563eb", "periodic25": "#059669",
        "periodic100": "#d97706", "base": "#6b7280",
        "affine": "#dc2626", "pure": "#7c3aed", "exp": "#0891b2",
        "none": "#0f172a"}

# Experiment C methods. Keyed by objective so a method keeps its colour
# between the matched and tuned panels.
PREF = {"base_esm2": "#6b7280", "eta0_null": "#9ca3af",
        "mean_activity": "#d97706", "mean_expression": "#059669",
        "scalarized": "#2563eb", "best_of_n": "#dc2626",
        "hypervolume": "#7c3aed",
        "preference_best_of_n": "#0f172a"}   # ours: near-black, drawn on top

BON = "eval/expected_max_activity_N10"
HV_EXACT = "eval/exact_expected_hypervolume_N10"
HV_MC = "eval/expected_hypervolume_N10"


def save(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {out_dir / stem}.pdf / .png")


def ramp(i: int, n: int) -> str:
    if n <= 1:
        return RAMP[-2]
    return RAMP[int(round(i * (len(RAMP) - 1) / (n - 1)))]


class Run:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.name = self.path.name
        mp = self.path / "metrics.csv"
        self.metrics = pd.read_csv(mp) if mp.exists() else None
        fp = self.path / "final_metrics.json"
        raw = json.loads(fp.read_text()) if fp.exists() else {}
        self.final = raw.get("final", raw)
        self.baseline = raw.get("baseline_step0", {})
        self.config = raw.get("config", {})
        # The run's resolved config, written by train.py next to the metrics.
        cp = self.path / "config.yaml"
        if cp.exists():
            import yaml
            self.config = yaml.safe_load(cp.read_text()) or {}
        dp = self.path / "mutation_distribution.csv"
        self.dist = pd.read_csv(dp) if dp.exists() else None

    def at(self, column: str, step: int | None = None) -> float:
        """Value of `column` at `step` (default: the last populated row)."""
        if self.metrics is None or column not in self.metrics:
            return float("nan")
        d = self.metrics[["step", column]].dropna()
        if step is not None:
            d = d[d["step"] <= step]
        return float(d[column].iloc[-1]) if len(d) else float("nan")

    def curve(self, column: str) -> tuple[np.ndarray, np.ndarray]:
        if self.metrics is None or column not in self.metrics:
            return np.array([]), np.array([])
        d = self.metrics[["step", column]].dropna()
        return d["step"].to_numpy(), d[column].to_numpy()

    def knob(self, name: str) -> float | None:
        """Read a hyperparameter from the run's saved config, else its name."""
        if name in self.config:
            return self.config[name]
        m = re.search(rf"(?:^|_){name}(\d+(?:p\d+)?)(?:_|$)", self.name)
        return float(m.group(1).replace("p", ".")) if m else None


# ------------------------------------------------------- Phase 2: eta sweep


def figure_eta(runs: list[Run], out_dir: Path, step: int, metric: str,
               stem: str) -> None:
    """Objective, entropy and mean reward against eta.

    Three panels share the x axis (log eta): what we are optimising, what it
    costs in diversity, and what happens to the bulk of the distribution.

    Deliberately *not* plotted here: the sparsity of `g_hat`, which is
    invariant in eta by construction (eta scales the weight, it cannot change
    the marginal reward), so it would be a flat line.  The sparsity comparison
    that carries information is across *objectives* -- see
    `figure_reward_histograms`.
    """
    col = BON if metric == "bon" else HV_MC
    pts = sorted(((r.knob("eta"), r) for r in runs if r.knob("eta") is not None),
                 key=lambda t: t[0])
    if not pts:
        print(f"figure_eta[{stem}]: no runs with a readable eta; skipping")
        return
    etas = [e for e, _ in pts]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    panels = [
        (col, "Expected best-of-10 activity" if metric == "bon"
         else "Expected HV of 10 draws", "Discovery objective"),
        ("eval/joint_entropy_nats", "Joint entropy (nats)", "Diversity cost"),
        ("eval/mean_activity", "Mean predicted activity",
         "Effect on the bulk"),
    ]
    for ax, (c, ylab, title) in zip(axes, panels):
        ys = [r.at(c, step) for _, r in pts]
        if np.all(np.isnan(ys)):
            ax.text(0.5, 0.5, f"{c}\nnot logged", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color="#6b7280")
            ax.set_title(title)
            continue
        ax.plot(etas, ys, "-", color="#1d4ed8", lw=1.4, zorder=2)
        ax.scatter(etas, ys, s=26, color="#1d4ed8", zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("$\\eta$ (reward weight scale)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    fig.suptitle(f"Effect of $\\eta$ at step {step} "
                 f"({'best-of-10' if metric == 'bon' else 'hypervolume'} "
                 f"objective, single seed)", y=1.04)
    save(fig, out_dir, stem)


# ------------------------------- Experiment 1: training vs screening budget


def figure_budget_matrix(runs: dict[int, Run], base: Run, out_dir: Path,
                         n_eval: list[int], stem: str,
                         step: int | None = None) -> None:
    """Rows: training budget N_train.  Columns: evaluation budget N_eval.

    Cell = improvement in exact expected best-of-N over the pretrained model at
    that evaluation budget.  The diagonal is *not* assumed to win.

    `step` pins every arm to the same training budget, read from metrics.csv.
    This matters because a run may later be *resumed* to a longer schedule,
    which would otherwise silently compare arms at different budgets.
    """
    n_train = sorted(runs)
    Z = np.full((len(n_train), len(n_eval)), np.nan)
    for i, nt in enumerate(n_train):
        for j, ne in enumerate(n_eval):
            c = f"eval/expected_max_activity_N{ne}"
            b = base.final.get(f"expected_max_activity_N{ne}", base.at(c))
            Z[i, j] = runs[nt].at(c, step) - b

    fig, ax = plt.subplots(figsize=(1.05 * len(n_eval) + 2.2,
                                    0.62 * len(n_train) + 2.0))
    lim = np.nanmax(np.abs(Z)) if np.isfinite(Z).any() else 1.0
    im = ax.imshow(Z, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(n_eval)), [str(n) for n in n_eval])
    ax.set_yticks(range(len(n_train)), [str(n) for n in n_train])
    ax.set_xlabel("Evaluation screening budget $N_{\\mathrm{eval}}$")
    ax.set_ylabel("Training screening budget $N_{\\mathrm{train}}$")
    ax.grid(False)
    for i in range(len(n_train)):
        for j in range(len(n_eval)):
            if not np.isfinite(Z[i, j]):
                continue
            ax.text(j, i, f"{Z[i, j]:+.3f}", ha="center", va="center",
                    fontsize=7.5,
                    color="white" if abs(Z[i, j]) > 0.6 * lim else "#111827")
        # mark the matched cell, without implying it must be the row maximum
        if n_train[i] in n_eval:
            ax.add_patch(plt.Rectangle(
                (n_eval.index(n_train[i]) - 0.5, i - 0.5), 1, 1,
                fill=False, edgecolor="#111827", lw=1.6))
    fig.colorbar(im, ax=ax, label="$\\Delta$ E[best-of-$N$] vs base ESM2",
                 fraction=0.046)
    ax.set_title("Cross-budget performance matrix"
                 + (f" (step {step})" if step else "")
                 + "\n(boxed = training budget equals evaluation budget)")
    save(fig, out_dir, stem)


def figure_budget_curves(runs: dict[int, Run], base: Run, out_dir: Path,
                         n_eval: list[int], stem: str,
                         step: int | None = None) -> None:
    """Expected best-of-N against evaluation budget, one line per N_train.

    All arms are read at the same `step`; see `figure_budget_matrix`.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    n_train = sorted(runs)
    bvals = [base.final.get(f"expected_max_activity_N{n}",
                            base.at(f"eval/expected_max_activity_N{n}"))
             for n in n_eval]

    axes[0].plot(n_eval, bvals, "--", color=QUAL["base"], lw=1.4,
                 label="Base ESM2", zorder=2)
    for i, nt in enumerate(n_train):
        ys = [runs[nt].at(f"eval/expected_max_activity_N{n}", step)
              for n in n_eval]
        c = ramp(i, len(n_train))
        axes[0].plot(n_eval, ys, "-o", color=c, ms=3.4, lw=1.3,
                     label=f"$N_{{\\mathrm{{train}}}}={nt}$")
        axes[1].plot(n_eval, np.array(ys) - np.array(bvals), "-o", color=c,
                     ms=3.4, lw=1.3)
    axes[1].axhline(0, color=QUAL["base"], ls="--", lw=1.2)
    for ax, yl in zip(axes, ["Expected max activity (predictor units)",
                             "$\\Delta$ vs base ESM2"]):
        ax.set_xscale("log")
        ax.set_xlabel("Evaluation screening budget $N_{\\mathrm{eval}}$")
        ax.set_ylabel(yl)
    axes[0].set_title("Best-of-$N$ evaluation curves")
    axes[1].set_title("Improvement over the pretrained model")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, -0.02), ncol=len(labels))
    save(fig, out_dir, stem)


def figure_reward_distributions(runs: dict[int, Run], base: Run,
                                out_dir: Path, stem: str) -> None:
    """How training with different N reshapes the predicted-activity law.

    Uses the exact enumerated distribution, so these are the true densities of
    each generator, not sample histograms.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    n_train = sorted(runs)

    def pmf(run):
        """(activity, probability) from the exported enumerated distribution."""
        d = run.dist
        if d is None or "activity" not in d or "prob_joint" not in d:
            return None
        return d["activity"].to_numpy(), d["prob_joint"].to_numpy()

    edges = np.linspace(-6.5, 4.0, 60)
    centers = 0.5 * (edges[1:] + edges[:-1])
    series = [("Base ESM2", base, QUAL["base"], "--")]
    series += [(f"$N_{{\\mathrm{{train}}}}={nt}$", runs[nt],
                ramp(i, len(n_train)), "-") for i, nt in enumerate(n_train)]
    for label, run, color, ls in series:
        got = pmf(run)
        if got is None:
            continue
        a, p = got
        mass, _ = np.histogram(a, bins=edges, weights=p)
        axes[0].plot(centers, mass, ls, color=color, lw=1.3, label=label)
        # survival function: P(activity >= t), the quantity best-of-N rewards
        order = np.argsort(a)[::-1]
        axes[1].plot(a[order], np.cumsum(p[order]), ls, color=color, lw=1.3)
    axes[0].set_xlabel("Predicted activity (predictor units)")
    axes[0].set_ylabel("Probability mass")
    axes[0].set_title("Generated activity distribution")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Activity threshold $t$")
    axes[1].set_ylabel("$P(\\mathrm{activity} \\geq t)$")
    axes[1].set_title("Upper tail (what best-of-$N$ actually buys)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, -0.02), ncol=min(len(labels), 6))
    save(fig, out_dir, stem)


# ------------------------- Experiment 2: on-policy vs fixed reference groups


def figure_reference_strategies(runs: dict[str, Run], base: Run, out_dir: Path,
                                stem: str) -> None:
    """Does recomputing marginal rewards against the *current* generator help?

    All four arms share the initial generator, reward table, N, M, eta, budget
    and evaluation protocol; only where the reference group comes from differs.
    """
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2))
    order = [k for k in ("onpolicy", "periodic25", "periodic100", "fixed")
             if k in runs]
    nice = {"onpolicy": "On-policy (ours)", "fixed": "Fixed (pretrained)",
            "periodic25": "Periodic, every 25", "periodic100": "Periodic, every 100"}

    for key in order:
        r, c = runs[key], QUAL[key]
        x, y = r.curve(HV_MC)
        axes[0].plot(x, y, "-", color=c, lw=1.4, label=nice[key])
        x2, y2 = r.curve("eval/joint_entropy_nats")
        axes[1].plot(x2, y2, "-", color=c, lw=1.4)
        axes[2].plot(*r.curve("frac_zero_reward"), "-", color=c, lw=1.2,
                     alpha=0.9)
    if base is not None:
        b = base.final.get("expected_hypervolume_N10")
        if b is not None:
            axes[0].axhline(b, color=QUAL["base"], ls="--", lw=1.2,
                            label="Base ESM2")
        hb = base.final.get("joint_entropy_nats")
        if hb is not None:
            axes[1].axhline(hb, color=QUAL["base"], ls="--", lw=1.2)

    axes[0].set_ylabel("Expected HV of 10 draws")
    axes[0].set_title("Hypervolume learning curves")
    axes[1].set_ylabel("Joint entropy (nats)")
    axes[1].set_title("Diversity")
    axes[2].set_ylabel("Fraction of batch with $\\hat g = 0$")
    axes[2].set_title("Marginal-reward sparsity")
    for ax in axes:
        ax.set_xlabel("Training step")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, -0.02), ncol=len(labels))
    save(fig, out_dir, stem)


def figure_objective_space(runs: dict[str, Run], base: Run, out_dir: Path,
                           stem: str) -> None:
    """Where each strategy puts its probability mass in (activity, expression).

    Exact enumerated mass, binned; the marginal of the same distribution the
    hypervolume is computed from.
    """
    keys = [k for k in ("onpolicy", "fixed", "periodic25", "periodic100")
            if k in runs]
    panels = [("Base ESM2", base)] + [
        ({"onpolicy": "On-policy (ours)", "fixed": "Fixed reference",
          "periodic25": "Periodic 25", "periodic100": "Periodic 100"}[k],
         runs[k]) for k in keys]
    panels = [(t, r) for t, r in panels if r is not None and r.dist is not None]
    if not panels:
        print(f"figure_objective_space[{stem}]: no distributions; skipping")
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels), 3.1),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    xe = np.linspace(-6.5, 4.0, 44)
    ye = np.linspace(-9.0, 7.5, 44)
    grids = []
    for _, r in panels:
        H, _, _ = np.histogram2d(r.dist["activity"], r.dist["expression"],
                                 bins=[xe, ye], weights=r.dist["prob_joint"])
        grids.append(H.T)
    vmax = max(g.max() for g in grids)
    for ax, (title, _), H in zip(axes, panels, grids):
        ax.pcolormesh(xe, ye, H, cmap="magma_r", vmin=0, vmax=vmax,
                      rasterized=True)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Predicted activity")
        ax.grid(False)
    axes[0].set_ylabel("Predicted expression")
    fig.suptitle("Probability mass in objective space (exact enumeration)",
                 y=1.04)
    save(fig, out_dir, stem)


def figure_reward_feedback(payload: dict, out_dir: Path, stem: str,
                           operating: tuple[float, float] | None = None) -> None:
    """The on-policy feedback, isolated from training.

    The generator's law is synthetically tilted toward the high-reward region;
    nothing is trained.  Any change in a candidate's exact marginal reward is
    therefore caused purely by what the *rest* of the distribution is doing.
    """
    ser = payload["series"]
    mass = [s["mass_above_q98"] for s in ser]
    keys = list(payload["candidates"])
    nice = {"high_act_high_exp": "High activity + high expression",
            "high_act_low_exp": "High activity, low expression",
            "low_act_high_exp": "Low activity, high expression",
            "balanced_mid": "Mid-range, balanced"}
    cols = ["#dc2626", "#d97706", "#0891b2", "#7c3aed"]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    if operating:
        for ax in axes:
            ax.axvspan(*operating, color="#94a3b8", alpha=0.18, lw=0, zorder=0)
    for k, c in zip(keys, cols):
        g0 = ser[0]["per_candidate"][k]["g"]
        axes[0].plot(mass, [s["per_candidate"][k]["g"] / g0 for s in ser],
                     "-o", color=c, ms=3.6, lw=1.3,
                     label=f"{nice.get(k, k)}\n({payload['candidates'][k]})")
    pm0 = ser[0]["population_mean_g"]
    axes[0].plot(mass, [s["population_mean_g"] / pm0 for s in ser], "--s",
                 color="#111827", ms=3.6, lw=1.5, label="Population mean")
    axes[0].axhline(1.0, color="#6b7280", ls=":", lw=1.0)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Probability mass on the top 2% of the landscape")
    axes[0].set_ylabel("Marginal reward, relative to the base generator")
    axes[0].set_title("Individual candidates lose value as their\nregion fills "
                      "in; the population mean rises")
    axes[0].legend(fontsize=6.4, loc="lower left")

    # relative re-ranking: each candidate's share of the four
    for k, c in zip(keys, cols):
        share = [s["per_candidate"][k]["g"]
                 / sum(s["per_candidate"][j]["g"] for j in keys) for s in ser]
        axes[1].plot(mass, share, "-o", color=c, ms=3.6, lw=1.3)
    axes[1].set_xlabel("Probability mass on the top 2% of the landscape")
    axes[1].set_ylabel("Share of the four candidates' total reward")
    axes[1].set_title("The reward re-ranks candidates as the\ndistribution "
                      "concentrates")
    if operating:
        axes[1].annotate("range reached\nby trained runs",
                         xy=(sum(operating) / 2, 0.55),
                         ha="center", fontsize=7, color="#475569")
    save(fig, out_dir, stem)



def figure_preference(payload: dict, out_dir: Path, stem: str,
                      families: list[str] | None = None) -> None:
    """Experiment C: expected best-of-N utility against downstream preference.

    One panel per method family. The families differ only in eta, and they are
    shown side by side because the ranking is not the same in both -- which is
    the finding, not a presentation choice.

    Bands are the min-max spread over seed replicates where more than one seed
    exists; methods with a single seed are drawn as a line alone and the legend
    says so, so a thin line is never mistaken for a tight band.
    """
    fams = [f for f in (families or list(payload["families"]))
            if payload["families"].get(f, {}).get("methods")]
    n = len(fams)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 4.0), squeeze=False,
                             sharey=True)
    N = payload["N"]
    titles = {"matched": "Matched $\\eta = 1$ (original study)",
              "tuned": "Each objective at its tuned $\\eta$",
              "oracle_eta": "Every objective's $\\eta$ chosen on $J_N$"}

    for ax, fam in zip(axes[0], fams):
        methods = payload["families"][fam]["methods"]
        for m in methods:
            al = np.asarray(m["alphas"])
            col = PREF.get(m["key"], "#334155")
            curves = m.get("seed_curves")
            mean = np.asarray(curves).mean(0) if curves else np.asarray(m["curve"])
            dash = (0, (4, 2)) if m["key"] in ("base_esm2", "eta0_null") else "-"
            lab = m["label"] + (f"  (n={m['n_seeds']})" if m["n_seeds"] > 1 else "")
            ours = m["key"] == "preference_best_of_n"
            ax.plot(al, mean, color=col, lw=2.8 if ours else 1.9, linestyle=dash,
                    label=lab,
                    zorder=4 if ours else
                           (3 if m["key"] not in ("base_esm2", "eta0_null") else 2))
            if curves and len(curves) > 1:
                arr = np.asarray(curves)
                ax.fill_between(al, arr.min(0), arr.max(0), color=col,
                                alpha=0.18, lw=0, zorder=1)
        ax.set_title(titles.get(fam, fam), pad=8)
        ax.set_xlabel("Downstream preference $\\alpha$", labelpad=24)
        ax.set_xlim(0, 1)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        # The three interpretable preferences. Placed *below* the axis rather
        # than above it: at the top they collide with the panel title and the
        # legend, and the upper-left corner is where the curves are read.
        for x, txt in [(0.0, "expression\nonly"), (0.5, "equal\npreference"),
                       (1.0, "activity\nonly")]:
            ax.axvline(x, color="#94a3b8", lw=0.7, ls=":", zorder=0)
            ax.annotate(txt, xy=(x, -0.075), xycoords=("data", "axes fraction"),
                        ha={0.0: "left", 0.5: "center", 1.0: "right"}[x],
                        va="top", fontsize=7.5, color="#475569",
                        linespacing=1.1)
        ax.legend(loc="upper left", ncol=1, borderpad=0.3, labelspacing=0.35,
                  fontsize=7.2)

    axes[0][0].set_ylabel(f"Expected best-of-{N} utility")
    fig.suptitle("Discovery Under Unknown Preferences", y=1.07,
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 1.005,
             f"A single candidate pool of {N} is committed before the "
             "preference is revealed; utility is "
             r"$s_\alpha = \alpha R_{\mathrm{act}} + (1-\alpha) "
             r"R_{\mathrm{expr}}$ on the shared normalisation.",
             ha="center", va="bottom", fontsize=8, color="#475569")
    save(fig, out_dir, stem)


def figure_tabular(payload: dict, out_dir: Path, stem: str,
                   esm2_entropy: tuple[float, float] | None = None) -> None:
    """Experiment 6 on a tabular policy over the same landscape.

    Plotted against entropy rather than step, because the unconstrained
    optimum of E[best-of-N] is a point mass on the single best candidate --
    every method reaches it, so the final value compares nothing.  What
    distinguishes the update rules is how much objective they buy per nat of
    entropy spent.
    """
    nice = {"exact": "Exact population gradient",
            "rwce": "Reward-weighted CE (ours)",
            "reinforce": "REINFORCE, centred"}
    cols = {"exact": "#111827", "rwce": "#dc2626", "reinforce": "#2563eb"}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))

    for m, runs in payload["arms"].items():
        H = np.array([[h for _, _, h in r["curve"]] for r in runs])
        V = np.array([[v for _, v, _ in r["curve"]] for r in runs])
        S = np.array([s for s, _, _ in runs[0]["curve"]])
        axes[0].plot(H.mean(0), V.mean(0), "-", color=cols[m], lw=1.6,
                     label=nice[m])
        axes[1].plot(S, V.mean(0), "-", color=cols[m], lw=1.6, label=nice[m])
        if len(runs) > 1:
            axes[1].fill_between(S, V.min(0), V.max(0), color=cols[m],
                                 alpha=0.15, lw=0)

    axes[0].axhline(payload["base"], color="#6b7280", ls=":", lw=1.0)
    if esm2_entropy:
        axes[0].axvspan(*esm2_entropy, color="#94a3b8", alpha=0.20, lw=0,
                        zorder=0)
        axes[0].annotate("entropy the\nESM2 runs reach",
                         xy=(sum(esm2_entropy) / 2, payload["base"] + 0.25),
                         ha="center", fontsize=7, color="#475569")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("Policy entropy (nats) -- falls left to right")
    axes[0].set_ylabel(f"Exact expected best-of-{payload['N']}")
    axes[0].set_title("Objective bought per nat of entropy spent")
    axes[0].legend(fontsize=7, loc="lower right")

    axes[1].set_xlabel("Step")
    axes[1].set_ylabel(f"Exact expected best-of-{payload['N']}")
    axes[1].set_title("The unconstrained optimum is a point mass\n"
                      "on the single best mutation; all arms reach it")
    save(fig, out_dir, stem)


NICE_REGION = {"high_act_high_exp": "High act + high exp",
               "high_act_low_exp": "High act, low exp",
               "low_act_high_exp": "Low act, high exp",
               "balanced_mid": "Mid-range, balanced",
               "low_both": "Low on both"}
REGION_COL = {"high_act_high_exp": "#dc2626", "high_act_low_exp": "#d97706",
              "low_act_high_exp": "#0891b2", "balanced_mid": "#7c3aed",
              "low_both": "#6b7280"}


def figure_tracked_rewards(track: dict, out_dir: Path, stem: str,
                           feedback: dict | None = None,
                           feedback_index: int = 3) -> None:
    """Exact marginal rewards of fixed candidates along a real training run.

    Panel 2 overlays the synthetic-tilt prediction of `reward_feedback.py`,
    which never saw this run: if the decay is a generic property of the reward
    landscape rather than something training does, the two should agree.
    """
    st = track["stages"]
    keys = list(st)
    steps = [0 if k == "base" else int(k.replace("checkpoint_step", ""))
             for k in keys]
    regs = list(st["base"]["regions"])

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for r in regs:
        b = st["base"]["regions"][r]["marginal_reward"][0]
        axes[0].plot(steps, [st[k]["regions"][r]["marginal_reward"][0] / b
                             for k in keys], "-o", ms=3.4, lw=1.3,
                     color=REGION_COL.get(r, "#333"),
                     label=NICE_REGION.get(r, r))
    pm0 = st["base"]["population_mean_g"]
    axes[0].plot(steps, [st[k]["population_mean_g"] / pm0 for k in keys],
                 "--s", ms=3.4, lw=1.5, color="#111827", label="Population mean")
    axes[0].axhline(1.0, color="#6b7280", ls=":", lw=1.0)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Training step")
    axes[0].set_ylabel("Marginal reward, relative to the base generator")
    axes[0].set_title("Along a real on-policy run")
    axes[0].legend(fontsize=6.4, loc="lower left")

    if feedback:
        fb = feedback["series"][feedback_index]
        xs, ys, cs, labs = [], [], [], []
        for r in regs:
            if r not in fb["per_candidate"]:
                continue
            pred = (fb["per_candidate"][r]["g"]
                    / feedback["series"][0]["per_candidate"][r]["g"])
            obs = (st[keys[-1]]["regions"][r]["marginal_reward"][0]
                   / st["base"]["regions"][r]["marginal_reward"][0])
            xs.append(pred); ys.append(obs)
            cs.append(REGION_COL.get(r, "#333")); labs.append(NICE_REGION.get(r, r))
        lim = (0.0, 1.05)
        axes[1].plot(lim, lim, ls=":", color="#6b7280", lw=1.0)
        axes[1].scatter(xs, ys, s=46, color=cs, zorder=3)
        for x, y, lab in zip(xs, ys, labs):
            axes[1].annotate(lab, (x, y), textcoords="offset points",
                             xytext=(7, -3), fontsize=6.4)
        axes[1].set_xlim(*lim); axes[1].set_ylim(*lim)
        axes[1].set_xlabel("Predicted by the synthetic tilt\n"
                           "(at matched concentration, no training)")
        axes[1].set_ylabel("Observed at step 500 of the real run")
        axes[1].set_title("The prediction holds without\nhaving seen the run")
    save(fig, out_dir, stem)


# ------------------------ Experiment 3: gradient components and reward shape


def figure_gradient_components(diags: list[dict], out_dir: Path,
                               stem: str) -> None:
    """Measured gradient decomposition against eta.

    `loss = loss_self + eta * loss_reward`.  For exact on-policy sampling the
    population gradient of `loss_self` is zero, so its measured norm is a pure
    finite-sample noise floor -- which is the point of plotting it alongside
    the reward component.
    """
    diags = sorted([d for d in diags if d.get("eta") is not None],
                   key=lambda d: d["eta"])
    if not diags:
        print(f"figure_gradient_components[{stem}]: no diagnostics; skipping")
        return
    etas = [d["eta"] for d in diags]

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.1))
    axes[0].plot(etas, [d["self_mean_grad_norm"] for d in diags], "-o",
                 color="#6b7280", ms=3.6, lw=1.3,
                 label="$\\nabla\\,$loss$_{\\mathrm{self}}$ (population: 0)")
    axes[0].plot(etas, [d["eta"] * d["reward_mean_grad_norm"] for d in diags],
                 "-o", color="#dc2626", ms=3.6, lw=1.3,
                 label="$\\eta\\,\\nabla\\,$loss$_{\\mathrm{reward}}$")
    axes[0].plot(etas, [d["combined_mean_grad_norm"] for d in diags], "-o",
                 color="#1d4ed8", ms=3.6, lw=1.3, label="combined")
    axes[0].set_ylabel("$\\|$mean gradient$\\|$")
    axes[0].set_title("Gradient component norms")
    axes[0].legend(fontsize=7)

    axes[1].plot(etas, [d["self_snr"] for d in diags], "-o", color="#6b7280",
                 ms=3.6, lw=1.3, label="self")
    axes[1].plot(etas, [d["reward_snr"] for d in diags], "-o", color="#dc2626",
                 ms=3.6, lw=1.3, label="reward")
    axes[1].set_ylabel("$\\|E[g]\\| / \\sqrt{\\mathrm{tr}\\,\\mathrm{Cov}[g]}$")
    axes[1].set_title("Gradient signal-to-noise")
    axes[1].legend(fontsize=7)

    axes[2].plot(etas, [d["eta_times_reward_over_self"] for d in diags], "-o",
                 color="#7c3aed", ms=3.6, lw=1.3)
    axes[2].axhline(1.0, color="#6b7280", ls="--", lw=1.1)
    axes[2].set_ylabel("$\\eta\\|\\nabla L_{\\mathrm{rew}}\\| / "
                       "\\|\\nabla L_{\\mathrm{self}}\\|$")
    axes[2].set_title("Reward signal vs noise floor")

    axes[3].plot(etas, [d["frac_zero_marginal_reward"] for d in diags], "-o",
                 color="#0891b2", ms=3.6, lw=1.3, label="frac $\\hat g = 0$")
    ax3b = axes[3].twinx()
    ax3b.plot(etas, [d["normalized_reward_std"] for d in diags], "-s",
              color="#d97706", ms=3.4, lw=1.3, label="std of $\\hat g$")
    ax3b.set_ylabel("std of normalised $\\hat g$", color="#d97706")
    ax3b.grid(False)
    axes[3].set_ylabel("fraction with $\\hat g = 0$", color="#0891b2")
    axes[3].set_title("Marginal-reward shape")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("$\\eta$")
    save(fig, out_dir, stem)


def figure_reward_shape(rows: list[dict], out_dir: Path, stem: str) -> None:
    """The measured shape of minmax_norm(g), by objective family.

    Panel 1 contrasts the quantity that carries signal (std, which enters
    Cov(g, grad CE)) against the quantity that differs: skew.  Panel 2 shows
    that at eta = 1 *no* objective performs selection, and that eta is what
    separates them.
    """
    direct = {"mean_activity", "mean_expression", "scalarized"}
    def fam(r):
        if r["objective"] in direct or (r["objective"] == "best_of_n"
                                        and r["N"] == 1):
            return "direct"
        return "marginal"
    C = {"direct": "#2563eb", "marginal": "#dc2626"}

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2))
    for f in ("direct", "marginal"):
        sub = [r for r in rows if fam(r) == f]
        lbl = ("Direct (mean / scalarized / $N{=}1$)" if f == "direct"
               else "Marginal (best-of-$N$, hypervolume)")
        axes[0].scatter([r["std_gn"] for r in sub], [r["skew_gn"] for r in sub],
                        s=34, color=C[f], label=lbl, zorder=3)
        axes[1].scatter([r["frac_zero"] for r in sub],
                        [r["skew_gn"] for r in sub], s=34, color=C[f], zorder=3)
        axes[2].scatter([r["eta"] for r in sub],
                        [r["top5pct_weight_share"] for r in sub],
                        s=34, color=C[f], zorder=3)
    axes[0].set_xlabel("std of normalised $\\hat g$  (carries the signal)")
    axes[0].set_ylabel("skew of normalised $\\hat g$")
    axes[0].set_title("Signal (std) differs 2x;\nskew goes from ~0 to 4-10")
    axes[0].legend(fontsize=7, loc="upper right")

    axes[1].set_xlabel("fraction of batch with $\\hat g = 0$")
    axes[1].set_ylabel("skew of normalised $\\hat g$")
    axes[1].set_title("Skew is not sparsity\n(hypervolume: skew 8, zeros 0.4%)")

    axes[2].set_xscale("log")
    axes[2].axhline(0.05, color="#6b7280", ls="--", lw=1.1)
    axes[2].text(1.15, 0.055, "uniform weighting", fontsize=7, color="#6b7280")
    axes[2].set_xlabel("$\\eta$")
    axes[2].set_ylabel("top-5% share of total CE weight")
    axes[2].set_title("$\\eta$ converts skew into selection")
    save(fig, out_dir, stem)


def figure_reward_histograms(runs: dict[str, Run], out_dir: Path,
                             stem: str) -> None:
    """Per-step sparsity of the normalised marginal reward, by objective."""
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, (label, r) in enumerate(runs.items()):
        x, y = r.curve("frac_zero_reward")
        if x.size == 0:
            continue
        ax.plot(x, y, "-", lw=1.3, label=label, color=ramp(i, len(runs)))
    ax.set_xlabel("Training step")
    ax.set_ylabel("Fraction of batch with $\\hat g = 0$")
    ax.set_title("How much of each batch carries no reward signal")
    ax.legend(fontsize=7.5)
    save(fig, out_dir, stem)


# ------------------------ Experiment 4: estimator accuracy versus M


def figure_estimator_accuracy(payloads: dict[str, dict], out_dir: Path,
                              runs_by_m: dict[str, dict[int, Run]],
                              stem: str, step: int | None = None) -> None:
    """Estimation error against M, and what that error costs downstream."""
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2))
    colors = {"best_of_n": "#dc2626", "hypervolume": "#7c3aed"}
    nice = {"best_of_n": "Best-of-10", "hypervolume": "Hypervolume"}
    ax2b = [axes[2].twinx()]
    ax2b[0].grid(False)

    for obj, pay in payloads.items():
        ms = [b["M"] for b in pay["by_M"]]
        c = colors.get(obj, "#111827")
        axes[0].plot(ms, [b["spearman_raw"] for b in pay["by_M"]], "-o",
                     color=c, ms=3.6, lw=1.3, label=f"{nice.get(obj, obj)}, rank")
        axes[0].plot(ms, [b["pearson_raw"] for b in pay["by_M"]], "--s",
                     color=c, ms=3.4, lw=1.1, alpha=0.75,
                     label=f"{nice.get(obj, obj)}, linear")
        axes[1].plot(ms, [b["mse_raw"] for b in pay["by_M"]], "-o", color=c,
                     ms=3.6, lw=1.3, label=nice.get(obj, obj))
        # Downstream performance.  The two objectives live on different
        # scales (E[best-of-10] ~ 1.5 vs E[HV@10] ~ 0.5), so plotting both on
        # one axis would make the smaller one look like a collapse.  Each gets
        # its own axis, coloured to match its series.
        got = runs_by_m.get(obj, {})
        if got:
            col = BON if obj == "best_of_n" else HV_MC
            mm = sorted(got)
            ax = axes[2] if obj == "best_of_n" else ax2b[0]
            ax.plot(mm, [got[m].at(col, step) for m in mm], "-o", color=c,
                    ms=3.6, lw=1.3, label=nice.get(obj, obj))
            ax.set_ylabel(("Final E[best-of-10]" if obj == "best_of_n"
                           else "Final E[HV@10]"), color=c)
            ax.tick_params(axis="y", labelcolor=c)

    axes[0].set_ylabel("Correlation with exact marginal reward")
    axes[0].set_title("Estimation accuracy (before min-max)")
    axes[0].legend(fontsize=7)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("MSE vs exact marginal reward")
    axes[1].set_title("Estimation error")
    axes[1].legend(fontsize=7.5)
    axes[2].set_title("Downstream performance")
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2b[0].get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Reference groups $M$")
    ax2b[0].set_xscale("log", base=2)
    save(fig, out_dir, stem)


# ------------------------ Experiment 5: weighting ablation


def figure_weighting(runs: dict[str, Run], base: Run, out_dir: Path,
                     metric: str, stem: str) -> None:
    col = BON if metric == "bon" else HV_MC
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2))
    nice = {"affine": "$1 + \\eta\\hat g$ (ours)", "pure": "$\\hat g$",
            "exp": "$\\exp(\\eta\\hat g)$", "none": "$1$ ($\\eta = 0$)"}
    for key, r in runs.items():
        c = QUAL.get(key, "#111827")
        axes[0].plot(*r.curve(col), "-", color=c, lw=1.4,
                     label=nice.get(key, key))
        axes[1].plot(*r.curve("eval/joint_entropy_nats"), "-", color=c, lw=1.4)
        axes[2].plot(*r.curve("grad_norm"), "-", color=c, lw=1.0, alpha=0.8)
    if base is not None:
        for ax, k in ((axes[0], "expected_max_activity_N10"
                       if metric == "bon" else "expected_hypervolume_N10"),
                      (axes[1], "joint_entropy_nats")):
            v = base.final.get(k)
            if v is not None:
                ax.axhline(v, color=QUAL["base"], ls="--", lw=1.2,
                           label="Base ESM2" if ax is axes[0] else None)
    axes[0].set_ylabel("Expected best-of-10" if metric == "bon"
                       else "Expected HV of 10")
    axes[0].set_title("Discovery objective")
    axes[1].set_ylabel("Joint entropy (nats)")
    axes[1].set_title("Diversity")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Gradient norm")
    axes[2].set_title("Training stability")
    for ax in axes:
        ax.set_xlabel("Training step")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, -0.02), ncol=len(labels))
    save(fig, out_dir, stem)


# ------------------------------------------------------------------- CLI


def _runs(patterns: list[str]) -> list[Run]:
    out = []
    for p in patterns:
        path = Path(p)
        if not path.is_absolute():
            path = REPO / p
        if path.exists():
            out.append(Run(path))
        else:
            print(f"  (missing: {path})")
    return out


def _keyed(specs: list[str]) -> dict[str, Run]:
    """`key=results/dir` pairs."""
    got = {}
    for s in specs:
        k, _, p = s.partition("=")
        path = Path(p) if Path(p).is_absolute() else REPO / p
        if path.exists():
            got[k] = Run(path)
        else:
            print(f"  (missing {k}: {path})")
    return got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=["eta", "budget", "reference",
                                       "gradients", "estimator", "weighting",
                                       "shape", "feedback", "tabular",
                                       "tracked", "preference"])
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--keyed", nargs="+", default=[],
                    help="key=results/dir pairs (reference/weighting figures)")
    ap.add_argument("--base", default="results/full_base_esm2")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--step", type=int, default=500)
    ap.add_argument("--metric", choices=["bon", "hv"], default="bon")
    ap.add_argument("--n-eval", type=int, nargs="+",
                    default=[1, 2, 5, 10, 20, 50, 100])
    ap.add_argument("--diagnostics", nargs="+", default=[],
                    help="gradient_diagnostics.py JSON outputs")
    ap.add_argument("--estimator-json", nargs="+", default=[],
                    help="objective=path pairs from estimator_accuracy.py")
    ap.add_argument("--track", default=None,
                    help="results/track_<run>.json from track_marginal_rewards.py")
    ap.add_argument("--tabular", default=None,
                    help="results/exp6_tabular.json")
    ap.add_argument("--esm2-entropy", type=float, nargs=2, default=None,
                    help="entropy band the real ESM2 runs reach")
    ap.add_argument("--operating", type=float, nargs=2, default=None,
                    help="shade the concentration range real runs reach")
    ap.add_argument("--reward-feedback", default=None,
                    help="results/reward_feedback.json")
    ap.add_argument("--preference", default=None,
                    help="results/preference/preference_curves.json")
    ap.add_argument("--families", nargs="*", default=None,
                    help="which method families to draw (default: all present)")
    ap.add_argument("--reward-shape", default=None,
                    help="results/reward_shape.json from scripts/reward_shape.py")
    ap.add_argument("--stem", default=None)
    a = ap.parse_args()

    out_dir = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    bp = Path(a.base) if Path(a.base).is_absolute() else REPO / a.base
    base = Run(bp) if bp.exists() else None

    if a.figure == "eta":
        figure_eta(_runs(a.runs), out_dir, a.step, a.metric,
                   a.stem or f"ablation_eta_{a.metric}")
    elif a.figure == "budget":
        runs = {int(r.knob("N")): r for r in _runs(a.runs)
                if r.knob("N") is not None}
        if base is None:
            raise SystemExit("--base is required for the budget figures")
        figure_budget_matrix(runs, base, out_dir, a.n_eval,
                             a.stem or "exp1_budget_matrix", a.step)
        figure_budget_curves(runs, base, out_dir, a.n_eval,
                             "exp1_budget_curves", a.step)
        figure_reward_distributions(runs, base, out_dir,
                                    "exp1_reward_distributions")
    elif a.figure == "reference":
        runs = _keyed(a.keyed)
        figure_reference_strategies(runs, base, out_dir,
                                    a.stem or "exp2_reference_curves")
        figure_objective_space(runs, base, out_dir, "exp2_objective_space")
    elif a.figure == "tracked":
        fb = (json.loads(Path(a.reward_feedback).read_text())
              if a.reward_feedback else None)
        figure_tracked_rewards(json.loads(Path(a.track).read_text()), out_dir,
                               a.stem or "exp2_tracked_rewards", fb)
    elif a.figure == "preference":
        if not a.preference:
            raise SystemExit("--preference results/preference/preference_curves.json "
                             "is required for the preference figure")
        figure_preference(json.loads(Path(a.preference).read_text()), out_dir,
                          a.stem or "expC_preference_curves", a.families)
    elif a.figure == "tabular":
        figure_tabular(json.loads(Path(a.tabular).read_text()), out_dir,
                       a.stem or "exp6_tabular",
                       tuple(a.esm2_entropy) if a.esm2_entropy else None)
    elif a.figure == "feedback":
        figure_reward_feedback(json.loads(Path(a.reward_feedback).read_text()),
                               out_dir, a.stem or "exp2_reward_feedback",
                               tuple(a.operating) if a.operating else None)
    elif a.figure == "shape":
        rows = json.loads(Path(a.reward_shape).read_text())
        figure_reward_shape(rows, out_dir, a.stem or "exp3_reward_shape")
    elif a.figure == "gradients":
        diags = [json.loads(Path(p).read_text()) for p in a.diagnostics]
        figure_gradient_components(diags, out_dir,
                                   a.stem or "exp3_gradient_components")
        if a.keyed:
            figure_reward_histograms(_keyed(a.keyed), out_dir,
                                     "exp3_reward_sparsity")
    elif a.figure == "estimator":
        payloads, runs_by_m = {}, {}
        for spec in a.estimator_json:
            k, _, p = spec.partition("=")
            payloads[k] = json.loads(Path(p).read_text())
        for r in _runs(a.runs):
            obj = r.config.get("objective")
            m = r.knob("M")
            if obj and m is not None:
                runs_by_m.setdefault(obj, {})[int(m)] = r
        figure_estimator_accuracy(payloads, out_dir, runs_by_m,
                                  a.stem or "exp4_estimator_accuracy", a.step)
    elif a.figure == "weighting":
        figure_weighting(_keyed(a.keyed), base, out_dir, a.metric,
                         a.stem or f"exp5_weighting_{a.metric}")


if __name__ == "__main__":
    main()
