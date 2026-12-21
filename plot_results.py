#!/usr/bin/env python
"""Publication-quality figures from saved run results.

Reads `results/<run>/metrics.csv`, `final_metrics.json` and
`mutation_distribution.csv` -- it never re-runs a model.  Every figure is
written as both PDF and PNG.

    python plot_results.py --runs pilot_mean_activity pilot_best_of_n \
        --base pilot_base_esm2 --out results/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parent

# Brand-neutral, colour-blind-safe qualitative palette.
PALETTE = {
    "base": "#6b7280",            # grey   - pretrained baseline
    "mean_activity": "#2563eb",   # blue
    "best_of_n": "#dc2626",       # red
    "scalarized": "#059669",      # green
    "hypervolume": "#7c3aed",     # violet
    "mean_expression": "#d97706",  # amber
    "eta0": "#0f172a",            # near-black - the reward-blind null control
    "eta3_best_of_n": "#f472b6",  # pink   - best-of-N at eta=3
    "eta3_hypervolume": "#0891b2",  # cyan - hypervolume at eta=3
}
LABELS = {
    "base": "Base ESM2 (no post-training)",
    "mean_activity": "Mean reward",
    "best_of_n": "Best-of-10",
    "scalarized": "Scalarized (0.5/0.5)",
    "hypervolume": "Hypervolume",
    "mean_expression": "Mean expression",
    "eta0": "Null control ($\\eta=0$)",
    "eta3_best_of_n": "Best-of-10 ($\\eta=3$)",
    "eta3_hypervolume": "Hypervolume ($\\eta=3$)",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
})


# ------------------------------------------------------------------ data


class Run:
    """One run directory: training curves, final metrics, distribution."""

    def __init__(self, path: Path, key: str | None = None):
        self.path = Path(path)
        self.name = self.path.name
        self.key = key or self._infer_key()
        self.color = PALETTE.get(self.key, "#111827")
        self.label = LABELS.get(self.key, self.name)

        mp = self.path / "metrics.csv"
        self.metrics = pd.read_csv(mp) if mp.exists() else None
        fp = self.path / "final_metrics.json"
        self.final = json.loads(fp.read_text()) if fp.exists() else {}
        if "final" in self.final:
            self.baseline = self.final.get("baseline_step0", {})
            self.final = self.final["final"]
        else:
            self.baseline = {}
        dp = self.path / "mutation_distribution.csv"
        self.dist = pd.read_csv(dp) if dp.exists() else None

    def _infer_key(self) -> str:
        for k in ("eta3_best_of_n", "eta3_hypervolume",
                  "eta0", "mean_expression", "mean_activity", "best_of_n",
                  "scalarized", "hypervolume", "base"):
            if k in self.name:
                return k
        return self.name

    def curve(self, column: str) -> tuple[np.ndarray, np.ndarray]:
        if self.metrics is None or column not in self.metrics:
            return np.array([]), np.array([])
        d = self.metrics[["step", column]].dropna()
        return d["step"].to_numpy(), d[column].to_numpy()

    def sweep(self, prefix: str, n_values: list[int]) -> list[float]:
        return [self.final.get(f"{prefix}{N}", np.nan) for N in n_values]


def save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out_dir / name}.pdf / .png")


# -------------------------------------------------------------- Figure A


def figure_a_training_curves(runs: list[Run], base: Run | None, out_dir: Path) -> None:
    """Mean activity, expected best-of-10, expected hypervolume and entropy
    against training step, with the pretrained model as a horizontal baseline."""
    panels = [
        ("eval/mean_activity", "Mean activity (exact)", "mean_activity"),
        ("eval/expected_max_activity_N10", "Expected best-of-10 activity (exact)",
         "expected_max_activity_N10"),
        ("eval/expected_hypervolume_N10", "Expected hypervolume of 10",
         "expected_hypervolume_N10"),
        ("eval/joint_entropy_nats", "Joint entropy (nats)", "joint_entropy_nats"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9))
    for ax, (col, title, basekey) in zip(axes, panels):
        for r in runs:
            x, y = r.curve(col)
            if len(x):
                ax.plot(x, y, "-o", ms=3, lw=1.4, color=r.color, label=r.label)
        bval = None
        if base is not None:
            bval = base.final.get(basekey)
        if bval is None and runs:
            bval = runs[0].baseline.get(basekey)
        if bval is not None:
            ax.axhline(bval, ls="--", lw=1.1, color=PALETTE["base"],
                       label="Base ESM2" if ax is axes[0] else None)
        ax.set_xlabel("training step")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
               bbox_to_anchor=(0.5, -0.20))
    fig.suptitle("Figure A — training curves (exact distribution-level metrics)",
                 y=1.04, fontsize=11)
    save(fig, out_dir, "figureA_training_curves")


# -------------------------------------------------------------- Figure B


def figure_b_best_of_n(runs: list[Run], base: Run | None, n_values: list[int],
                       out_dir: Path) -> None:
    """Expected maximum activity against screening budget N, plus the
    probability-weighted activity distributions."""
    series = ([base] if base else []) + runs
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))

    ax = axes[0]
    for r in series:
        y = r.sweep("expected_max_activity_N", n_values)
        ax.plot(n_values, y, "-o", ms=4, lw=1.5, color=r.color, label=r.label)
    ax.set_xscale("log")
    ax.set_xlabel("screening budget $N$")
    ax.set_ylabel("expected max activity")
    ax.set_title("Expected best-of-$N$ activity (exact)")
    ax.legend(loc="lower right")

    # Improvement over the base model makes small differences visible.
    ax = axes[1]
    if base is not None:
        b = np.array(base.sweep("expected_max_activity_N", n_values), dtype=float)
        for r in runs:
            y = np.array(r.sweep("expected_max_activity_N", n_values), dtype=float)
            ax.plot(n_values, y - b, "-o", ms=4, lw=1.5, color=r.color, label=r.label)
        ax.axhline(0, ls="--", lw=1.1, color=PALETTE["base"])
        ax.set_xscale("log")
        ax.set_xlabel("screening budget $N$")
        ax.set_ylabel("improvement over base ESM2")
        ax.set_title("Gain in expected best-of-$N$")

    # Probability-weighted activity histogram over the enumerated space.
    ax = axes[2]
    bins = np.linspace(-6.0, 4.0, 61)
    for r in series:
        if r.dist is None:
            continue
        ax.hist(r.dist["activity"], bins=bins, weights=r.dist["prob_joint"],
                histtype="step", lw=1.5, color=r.color, label=r.label)
    ax.set_xlabel("predicted activity")
    ax.set_ylabel("probability mass")
    ax.set_title("Generated activity distribution")
    ax.set_yscale("log")

    fig.suptitle("Figure B — Experiment A: best-of-$N$ activity optimization",
                 y=1.04, fontsize=11)
    save(fig, out_dir, "figureB_best_of_n")


# -------------------------------------------------------------- Figure C


def figure_c_multi_objective(runs: list[Run], base: Run | None, n_values: list[int],
                             out_dir: Path, n_samples: int = 2000,
                             seed: int = 7) -> None:
    """Activity-expression scatter with sampled Pareto fronts, and expected
    hypervolume against screening budget."""
    series = ([base] if base else []) + runs
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))

    rng = np.random.default_rng(seed)
    ax = axes[0]
    for r in series:
        if r.dist is None:
            continue
        p = r.dist["prob_joint"].to_numpy()
        p = p / p.sum()
        # Equal candidate counts for every model.
        idx = rng.choice(len(p), size=n_samples, replace=True, p=p)
        d = r.dist.iloc[idx]
        ax.scatter(d["activity_normalized"], d["expression_normalized"],
                   s=4, alpha=0.25, color=r.color, edgecolors="none", label=r.label)
    ax.set_xlabel("normalized activity")
    ax.set_ylabel("normalized expression")
    ax.set_title(f"Generated candidates ($n={n_samples}$ each)")
    leg = ax.legend(loc="upper left", markerscale=3)
    for h in leg.legend_handles:
        h.set_alpha(1.0)

    ax = axes[1]
    # A single sampled Pareto front over a discrete space collapses to two or
    # three points and tells you nothing.  The budget-aware comparison is the
    # *median attainment surface*: draw many independent groups of N, and for
    # each activity level record the best expression attainable in that group.
    budget = 10
    grid = np.linspace(0.0, 1.0, 80)
    for r in series:
        if r.dist is None:
            continue
        med = median_attainment_surface(r.dist, budget, grid, seed=seed)
        ax.plot(grid, med, lw=1.8, color=r.color, label=r.label)
    ax.set_xlabel("normalized activity level $a$")
    ax.set_ylabel("median best expression with activity $\\geq a$")
    ax.set_title(f"Median attainment surface ($N={budget}$, equal groups)")
    ax.legend(loc="lower left")

    ax = axes[2]
    for r in series:
        y = r.sweep("expected_hypervolume_N", n_values)
        ax.plot(n_values, y, "-o", ms=4, lw=1.5, color=r.color, label=r.label)
    ax.set_xscale("log")
    ax.set_xlabel("screening budget $N$")
    ax.set_ylabel("expected hypervolume")
    ax.set_title("Expected hypervolume vs budget")

    fig.suptitle("Figure C — Experiment B: multi-objective optimization "
                 "(reference point $(0,0)$, fixed normalization)",
                 y=1.05, fontsize=11)
    save(fig, out_dir, "figureC_multi_objective")



def median_attainment_surface(dist: pd.DataFrame, budget: int, grid: np.ndarray,
                              n_groups: int = 4000, seed: int = 7) -> np.ndarray:
    """Median over groups of `budget` draws of
    `max{expression_i : activity_i >= a}`, as a function of `a`.

    Common random numbers across models: the uniforms depend only on
    `(seed, n_groups, budget)`, so each model is evaluated on the same
    randomness and the curves are directly comparable.
    """
    p = dist["prob_joint"].to_numpy()
    p = p / p.sum()
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    u = np.random.default_rng(seed).random((n_groups, budget))
    idx = np.searchsorted(cdf, u)
    act = dist["activity_normalized"].to_numpy()[idx]      # [G, N]
    exp = dist["expression_normalized"].to_numpy()[idx]

    # [G, N, J] -> best expression among points clearing each activity level
    ok = act[:, :, None] >= grid[None, None, :]
    vals = np.where(ok, exp[:, :, None], 0.0)
    return np.median(vals.max(axis=1), axis=0)


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Non-dominated subset of `[n, 2]`, both objectives maximised."""
    order = np.lexsort((-points[:, 1], -points[:, 0]))
    best_y = -np.inf
    keep = []
    for i in order:
        if points[i, 1] > best_y:
            keep.append(i)
            best_y = points[i, 1]
    return points[keep]


# -------------------------------------------------------------- Figure D


def figure_b2_crossover(groups: dict[str, list[Path]], base: Run, out_dir: Path,
                        step: int, n_values: list[int]) -> None:
    """Expected best-of-N gain vs screening budget, aggregated over seeds.

    Reads the N sweep out of each run's `metrics.csv` at a chosen step rather
    than from `final_metrics.json`, so the comparison can be made at the budget
    where training is still stable instead of only at the end of the run. Bands
    are the full seed range, not a standard error: with three seeds the range is
    the honest summary.
    """
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    base_vals = np.array([base.final.get(f"expected_max_activity_N{n}", np.nan)
                          for n in n_values])

    for key, paths in groups.items():
        rows = []
        for path in paths:
            m = pd.read_csv(Path(path) / "metrics.csv").set_index("step")
            rows.append([m[f"eval/expected_max_activity_N{n}"].dropna()[step]
                         for n in n_values])
        g = np.array(rows) - base_vals
        colour = PALETTE.get(key, "#111827")
        label = LABELS.get(key, key)
        ax.plot(n_values, g.mean(axis=0), "o-", color=colour, lw=1.8, ms=5,
                label=f"{label} (n={len(paths)} seeds)")
        ax.fill_between(n_values, g.min(axis=0), g.max(axis=0),
                        color=colour, alpha=0.18, lw=0)

    ax.axhline(0, ls="--", lw=1.1, color=PALETTE["base"])
    ax.set_xscale("log")
    ax.set_xlabel("screening budget $N$")
    ax.set_ylabel("gain in expected best-of-$N$ over base ESM2")
    ax.set_title(f"Crossover at step {step}\n(bands = full seed range)")
    ax.legend(loc="upper left")
    save(fig, out_dir, "figureB2_crossover")


def figure_d_diagnostics(runs: list[Run], base: Run | None, out_dir: Path,
                         measured_csv: Path | None, fold: int = 0) -> None:
    """Predictor accuracy by position (where labels exist), entropy change by
    position, and the predicted-fitness distribution across positions."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    ref = base if base is not None else (runs[0] if runs else None)

    # --- predictor performance by mutation position (real labels only)
    ax = axes[0]
    if measured_csv is not None and measured_csv.exists() and ref is not None \
            and ref.dist is not None:
        from scipy.stats import spearmanr
        meas = pd.read_csv(measured_csv)
        d = ref.dist.merge(meas, on="mutation", how="inner")
        held = d[d[f"fold{fold}_split"] == "test"]
        rows = []
        for pos, grp in held.groupby("position"):
            if len(grp) >= 5:
                rho = spearmanr(grp["activity"], grp["activity_measured"]).correlation
                if np.isfinite(rho):
                    rows.append((pos, rho, len(grp)))
        if rows:
            arr = np.array(rows)
            ax.scatter(arr[:, 0], arr[:, 1], s=10, color="#2563eb", alpha=0.75)
            ax.axhline(0, ls="--", lw=1, color="#6b7280")
            ax.axhline(np.median(arr[:, 1]), ls=":", lw=1.2, color="#dc2626",
                       label=f"median $\\rho$ = {np.median(arr[:, 1]):.2f}")
            ax.legend(loc="lower right")
            ax.set_title(f"Predictor accuracy by position\n"
                         f"(fold-{fold} held-out, $\\geq$5 labels: "
                         f"{len(rows)} positions)")
        else:
            ax.set_title("Predictor accuracy by position\n(insufficient labels)")
        ax.set_ylim(-1.05, 1.05)
    else:
        ax.text(0.5, 0.5, "measured labels unavailable", ha="center", va="center",
                transform=ax.transAxes, color="#6b7280")
        ax.set_title("Predictor accuracy by position")
    ax.set_xlabel("residue position")
    ax.set_ylabel("Spearman $\\rho$ (activity)")

    # --- change in conditional amino-acid entropy by position
    ax = axes[1]
    if base is not None and base.dist is not None:
        base_h = conditional_entropy_by_position(base.dist)
        shown = [r for r in runs if r.key in ("mean_activity", "best_of_n")] or runs
        for r in shown:
            if r.dist is None:
                continue
            h = conditional_entropy_by_position(r.dist)
            common = base_h.index.intersection(h.index)
            ax.scatter(base_h[common].to_numpy(),
                       (h[common] - base_h[common]).to_numpy(),
                       s=7, alpha=0.5, edgecolors="none", color=r.color,
                       label=f"{r.label} (mean {np.mean(h[common] - base_h[common]):+.2f})")
        ax.axhline(0, ls="--", lw=1, color=PALETTE["base"])
        leg = ax.legend(loc="lower left", markerscale=2.5)
        for hh in leg.legend_handles:
            hh.set_alpha(1.0)
    ax.set_xlabel("base ESM2 conditional entropy (nats)")
    ax.set_ylabel("$\\Delta$ entropy vs base (nats)")
    ax.set_title("Entropy change by position\n(sharpening vs where ESM2 was uncertain)")

    # --- predicted fitness across positions
    ax = axes[2]
    if ref is not None and ref.dist is not None:
        stats = ref.dist.groupby("position")["activity"].agg(["min", "mean", "max"])
        ax.fill_between(stats.index, stats["min"], stats["max"], alpha=0.25,
                        color="#2563eb", lw=0, label="min-max over 19 substitutions")
        ax.plot(stats.index, stats["mean"], lw=0.9, color="#1d4ed8", label="mean")
        ax.legend(loc="lower right")
    ax.set_xlabel("residue position")
    ax.set_ylabel("predicted activity")
    ax.set_title("Predicted fitness across positions")

    fig.suptitle("Figure D — distribution diagnostics (all panels from real "
                 "predictor output and measured labels)", y=1.05, fontsize=11)
    save(fig, out_dir, "figureD_diagnostics")


def conditional_entropy_by_position(dist: pd.DataFrame) -> pd.Series:
    def h(g):
        p = g["prob_aa_given_position"].to_numpy()
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())
    return dist.groupby("position").apply(h, include_groups=False)


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(REPO / "results"))
    ap.add_argument("--runs", nargs="+", required=True,
                    help="run directory names under --results-dir")
    ap.add_argument("--base", help="run directory of the pretrained baseline")
    ap.add_argument("--out", default=None, help="output directory for the figures")
    ap.add_argument("--n-values", type=int, nargs="+",
                    default=[1, 2, 5, 10, 20, 50, 100])
    ap.add_argument("--measured-labels", default=str(REPO / "data" / "measured_labels_fold0.csv"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--figures", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--crossover-step", type=int, default=None,
                    help="for figure B2: step at which to read the N sweep")
    ap.add_argument("--crossover-group", action="append", default=[],
                    help="for figure B2: KEY=run1,run2,... (repeatable)")
    args = ap.parse_args()

    rd = Path(args.results_dir)
    out_dir = Path(args.out) if args.out else rd / "figures"
    runs = [Run(rd / n) for n in args.runs]
    base = Run(rd / args.base, key="base") if args.base else None

    act_runs = [r for r in runs if r.key in ("mean_activity", "best_of_n")]
    mo_runs = [r for r in runs if r.key in ("scalarized", "hypervolume",
                                            "mean_activity", "mean_expression")]

    if "A" in args.figures:
        figure_a_training_curves(runs, base, out_dir)
    if "B" in args.figures:
        figure_b_best_of_n(act_runs or runs, base, args.n_values, out_dir)
    if "B2" in args.figures:
        if not args.crossover_group or args.crossover_step is None:
            raise SystemExit("figure B2 needs --crossover-step and --crossover-group")
        groups = {}
        for spec in args.crossover_group:
            key, _, names = spec.partition("=")
            groups[key] = [rd / n for n in names.split(",") if n]
        figure_b2_crossover(groups, base, out_dir, args.crossover_step,
                            args.n_values)
    if "C" in args.figures:
        figure_c_multi_objective(
            [r for r in (mo_runs or runs) if r.key != "mean_activity"] or runs,
            base, args.n_values, out_dir,
        )
    if "D" in args.figures:
        figure_d_diagnostics(runs, base, out_dir,
                             Path(args.measured_labels), args.fold)


if __name__ == "__main__":
    main()
