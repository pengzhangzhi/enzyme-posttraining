"""Experiment G figures.

Reads ONLY the exported aggregate tables -- never a checkpoint, never a
per-candidate prediction file -- so every panel rebuilds from what is
committed.  Each figure also writes the rows it plots to
``figures/<name>_source.csv``.

Run:  ./env/bin/python results/calibrated_rewards/scripts/figures_g.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common_g as C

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

# Okabe-Ito, colourblind-safe; identical to Experiments D, E and F.
BLUE, ORANGE, GREEN, PINK = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
GREY, DARK, YELLOW, SKY = "#BBBBBB", "#4D4D4D", "#E69F00", "#56B4E9"

MCOLOR = {
    "original": DARK, "linear": GREY, "binary": ORANGE, "binned": BLUE,
    "isotonic": GREEN, "lsc": PINK, "lsc_paper": YELLOW,
    "standard": DARK, "pretrained": DARK, "uniform": GREY,
}
SHORT = {
    "original": "original", "linear": "linear", "binary": "binary",
    "binned": "binned", "isotonic": "isotonic", "lsc": "LSC (fitted)",
    "lsc_paper": "LSC (published)", "standard": "standard",
    "pretrained": "pretrained", "uniform": "uniform",
}

SOURCES = {
    "G_A_calibration": ["dev_reliability.csv", "calibration_curve.csv",
                        "calibration_paired.csv"],
    "G_B_replication": ["dev_reliability.csv", "dev_saturation.csv",
                        "dev_ranking.csv"],
    "G_C_estimator": ["run_estimates.csv", "bias_decomposition.csv",
                      "calibration_transfer.csv"],
    "G_D_post_training": ["primary_results.csv", "appendix_results.csv",
                          "arm_quintiles.csv", "arm_comparison.csv",
                          "reproducibility.csv", "variance_components.csv"],
}


def save(fig, name: str, source: pd.DataFrame) -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"{name}.{ext}")
    plt.close(fig)
    source.to_csv(C.FIGURES / f"{name}_source.csv", index=False,
                  float_format="%.17g")
    print(f"wrote figures/{name}.pdf + .png + _source.csv ({len(source)} rows)")


def panel_letter(ax, letter, y=1.10):
    ax.text(0.0, y, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=10, va="bottom", ha="left")


# ---------------------------------------------------------------- figure A
def figure_a():
    """Predicted vs measured: the calibration curve, the maps, and what they buy."""
    rel = C.read_table("dev_reliability.csv")
    cur = C.read_table("calibration_curve.csv")
    pr = C.read_table("calibration_paired.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))

    ax = axes[0]
    ax.errorbar(rel.score_mean, rel.measured_mean,
                yerr=[rel.measured_mean - rel.measured_mean_lo,
                      rel.measured_mean_hi - rel.measured_mean],
                fmt="o", ms=4.5, color=BLUE, capsize=2, lw=1.2, zorder=3,
                label="conditional mean (95% CI)")
    a, b = np.polyfit(rel.score_mean, rel.measured_mean, 1)
    xs = np.linspace(rel.score_mean.min(), rel.score_mean.max(), 50)
    ax.plot(xs, a * xs + b, "--", color=GREY, lw=1.2, zorder=2,
            label="best affine fit")
    ax.set_xlabel("predicted activity score (standardised)")
    ax.set_ylabel("measured activity")
    ax.set_title("a    Flat at the bottom,\nsteep at the top", loc="left")
    ax.legend(loc="upper left")

    ax = axes[1]
    for m in C.METHODS_POST:
        if m == "linear":
            continue  # identical to `original` after the affine fit
        if m in cur.columns:
            ax.plot(cur.score, cur[m], color=MCOLOR[m], label=SHORT[m],
                    lw=1.4, ls="--" if m == "original" else "-")
    ax.set_xlabel("predicted activity score (standardised)")
    ax.set_ylabel("reward, on the measured scale")
    ax.set_title("b    Reward representations\n(shape is all that matters)", loc="left")
    ax.legend(loc="upper left", ncol=1)

    ax = axes[2]
    sub = pr[pr.method != "original"].copy()
    y = np.arange(len(sub))
    ax.barh(y, sub.delta_mse_vs_original * 1e4,
            color=[MCOLOR[m] for m in sub.method], height=0.62)
    ax.errorbar(sub.delta_mse_vs_original * 1e4, y,
                xerr=[(sub.delta_mse_vs_original - sub.delta_lo) * 1e4,
                      (sub.delta_hi - sub.delta_mse_vs_original) * 1e4],
                fmt="none", ecolor=DARK, capsize=2, lw=1.0)
    ax.axvline(0, color=DARK, lw=1.0)
    lin = sub.index[sub.method == "linear"]
    if len(lin):
        ax.annotate("exactly 0\n(affine control)", xy=(0, list(sub.method).index("linear")),
                    xytext=(6, 0), textcoords="offset points", fontsize=7,
                    va="center", ha="left", color=DARK)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[m] for m in sub.method])
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta$ out-of-sample MSE vs original ($\times 10^{-4}$)")
    ax.set_title("c    Only the conditional-mean maps\nimprove prediction", loc="left")

    for ax, L in zip(axes, "abc"):
        panel_letter(ax, "")  # letters are folded into the titles
    fig.suptitle("Calibrating the reward model on DEV (fold-1..4 test, "
                 "out-of-fold predictions, n = 5109)", y=1.02, fontsize=10)
    fig.subplots_adjust(wspace=0.32)

    src = pd.concat([
        rel.assign(panel="a"),
        cur.melt(id_vars="score", var_name="method", value_name="reward").assign(panel="b"),
        pr.assign(panel="c"),
    ], ignore_index=True)
    save(fig, "G_A_calibration", src)


# ---------------------------------------------------------------- figure B
def figure_b():
    """Does Experiment F's reliability picture replicate out of sample?"""
    rel = C.read_table("dev_reliability.csv")
    sat = C.read_table("dev_saturation.csv")
    rk = C.read_table("dev_ranking.csv")
    rk_all = rk
    rk = rk[rk.grouping == "measured"]

    # Experiment F's published EVAL numbers, read from its committed tables.
    f_dir = C.REPO / "results" / "experimental_mean_analysis" / "tables"
    # Experiment F's own column names differ; rename to G's schema rather than
    # touching F's committed tables.
    f_rel = (pd.read_csv(f_dir / "decile_reliability.csv")
             .query("population == @C.P_HELD")
             .rename(columns={"measured_mean_ci_lo": "measured_mean_lo",
                              "measured_mean_ci_hi": "measured_mean_hi"}))
    f_sat = (pd.read_csv(f_dir / "saturation_test.csv")
             .query("population == @C.P_HELD")
             .rename(columns={"detail": "contrast", "statistic": "observed"}))

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))

    ax = axes[0]
    ax.errorbar(rel.decile, rel.measured_mean,
                yerr=[rel.measured_mean - rel.measured_mean_lo,
                      rel.measured_mean_hi - rel.measured_mean],
                fmt="o-", ms=4, color=BLUE, capsize=2, lw=1.3,
                label=f"DEV, out-of-fold (n = {int(rel.n.sum())})")
    ax.errorbar(f_rel.decile, f_rel.measured_mean,
                yerr=[f_rel.measured_mean - f_rel.measured_mean_lo,
                      f_rel.measured_mean_hi - f_rel.measured_mean],
                fmt="s--", ms=4, color=ORANGE, capsize=2, lw=1.3,
                label=f"EVAL, Experiment F (n = {int(f_rel.n.sum())})")
    ax.set_xlabel("predicted score decile")
    ax.set_ylabel("measured activity")
    ax.set_title("a    Monotone rise replicates", loc="left")
    ax.legend(loc="upper left")

    ax = axes[1]
    pairs = ["decile10_minus_decile9", "decile10_minus_decile8", "decile9_minus_decile8"]
    lbl = ["10 - 9", "10 - 8", "9 - 8"]
    x = np.arange(len(pairs))
    for off, (df, col, name) in enumerate([(sat, BLUE, "DEV"), (f_sat, ORANGE, "EVAL (F)")]):
        d = df.set_index("contrast").reindex(pairs)
        ax.errorbar(x + (off - 0.5) * 0.18, d.observed,
                    yerr=[d.observed - d.ci_lo, d.ci_hi - d.observed],
                    fmt="o", ms=4.5, color=col, capsize=2, lw=1.2, label=name)
        ax.plot(x + (off - 0.5) * 0.18, d.null_mean, "_", ms=11, color=col,
                alpha=0.75, label="_nolegend_" if off else "matched null")
    ax.axhline(0, color=DARK, lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(lbl)
    ax.set_xlabel("decile contrast")
    ax.margins(y=0.12)
    ax.set_ylabel("difference in measured mean")
    ax.set_title("b    Saturation is weaker on DEV\nthan Experiment F reported", loc="left")
    ax.legend(loc="upper left")

    ax = axes[2]
    off = rk[(rk.group_i != rk.group_j) & (rk.group_j > rk.group_i)]
    gap = (off.group_j - off.group_i).to_numpy()
    for g in sorted(set(gap)):
        ax.scatter(np.full((gap == g).sum(), g), off.auc.to_numpy()[gap == g],
                   color=BLUE, s=26, zorder=3)
    ax.plot(sorted(set(gap)), [off.auc.to_numpy()[gap == g].mean() for g in sorted(set(gap))],
            "-", color=BLUE, lw=1.4, zorder=2)
    win = rk[rk.group_i == rk.group_j].within_spearman.mean()
    ax.axhline(0.5, color=DARK, lw=1.0, ls=":")
    ax.set_xticks(sorted(set(gap)))
    ax.set_xlabel("quintiles apart (measured)")
    ax.set_ylabel("pairwise ranking accuracy (AUC)")
    ax.set_title(f"c    Coarse works, fine does not\n(within-quintile "
                 r"$\rho$" f" = {win:+.3f})", loc="left")

    fig.suptitle("Replicating Experiment F's reliability findings on a disjoint "
                 "population", y=1.02, fontsize=10)
    fig.subplots_adjust(wspace=0.40)

    src = pd.concat([rel.assign(panel="a", source="dev"),
                     f_rel.assign(panel="a", source="eval_experiment_f"),
                     sat.assign(panel="b", source="dev"),
                     f_sat.assign(panel="b", source="eval_experiment_f"),
                     rk_all.assign(panel="c", source="dev")], ignore_index=True)
    save(fig, "G_B_replication", src)


# ---------------------------------------------------------------- figure C
def figure_c():
    """Calibration as *estimation*: accurate maps, worse estimates."""
    est = C.read_table("run_estimates.csv")
    dec = C.read_table("bias_decomposition.csv")
    tr = C.read_table("calibration_transfer.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))

    ax = axes[0]
    shown = [m for m in ("binned", "lsc_paper", "original") if f"est_{m}" in est]
    vals = [est[f"est_{m}"] for m in shown]
    lo = float(min(est.measured_mean.min(), min(v.min() for v in vals)))
    hi = float(max(est.measured_mean.max(), max(v.max() for v in vals)))
    pad = 0.06 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color=DARK, lw=1.1,
            zorder=2, label="unbiased")
    for m in shown:
        ax.scatter(est.measured_mean, est[f"est_{m}"], s=9, alpha=0.6,
                   color=MCOLOR[m], label=SHORT[m], zorder=3,
                   edgecolor="none")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("measured mean activity (322 frozen runs)")
    ax.set_ylabel("estimated mean activity")
    ax.set_title("a    Estimates track the measured mean,\nmostly above the diagonal",
                 loc="left")
    ax.legend(loc="upper left", fontsize=7.5)

    ax = axes[1]
    d = dec[dec.run_kind == "meanact_eta100"].copy()
    y = np.arange(len(d))
    ax.barh(y - 0.19, d.bias_map_error, height=0.36, color=SKY,
            label="map error (the calibration's own fault)")
    ax.barh(y + 0.19, d.bias_proposal_reweighting, height=0.36, color=ORANGE,
            label="proposal reweighting (shared by all maps)")
    ax.plot(d.bias_total, y, "D", ms=4.5, color=DARK, label="total bias", zorder=4)
    ax.axvline(0, color=DARK, lw=1.0)
    ax.set_yticks(y)
    tight = {"lsc": "LSC fit", "lsc_paper": "LSC pub"}
    ax.set_yticklabels([tight.get(m, SHORT[m]) for m in d.method])
    ax.invert_yaxis()
    ax.set_xlabel("contribution to estimation bias")
    ax.set_title("b    The most accurate maps carry\nthe largest total bias", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=7,
              ncol=3, columnspacing=1.0, handlelength=1.4, borderaxespad=0.0)

    ax = axes[2]
    ax.plot(tr.bin, tr.dev_fitted_mean, "o-", color=BLUE, ms=4,
            label="DEV-fitted conditional mean")
    ax.plot(tr.bin, tr.eval_actual_mean, "s--", color=ORANGE, ms=4,
            label="EVAL actual")
    ax.set_xlabel("DEV score decile")
    ax.set_ylabel("measured activity")
    ax.set_title(f"c    Cross-fold transfer holds\n(mean |error| = "
                 f"{tr.transfer_error.abs().mean():.4f})", loc="left")
    ax.legend(loc="upper left")

    fig.suptitle("Calibrated predictions as estimators of a post-trained model's "
                 "measured mean", y=1.02, fontsize=10)
    fig.subplots_adjust(wspace=0.34)

    src = pd.concat([est.assign(panel="a"), dec.assign(panel="b"),
                     tr.assign(panel="c")], ignore_index=True)
    save(fig, "G_C_estimator", src)


# ---------------------------------------------------------------- figure D
def figure_d():
    """The primary endpoint, against the pipeline's own noise floor."""
    res = C.read_table("primary_results.csv")
    res = res[res.seed_set == "all available"]
    ps = C.read_table("appendix_results.csv")
    qq = C.read_table("arm_quintiles.csv")
    comp = C.read_table("arm_comparison.csv")
    comp = comp[(comp.seed_set == "extended_all_seeds") & (comp.reference == "original")]
    rep = C.read_table("reproducibility.csv")
    vc = C.read_table("variance_components.csv").iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5))

    order = [m for m in ("uniform", "pretrained", "standard") + C.METHODS_POST
             if m in set(res.method)]
    r = res.set_index("method").loc[order]

    ax = axes[0]
    y = np.arange(len(r))
    ax.barh(y, r.experimental_mean, color=[MCOLOR.get(m, GREY) for m in order],
            height=0.62, zorder=2)
    for i, m in enumerate(order):
        pts = ps[ps.arm == m].experimental_mean.to_numpy()
        if len(pts):
            ax.scatter(pts, np.full(len(pts), i), s=11, color="white",
                       edgecolor=DARK, linewidth=0.6, zorder=4)
    if "standard" in r.index:
        ax.axvline(float(r.loc["standard", "experimental_mean"]), color=DARK,
                   ls="--", lw=1.1, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(m, m) for m in order])
    ax.invert_yaxis()
    ax.set_xlim(left=0.19)
    ax.set_xlabel("experimental mean activity")
    ax.set_title("a    Primary endpoint\n(dots = individual runs)", loc="left")

    # --- the panel that carries the conclusion.
    # The reference band is not a power calculation.  It is the measured spread
    # of an analytically exact no-op: `linear` is a positive affine rescaling
    # of the reward, and train.py's weights are invariant to exactly that, so
    # the two arms are the same training signal.  Anything inside the band is
    # indistinguishable from changing nothing.
    ax = axes[1]
    nl = C.read_table("affine_null.csv")
    c = comp[comp.method != "linear"].sort_values("delta_vs_reference")
    y = np.arange(len(c))
    band = float(vc.affine_null_max_abs)
    ax.axvspan(-band, band, color=GREY, alpha=0.30, zorder=1,
               label="exact no-op control")
    ax.barh(y, c.delta_vs_reference, color=[MCOLOR.get(m, GREY) for m in c.method],
            height=0.58, zorder=3)
    ax.scatter(nl.difference, np.full(len(nl), len(c) - 0.35), s=14,
               color="white", edgecolor=DARK, linewidth=0.6, zorder=4,
               label="no-op, per seed")
    ax.axvline(0, color=DARK, lw=1.0, zorder=5)
    ax.set_yticks(list(y) + [len(c) - 0.35])
    tight = {"lsc": "LSC fit", "lsc_paper": "LSC pub"}
    ax.set_yticklabels([tight.get(m, SHORT.get(m, m)) for m in c.method]
                       + ["(no-op)"])
    ax.invert_yaxis()
    ax.set_ylim(len(c) + 0.35, -1.25)  # headroom so the legend clears the bars
    ax.set_xlabel("difference from the identity-calibrated arm")
    ax.set_title("b    Every difference is smaller\nthan changing nothing at all",
                 loc="left")
    ax.legend(loc="upper left", fontsize=6.5, framealpha=0.95)

    ax = axes[2]
    for m in [m for m in order if m not in ("uniform", "pretrained")]:
        d = qq[qq.method == m]
        if len(d):
            ax.plot(d.quintile, d.mass_minus_pretrained, "o-", ms=3.5,
                    color=MCOLOR.get(m, GREY), label=SHORT.get(m, m), lw=1.2)
    ax.axhline(0, color=DARK, lw=1.0)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("measured activity quintile")
    ax.set_ylabel("proposal mass, minus pretrained")
    ax.set_title("c    All arms move mass\nthe same way", loc="left")
    ax.legend(loc="lower right", fontsize=6.0, ncol=2, framealpha=0.95)

    fig.suptitle("Post-training with calibrated rewards (EVAL = fold-0 test, "
                 "n = 1278)", y=1.02, fontsize=10)
    fig.subplots_adjust(wspace=0.38)

    src = pd.concat([res.assign(panel="a"), ps.assign(panel="a"),
                     comp.assign(panel="b"), rep.assign(panel="b"),
                     nl.assign(panel="b"),
                     qq.assign(panel="c")], ignore_index=True)
    save(fig, "G_D_post_training", src)


def main() -> None:
    figure_a()
    figure_b()
    figure_c()
    figure_d()


if __name__ == "__main__":
    main()
