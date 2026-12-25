"""Experiment F figures.

Reads ONLY the exported aggregate tables, never a checkpoint and never a
per-candidate prediction file, so every panel can be rebuilt from what is
committed.  Each figure also writes the aggregate rows it plots to
``figures/<name>_source.csv``, as the brief requires.

Run:  ./env/bin/python results/experimental_mean_analysis/scripts/figures_f.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common_f as C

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

# Okabe-Ito, colourblind-safe; identical to the Experiment D and E figures.
BLUE, ORANGE, GREEN, PINK = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
GREY, DARK, YELLOW, SKY = "#BBBBBB", "#4D4D4D", "#E69F00", "#56B4E9"

METHOD_COLOR = {
    "uniform": GREY, "pretrained": DARK, "mean_activity": BLUE,
    "best_of_n": ORANGE, "scalarized": GREEN, "hypervolume": PINK,
}
OBJECTIVE_COLOR = {
    "mean_activity": BLUE, "best_of_n": ORANGE, "scalarized": GREEN,
    "hypervolume": PINK, "preference_best_of_n": YELLOW,
}

SOURCES = {
    "F_A_experimental_distribution": ["experimental_distribution.csv",
                                      "mean_decomposition.csv"],
    "F_B_predictor_calibration": ["decile_reliability.csv", "saturation_test.csv"],
    "F_C_concordance_heatmap": ["pairwise_concordance.csv"],
    "F_D_mean_transfer": ["run_mean_changes.csv", "mean_transfer.csv"],
}

HELD = C.P_HELD
HELD_NOTE = "Held out from the reward predictor (fold-0 test, n = 1278)"


def save(fig, name, source: pd.DataFrame):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"{name}.{ext}")
    plt.close(fig)
    source.to_csv(C.FIGURES / f"{name}_source.csv", index=False,
                  float_format="%.17g")
    print(f"wrote figures/{name}.pdf + .png + _source.csv ({len(source)} rows)")


def panel_letter(ax, letter, y=1.12):
    ax.text(0.0, y, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=10, va="bottom", ha="left")


# ---------------------------------------------------------------- figure A
def figure_a():
    t1 = C.read_table("experimental_distribution.csv")
    dec = C.read_table("mean_decomposition.csv")
    t1 = t1[t1.population == HELD]
    dec = dec[dec.population == HELD]

    methods = [m for m in C.METHOD_ORDER]
    x = np.arange(C.N_REGIONS)
    w = 0.14

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.3))

    ax = axes[0]
    for k, m in enumerate(methods):
        g = t1[t1.method == m].sort_values("region")
        ax.bar(x + (k - (len(methods) - 1) / 2) * w, g.mass, w,
               yerr=g.mass_seed_sd.fillna(0), capsize=0, error_kw=dict(lw=0.8),
               color=METHOD_COLOR[m], label=C.METHOD_LABEL[m])
    ax.axhline(0.2, color=DARK, ls=":", lw=1.0)
    ax.annotate("uniform = 0.20", (-0.45, 0.207), fontsize=7, color=DARK)
    ax.set_xticks(x); ax.set_xticklabels(C.REGION_LABELS, rotation=20, ha="right")
    ax.set_ylabel("probability mass")
    ax.set_title("Mass per measured-activity quintile")
    ax.legend(loc="upper left", ncol=2, fontsize=7)
    panel_letter(ax, "a")

    ax = axes[1]
    for k, m in enumerate(methods[2:]):
        g = dec[dec.method == m].sort_values("region")
        ax.bar(x + (k - 1.5) * 0.2, g.delta_mass, 0.2,
               yerr=g.delta_mass_seed_sd.fillna(0), capsize=0,
               error_kw=dict(lw=0.8), color=METHOD_COLOR[m],
               label=C.METHOD_LABEL[m])
    ax.axhline(0, color=DARK, lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(C.REGION_LABELS, rotation=20, ha="right")
    ax.set_ylabel("change in mass vs pretrained")
    ax.set_title("Post-training drains the bottom quintiles")
    panel_letter(ax, "b")

    ax = axes[2]
    for k, m in enumerate(methods[2:]):
        g = dec[dec.method == m].sort_values("region")
        ax.bar(x + (k - 1.5) * 0.2, g.contribution_centred_total, 0.2,
               yerr=g.contribution_centred_total_seed_sd.fillna(0), capsize=0,
               error_kw=dict(lw=0.8), color=METHOD_COLOR[m])
    ax.axhline(0, color=DARK, lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(C.REGION_LABELS, rotation=20, ha="right")
    ax.set_ylabel("contribution to change in mean")
    ax.set_title("Where the measured gain comes from")
    panel_letter(ax, "c")

    fig.suptitle(HELD_NOTE, y=1.0, fontsize=9, color=DARK)
    fig.tight_layout(w_pad=2.0)
    src = pd.concat([
        t1.assign(panel="a")[["panel", "method", "region_label", "mass",
                              "mass_seed_sd", "experimental_mean"]],
        dec.assign(panel="b+c")[["panel", "method", "region_label", "delta_mass",
                                 "delta_mass_seed_sd",
                                 "contribution_centred_total",
                                 "contribution_centred_total_seed_sd"]],
    ], ignore_index=True)
    save(fig, "F_A_experimental_distribution", src)


# ---------------------------------------------------------------- figure B
def figure_b():
    dr = C.read_table("decile_reliability.csv")
    d = dr[dr.population == HELD].sort_values("decile")
    x = d.decile.to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3))

    ax = axes[0]
    ax.fill_between(x, d.null_measured_mean_ci_lo, d.null_measured_mean_ci_hi,
                    color=GREY, alpha=0.55,
                    label="correlation-matched\ntail-neutral null")
    ax.plot(x, d.null_measured_mean, color=DARK, ls="--", lw=1.1)
    ax.errorbar(x, d.measured_mean,
                yerr=[d.measured_mean - d.measured_mean_ci_lo,
                      d.measured_mean_ci_hi - d.measured_mean],
                marker="o", ms=4, color=BLUE, capsize=2, lw=1.6,
                label="observed")
    ax.set_xticks(x)
    ax.set_xlabel("decile of predicted activity score")
    ax.set_ylabel("mean measured activity")
    ax.set_title("Calibration flattens in the top two deciles")
    ax.legend(loc="upper left", fontsize=7.5)
    panel_letter(ax, "a")

    ax = axes[1]
    ax.axhline(0, color=DARK, lw=0.9)
    ax.errorbar(x, d.within_decile_spearman,
                yerr=[d.within_decile_spearman - d.within_decile_spearman_ci_lo,
                      d.within_decile_spearman_ci_hi - d.within_decile_spearman],
                marker="s", ms=4, color=ORANGE, capsize=2, lw=1.4,
                label="observed")
    ax.plot(x, d.null_within_decile_spearman, color=DARK, ls="--", lw=1.1,
            label="tail-neutral null")
    ax.set_xticks(x)
    ax.set_xlabel("decile of predicted activity score")
    ax.set_ylabel("within-decile Spearman")
    ax.set_title("Within-decile ranking is mostly\nindistinguishable from zero")
    ax.legend(loc="upper right", fontsize=7.5)
    panel_letter(ax, "b")

    fig.suptitle(HELD_NOTE, y=1.0, fontsize=9, color=DARK)
    fig.tight_layout(w_pad=2.0)
    save(fig, "F_B_predictor_calibration", d)


# ---------------------------------------------------------------- figure C
def figure_c():
    pc = C.read_table("pairwise_concordance.csv")
    pc = pc[pc.population == HELD]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    fig.subplots_adjust(wspace=0.55)
    # The panel letter is folded into the title here: these axes carry a
    # two-line suptitle above them, and a free-floating letter collides with it.
    titles = {"experimental_quintile": "a    Grouped by MEASURED quintile\n"
                                       "(is the predictor right?)",
              "predicted_quintile": "b    Grouped by PREDICTED quintile\n"
                                    "(what a screen actually sees)"}
    for ax, cond, letter in zip(axes, ("experimental_quintile",
                                      "predicted_quintile"), "ab"):
        g = pc[pc.conditioning == cond]
        m = np.full((C.N_REGIONS, C.N_REGIONS), np.nan)
        for r in g.itertuples():
            m[r.group_i, r.group_j] = r.concordance
        im = ax.imshow(m, cmap="RdBu_r", vmin=0.0, vmax=1.0)
        for i in range(C.N_REGIONS):
            for j in range(C.N_REGIONS):
                if i == j:
                    ax.text(j, i, "--", ha="center", va="center", fontsize=8,
                            color=DARK)
                else:
                    v = m[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=7.5,
                            color="white" if abs(v - 0.5) > 0.28 else DARK)
        ax.set_xticks(range(C.N_REGIONS))
        ax.set_xticklabels(C.REGION_LABELS, rotation=35, ha="right")
        ax.set_yticks(range(C.N_REGIONS))
        ax.set_yticklabels(C.REGION_LABELS)
        ax.set_xlabel("higher group (j)")
        if letter == "a":
            ax.set_ylabel("lower group (i)")
        ax.set_title(titles[cond], fontweight="normal")
        ax.grid(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.028, pad=0.02)
    cb.set_label("P(predictor ranks j above i)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(HELD_NOTE + "\ncoarse comparisons stay reliable (0.90 for bottom "
                 "vs top) while adjacent bands do not (0.62)",
                 y=1.08, fontsize=8.5, color=DARK)
    save(fig, "F_C_concordance_heatmap", pc)


# ---------------------------------------------------------------- figure D
def figure_d():
    ch = C.read_table("run_mean_changes.csv")
    tr = C.read_table("mean_transfer.csv")
    g = ch[ch.population == HELD]
    r = tr[tr.population == HELD].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4),
                             gridspec_kw=dict(width_ratios=[1.25, 1.0]))

    ax = axes[0]
    ax.axhline(0, color=DARK, lw=0.9)
    ax.axvline(0, color=DARK, lw=0.9)
    for obj, sub in g.groupby("objective"):
        ax.scatter(sub.delta_predicted_mean, sub.delta_experimental_mean, s=13,
                   alpha=0.75, linewidths=0, color=OBJECTIVE_COLOR.get(obj, GREY),
                   label=f"{obj} ({len(sub)})")
    ax.set_xlabel("change in predicted mean reward")
    ax.set_ylabel("change in measured mean activity")
    ax.set_title(f"Mean transfers: Spearman {r.spearman:+.2f} "
                 f"[{r.spearman_ci_lo_cluster:+.2f}, "
                 f"{r.spearman_ci_hi_cluster:+.2f}]")
    ax.legend(loc="upper left", fontsize=6.8, ncol=1)
    ax.annotate(f"{r.frac_predicted_up_measured_down:.0%} of runs improve the\n"
                f"prediction and worsen the measurement",
                xy=(0.97, 0.06), xycoords="axes fraction", ha="right",
                fontsize=7, color=ORANGE)
    panel_letter(ax, "a")

    ax = axes[1]
    labels = ["both\nimprove", "predicted up\nmeasured down",
              "predicted down\nmeasured up", "both\nworsen"]
    vals = [r.frac_both_improve, r.frac_predicted_up_measured_down,
            r.frac_predicted_down_measured_up, r.frac_both_worsen]
    ax.bar(range(4), vals, 0.62, color=[GREEN, ORANGE, SKY, GREY])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_ylabel(f"fraction of {int(r.n_runs)} frozen runs")
    ax.set_title("Three runs in four raise the measured mean")
    panel_letter(ax, "b")

    fig.suptitle(HELD_NOTE + f"; {int(r.n_runs)} runs in "
                 f"{int(r.n_config_families)} configuration families, "
                 "CI resampled over families", y=1.01, fontsize=8.5, color=DARK)
    fig.tight_layout(w_pad=2.2)
    save(fig, "F_D_mean_transfer", g)


def main() -> None:
    figure_a(); figure_b(); figure_c(); figure_d()


if __name__ == "__main__":
    main()
