"""Experiment E figures.

Reads ONLY the exported aggregate CSVs in tables/, never a checkpoint and
never a per-candidate prediction file, so every panel can be rebuilt from what
is committed.  Each figure names its source table in `SOURCES` below, which is
what provenance_e.py records.

Run:  ./env/bin/python results/experimental_transfer/scripts/figures_e.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common_e as C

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

# Okabe-Ito, colourblind-safe; consistent with the Experiment D figures.
BLUE, ORANGE, GREEN, PINK = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
GREY, DARK, YELLOW = "#BBBBBB", "#4D4D4D", "#E69F00"

SOURCES = {
    "E1_prediction_calibration": ["predictor_accuracy.csv", "tail_null_reference.csv"],
    "E1_error_by_quantile": ["quantile_calibration.csv", "tail_null_reference.csv"],
    "E2_budget_transfer": ["paired_changes.csv"],
    "E3_distribution_shift": ["distribution_shift.csv"],
    "E4_uncertainty_reliability": ["uncertainty_reliability.csv"],
    "E5_error_decomposition": ["error_decomposition.csv"],
}

POP_HELD = "Held out from the reward predictor (fold-0 test, n = 1278)"


def save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf + .png")


def panel_letter(ax, letter, y=1.18):
    """Letter above the title block, so it never collides with a 2-line title."""
    ax.text(0.0, y, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=10, va="bottom", ha="left")


# --------------------------------------------------------------------------
def fig_e1_calibration():
    """Tail rank agreement: observed vs a correlation-matched tail-neutral null."""
    acc = pd.read_csv(C.TABLES / "predictor_accuracy.csv")
    null = pd.read_csv(C.TABLES / "tail_null_reference.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    qs = [0.0, 0.50, 0.75, 0.90, 0.95]
    xlab = ["all", "top 50%", "top 25%", "top 10%", "top 5%"]

    for ax, (src, pop, ttl) in zip(axes, [
            ("fold0", C.P_HELD, "Reward predictor, held-out split\n(n = 1278)"),
            ("cv", C.P_MEASURED, "Cross-validated held-out\n(n = 6387)")]):
        for prop, col in (("activity", BLUE), ("expression", ORANGE)):
            obs, lo, hi, ref = [], [], [], []
            for q in qs:
                stat = ("spearman_global" if q == 0
                        else f"spearman_pred_top_q{q:g}")
                r = null[(null.prediction_source == src) & (null.property == prop)
                         & (null.statistic == stat)]
                if r.empty:
                    obs.append(np.nan); lo.append(np.nan)
                    hi.append(np.nan); ref.append(np.nan)
                    continue
                r = r.iloc[0]
                obs.append(r.observed); ref.append(r.null_mean)
                lo.append(r.null_ci_lo); hi.append(r.null_ci_hi)
            x = np.arange(len(qs))
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, ref, color=col, ls=":", lw=1.2)
            ax.plot(x, obs, color=col, marker="o", ms=4, label=prop.capitalize())
        ax.axhline(0, color="k", lw=0.8, alpha=0.5)
        ax.set_xticks(np.arange(len(qs))); ax.set_xticklabels(xlab)
        ax.set_xlabel("Conditioned on predicted score")
        ax.set_title(ttl)
    axes[0].set_ylabel("Spearman(prediction, measurement)")
    panel_letter(axes[0], "a"); panel_letter(axes[1], "b")
    axes[0].legend(loc="upper right", title="Property")
    fig.text(0.5, -0.09,
             "Solid: observed.  Dotted + band: median and 95% interval of a "
             "Gaussian-copula null matched to the same global\nSpearman "
             "(tail-neutral by construction).  Observed falling below the band "
             "is a tail failure that the global\ncorrelation does not explain.",
             ha="center", fontsize=7.5, color="#333333")
    fig.tight_layout()
    save(fig, "E1_prediction_calibration")


# --------------------------------------------------------------------------
def fig_e1_error_by_quantile():
    """Signed and absolute standardised residual by predicted-score decile."""
    cal = pd.read_csv(C.TABLES / "quantile_calibration.csv")
    null = pd.read_csv(C.TABLES / "tail_null_reference.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    g = cal[(cal.prediction_source == "fold0") & (cal.property == "activity")
            & (cal.population == C.P_HELD)].sort_values("bin")
    nl = null[(null.prediction_source == "fold0") & (null.property == "activity")]

    ax = axes[0]
    x = g.bin.to_numpy()
    nref = [nl[nl.statistic == f"signed_resid_decile_{b}"] for b in x]
    ax.fill_between(x,
                    [r.null_ci_lo.iloc[0] if not r.empty else np.nan for r in nref],
                    [r.null_ci_hi.iloc[0] if not r.empty else np.nan for r in nref],
                    color=GREY, alpha=0.45, lw=0, label="Attenuation null (95%)")
    ax.errorbar(x, g.signed_std_residual,
                yerr=[g.signed_std_residual - g.signed_ci_lo,
                      g.signed_ci_hi - g.signed_std_residual],
                color=BLUE, marker="o", ms=4, lw=1.4, capsize=2, label="Observed")
    ax.axhline(0, color="k", lw=0.8, alpha=0.6)
    ax.set_xlabel("Predicted-activity decile  (1 = lowest)")
    ax.set_ylabel("Signed residual  $z_{pred}-z_{meas}$")
    ax.set_title("Apparent tail optimism is the null")
    ax.set_xticks(x)
    ax.legend(loc="upper left")

    # Panel b: absolute residual, again against its own attenuation null.
    # The within-decile Spearman is deliberately NOT plotted: conditioning on a
    # single decile restricts the range so severely that the statistic is
    # dominated by noise (it oscillates between 0.0 and 0.3 with no trend), and
    # it would not support any tail claim.  The tail ranking result lives in
    # E1_prediction_calibration, where the conditioning is cumulative.
    ax = axes[1]
    aref = [nl[nl.statistic == f"abs_resid_decile_{b}"] for b in x]
    ax.fill_between(x,
                    [r.null_ci_lo.iloc[0] if not r.empty else np.nan for r in aref],
                    [r.null_ci_hi.iloc[0] if not r.empty else np.nan for r in aref],
                    color=GREY, alpha=0.45, lw=0, label="Attenuation null (95%)")
    ax.plot(x, g.abs_std_residual, color=ORANGE, marker="s", ms=4,
            label="Observed")
    ax.set_xlabel("Predicted-activity decile  (1 = lowest)")
    ax.set_ylabel("Mean $|z_{pred}-z_{meas}|$")
    ax.set_title("Absolute error exceeds the null\nat both extremes")
    ax.set_xticks(x)
    ax.legend(loc="upper center", fontsize=7, ncol=2)
    panel_letter(axes[0], "a"); panel_letter(axes[1], "b")
    fig.text(0.5, -0.10,
             "Reward predictor on its held-out split, activity.  Grey band: "
             "95% interval of a Gaussian-copula null matched to the\nsame "
             "global Spearman.  Panel a: the rise in signed residual tracks "
             "the null, so it is regression to the mean,\nnot a tail-specific "
             "bias.  Error bars in a are bootstrap 95% CIs.",
             ha="center", fontsize=7.5, color="#333333")
    fig.tight_layout(w_pad=2.0)
    save(fig, "E1_error_by_quantile")


# --------------------------------------------------------------------------
def fig_e2_budget():
    """Does a predicted gain buy a measured gain?  By screening budget."""
    pc = pd.read_csv(C.TABLES / "paired_changes.csv")

    fig = plt.figure(figsize=(7.4, 5.8))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.45,
                          top=0.91, bottom=0.19)

    # Top row: scatter of predicted vs experimental change at three budgets.
    # N = 1000 is deliberately NOT shown: there the predicted metric is at the
    # population ceiling for 99% of runs, so the scatter would be a vertical
    # line and its correlation is uninterpretable (see budget_transfer.csv,
    # column predicted_at_population_ceiling).
    for j, n in enumerate((1, 10, 100)):
        ax = fig.add_subplot(gs[0, j])
        g = pc[(pc.population == C.P_HELD) & (pc.N == n)]
        ax.axhline(0, color="k", lw=0.7, alpha=0.5)
        ax.axvline(0, color="k", lw=0.7, alpha=0.5)
        ax.scatter(g.delta_predicted, g.delta_experimental, s=7, alpha=0.5,
                   color=BLUE, lw=0)
        rho, _ = C.spearman(g.delta_predicted.to_numpy(float),
                            g.delta_experimental.to_numpy(float))
        ax.set_title(f"N = {n}\nSpearman {rho:+.2f}")
        ax.set_xlabel("$\\Delta$ predicted Best@N")
        if j == 0:
            ax.set_ylabel("$\\Delta$ experimental Best@N")
        if j == 0:
            panel_letter(ax, "a")

    # Bottom left: the correlation as a function of budget, both populations.
    ax = fig.add_subplot(gs[1, :2])
    for pop, col, lab in ((C.P_HELD, BLUE, "Held out from the reward (n = 1278)"),
                          (C.P_MEASURED, ORANGE,
                           "All measured (n = 6387; reward saw 5109)")):
        ns, rhos, los, his = [], [], [], []
        for n in sorted(pc.N.unique()):
            g = pc[(pc.population == pop) & (pc.N == n)]
            x = g.delta_predicted.to_numpy(float)
            y = g.delta_experimental.to_numpy(float)
            rho, _ = C.spearman(x, y)
            lo, hi = C.boot_ci_pair(x, y, lambda a, b: C.spearman(a, b)[0],
                                    n_boot=600, seed=3)
            ns.append(n); rhos.append(rho); los.append(lo); his.append(hi)
        ax.fill_between(ns, los, his, color=col, alpha=0.18, lw=0)
        ax.plot(ns, rhos, color=col, marker="o", ms=4, label=lab)
    ax.axhline(0, color="k", lw=0.9, alpha=0.6)
    ax.axvspan(700, 1100, color="#999999", alpha=0.18, lw=0)
    ax.text(900, 0.30, "predicted\nmetric\nsaturated", ha="right", va="center",
            fontsize=6, color="#555555")
    ax.set_xscale("log")
    ax.set_xlabel("Screening budget $N$")
    ax.set_ylabel("Spearman($\\Delta$ pred, $\\Delta$ exp)", fontsize=8)
    ax.set_title(f"Transfer decays with budget ({pc.run.nunique()} frozen runs)",
                 fontsize=8.5)
    ax.legend(loc="lower left", fontsize=7)
    panel_letter(ax, "b")

    # Bottom right: mean experimental change by budget, by objective.
    ax = fig.add_subplot(gs[1, 2])
    g = pc[pc.population == C.P_HELD]
    for obj, col in (("mean_activity", BLUE), ("best_of_n", ORANGE),
                     ("hypervolume", GREEN), ("scalarized", PINK)):
        s = g[g.objective == obj].groupby("N").delta_experimental.mean()
        ax.plot(s.index, s.values, color=col, marker="o", ms=3, label=obj)
    ax.axhline(0, color="k", lw=0.9, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Screening budget $N$")
    ax.set_ylabel("Mean $\\Delta$ experimental", fontsize=8)
    ax.set_title("By objective", fontsize=8.5)
    ax.legend(fontsize=6.5, loc="lower left")
    panel_letter(ax, "c")

    fig.text(0.5, 0.025,
             "All changes are relative to the pretrained generator and taken "
             "within scale: predicted against predicted, measured against "
             "measured.\nPredicted and measured quantities are never subtracted "
             "from one another.  Bands in b are bootstrap 95% CIs.",
             ha="center", fontsize=7.5, color="#333333")
    save(fig, "E2_budget_transfer")


# --------------------------------------------------------------------------
def fig_e3_shift():
    """Drift, predicted performance and measured performance over training."""
    df = pd.read_csv(C.TABLES / "distribution_shift.csv")
    num = df.select_dtypes("number").drop(columns=["step"], errors="ignore")
    agg = num.groupby(df.step).agg(["mean", "std"])

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    steps = agg.index.to_numpy()

    ax = axes[0]
    ax.plot(steps, agg[("kl_from_init_nats", "mean")], color=DARK, marker="o",
            ms=4, label="KL from init (nats)")
    ax.set_ylabel("KL from initialisation (nats)", color=DARK)
    ax2 = ax.twinx()
    ax2.plot(steps, agg[("effective_support_size", "mean")], color=PINK,
             marker="s", ms=4, ls="--")
    ax2.set_ylabel("Effective support  $e^{H}$", color=PINK)
    ax2.tick_params(axis="y", colors=PINK); ax2.grid(False)
    ax.set_xlabel("Training step")
    ax.set_title("Distribution drifts\nand narrows")
    panel_letter(ax, "a")

    ax = axes[1]
    m = agg[("predicted_best_at_10_fullspace", "mean")]
    s = agg[("predicted_best_at_10_fullspace", "std")].fillna(0)
    ax.fill_between(steps, m - s, m + s, color=BLUE, alpha=0.18, lw=0)
    ax.plot(steps, m, color=BLUE, marker="o", ms=4)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Predicted Best@10", color=BLUE)
    ax.tick_params(axis="y", colors=BLUE)
    ax.set_title("Predicted performance\nrises and saturates")
    panel_letter(ax, "b")

    ax = axes[2]
    for n, col, mk in ((10, ORANGE, "o"), (1000, GREEN, "^")):
        m = agg[(f"experimental_best_at_{n}_heldout", "mean")]
        s = agg[(f"experimental_best_at_{n}_heldout", "std")].fillna(0)
        ax.fill_between(steps, m - s, m + s, color=col, alpha=0.18, lw=0)
        ax.plot(steps, m, color=col, marker=mk, ms=4, label=f"Best@{n}")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Experimental Best@N")
    ax.set_title("Measured: flat at N=10,\nfalls at N=1000")
    ax.legend(loc="center left")
    panel_letter(ax, "c")

    fig.text(0.5, -0.13,
             "Eight frozen runs that kept numbered snapshots (hypervolume "
             "objective, $\\eta$ = 60).  Bands are $\\pm$1 SD across runs.  "
             "Step 0 is\nthe pretrained model.  Nothing is interpolated between "
             "snapshots, and no step was selected using measured outcomes.",
             ha="center", fontsize=7.5, color="#333333")
    fig.tight_layout()
    save(fig, "E3_distribution_shift")


# --------------------------------------------------------------------------
def fig_e4_uncertainty():
    """Is across-fold disagreement a usable error signal?"""
    rel = pd.read_csv(C.TABLES / "uncertainty_reliability.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))

    ax = axes[0]
    g = rel[(rel.property == "activity") & (rel.analysis == "spread_vs_abs_error")]
    variants = ["spread", "partial_given_score", "spread_residual_of_score",
                "spread_fitted_on_score", "shuffled_control"]
    labels = ["Spread", "Partial\ngiven score", "Residual\nof score",
              "Fitted on\nscore (ctrl)", "Shuffled\n(ctrl)"]
    w = 0.38
    for i, (src, col, lab) in enumerate((("fold0", BLUE, "Reward predictor,\nheld out (n=1278)"),
                                         ("cv", ORANGE, "Cross-validated\nheld out (n=6387)"))):
        vals, errs = [], []
        for v in variants:
            r = g[(g.prediction_source == src) & (g.variant == v)]
            vals.append(r.value.iloc[0] if not r.empty else np.nan)
            if not r.empty and np.isfinite(r.ci_lo.iloc[0]):
                errs.append([r.value.iloc[0] - r.ci_lo.iloc[0],
                             r.ci_hi.iloc[0] - r.value.iloc[0]])
            else:
                errs.append([0, 0])
        x = np.arange(len(variants)) + (i - 0.5) * w
        ax.bar(x, vals, w, color=col, label=lab,
               yerr=np.array(errs).T, capsize=2, error_kw={"lw": 0.9})
    ax.axhline(0, color="k", lw=0.9)
    ax.set_xticks(np.arange(len(variants)))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("Spearman(penalty, $|z$ error$|$)")
    ax.set_title("Disagreement tracks error, and it is\nnot a restatement of the score")
    ax.legend(fontsize=6.5, loc="upper right")
    panel_letter(ax, "a")

    ax = axes[1]
    g = rel[(rel.property == "activity") & (rel.analysis == "accuracy_by_spread_bin")
            & (rel.prediction_source == "fold0")]
    b = np.arange(1, len(g) + 1)
    ax.plot(b, g.value, color=GREEN, marker="o", ms=4)
    ax.axhline(0, color="k", lw=0.9, alpha=0.6)
    ax.set_xlabel("Across-fold spread decile (1 = most agreement)", fontsize=8)
    ax.set_ylabel("Spearman(prediction, measurement)")
    ax.set_title("Accuracy collapses in the\nhighest-disagreement deciles")
    ax.set_xticks(b)
    panel_letter(ax, "b")

    fig.text(0.5, -0.10,
             "Across-fold spread is cross-validation variability, not epistemic "
             "uncertainty: every measured variant is in the training\ndata of "
             "four of the five folds, so no variant has a fully out-of-sample "
             "spread.  Error bars are bootstrap 95% CIs.",
             ha="center", fontsize=7.5, color="#333333")
    fig.tight_layout(w_pad=2.0)
    save(fig, "E4_uncertainty_reliability")


# --------------------------------------------------------------------------
def fig_e5_decomposition():
    """Where the predicted-minus-measured gap lives, and how budget moves it."""
    dec = pd.read_csv(C.TABLES / "error_decomposition.csv")
    sub = dec[(dec.scaling == "minmax") & (dec.method == "best_of_n")]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))

    ax = axes[0]
    piv = sub.pivot_table(index="region", columns="N", values="contribution_share")
    for n, col in ((1, GREY), (10, BLUE), (100, ORANGE), (1000, GREEN)):
        ax.plot(piv.index, piv[n], color=col, marker="o", ms=3.5, label=f"N = {n}")
    ax.set_xlabel("Reward region  (1 = lowest activity)")
    ax.set_ylabel("Share of the total gap", fontsize=8)
    ax.set_title("Gap migrates into the\nupper tail as budget grows")
    ax.set_xticks(piv.index)
    ax.legend(fontsize=7)
    panel_letter(ax, "a")

    ax = axes[1]
    w = sub.pivot_table(index="region", columns="N",
                        values="mean_sensitivity_weight")
    for n, col in ((1, GREY), (10, BLUE), (100, ORANGE), (1000, GREEN)):
        ax.plot(w.index, w[n], color=col, marker="o", ms=3.5, label=f"N = {n}")
    ax.set_yscale("symlog", linthresh=1e-2)
    ax.set_xlabel("Reward region  (1 = lowest activity)")
    ax.set_ylabel("$N\\,F(r)^{N-1}$", fontsize=8)
    ax.set_title("Sensitivity weight\n$|\\delta J_N/\\delta F(r)|$")
    ax.set_xticks(w.index)
    panel_letter(ax, "b")

    ax = axes[2]
    tot = dec[dec.scaling == "minmax"].groupby(["method", "N"]).total_gap.first()
    for meth, col in (("pretrained", DARK), ("mean_activity", BLUE),
                      ("best_of_n", ORANGE)):
        s = tot.loc[meth]
        ax.plot(s.index, s.values, color=col, marker="o", ms=3.5, label=meth)
    ax.set_xscale("log")
    ax.set_xlabel("Screening budget $N$")
    ax.set_ylabel("Predicted $-$ experimental", fontsize=8)
    ax.set_title("Total gap,\nmin-max scale")
    ax.legend(fontsize=7)
    panel_letter(ax, "c")

    fig.text(0.5, -0.12,
             "Exact identity: $J_N(F_{pred})-J_N(F_{true})=\\int[F_{true}(t)^N-"
             "F_{pred}(t)^N]\\,dt$, verified numerically to 4.5e-05.  The same "
             "factor\n$N F(r)^{N-1}$ weights both a learning perturbation and a "
             "prediction error at $r$.  Held-out split, min-max scaling.",
             ha="center", fontsize=7.5, color="#333333")
    fig.tight_layout(w_pad=2.2)
    save(fig, "E5_error_decomposition")


def main() -> None:
    fig_e1_calibration()
    fig_e1_error_by_quantile()
    fig_e2_budget()
    fig_e3_shift()
    fig_e4_uncertainty()
    fig_e5_decomposition()


if __name__ == "__main__":
    main()
