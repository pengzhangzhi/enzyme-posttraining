"""Experiment D, step 5: is predictor disagreement a usable uncertainty signal,
and would acting on it have helped?

Writes ``results/uncertainty/calibration.csv``.  Three analyses, distinguished
by the ``analysis`` column:

``uncertainty_bins``
    The held-out variants binned into deciles of across-fold spread, with the
    realised error and within-bin rank correlation in each bin.  Answers
    "does disagreement predict error?".

``accuracy_vs_confidence``
    Predictor accuracy when restricted to the most-confident fraction of the
    held-out set.  Answers "does filtering by disagreement buy accuracy?".

``lcb_selection``
    A retrospective selection experiment.  Rank the candidates by the fold-0
    predicted activity, and alternatively by a lower confidence bound
    ``pred - kappa * spread``, then look at the *measured* activity of the
    top-k under each ranking.  This needs no training and is the cheapest
    legitimate proxy for the uncertainty-aware arm that does not exist: if
    penalising disagreement cannot improve selection even with hindsight, an
    uncertainty-aware objective has nothing to exploit here.

Every analysis runs on two prediction sources, kept separate because they are
not interchangeable:

``fold0``   the predictor that actually produced the training reward,
            evaluated only on its own held-out test split (n=1278).  This is
            the honest setting.
``cv``      each measured variant scored by the one fold that held it out
            (n=6387).  Larger and still out-of-sample for the prediction, but
            it is NOT the reward any generator optimised, so it is supporting
            evidence about the predictor, not about the methods.

In both cases the *spread* is the across-fold standard deviation, which is
itself computed from four in-sample folds plus one out-of-sample fold.  No
measured variant has a fully out-of-sample spread, so every number here
carries that caveat; it is recorded in the ``caveat`` column.

Run:  ./env/bin/python results/uncertainty/scripts/calibration.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import common as C

ROWS: list[dict] = []
KAPPAS = (0.0, 0.25, 0.5, 1.0, 2.0)
TOP_K = (10, 25, 50, 100, 250)
CAVEAT = ("across-fold spread is computed from 4 in-sample folds and 1 "
          "out-of-sample fold; no measured variant has a fully "
          "out-of-sample spread")


def zerr(pred: np.ndarray, meas: np.ndarray) -> np.ndarray:
    """|standardised prediction - standardised measurement|.

    Predictions are masked-marginal log-ratios and measurements are DMS
    scores; they share no unit, so the error is only meaningful after
    standardising both within the population under analysis.
    """
    zp = (pred - pred.mean()) / pred.std()
    zm = (meas - meas.mean()) / meas.std()
    return np.abs(zp - zm)


def add(analysis, source, prop, **kw):
    ROWS.append(dict(target=C.TARGET, analysis=analysis,
                     prediction_source=source, property=prop,
                     caveat=CAVEAT, **kw))


def run_source(source, prop, pred, spread, meas, n_total):
    err = zerr(pred, meas)
    rho_all = spearmanr(pred, meas)
    r_sp = spearmanr(spread, err)

    add("uncertainty_bins", source, prop, bin_index=-1, bin_label="all",
        n=len(pred), spread_mean=float(spread.mean()),
        spread_min=float(spread.min()), spread_max=float(spread.max()),
        abs_z_error_mean=float(err.mean()),
        spearman_pred_vs_measured=float(rho_all.statistic),
        spearman_pred_vs_measured_p=float(rho_all.pvalue),
        pearson_pred_vs_measured=float(pearsonr(pred, meas).statistic),
        spearman_spread_vs_abs_error=float(r_sp.statistic),
        spearman_spread_vs_abs_error_p=float(r_sp.pvalue),
        fraction_of_population=len(pred) / n_total)

    # --- deciles of spread
    edges = np.quantile(spread, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(edges[1:-1], spread, side="right"), 0, 9)
    for b in range(10):
        sel = idx == b
        if sel.sum() < 10:
            continue
        rb = spearmanr(pred[sel], meas[sel])
        add("uncertainty_bins", source, prop, bin_index=b,
            bin_label=f"decile {b + 1}",
            n=int(sel.sum()), spread_mean=float(spread[sel].mean()),
            spread_min=float(spread[sel].min()),
            spread_max=float(spread[sel].max()),
            abs_z_error_mean=float(err[sel].mean()),
            spearman_pred_vs_measured=float(rb.statistic),
            spearman_pred_vs_measured_p=float(rb.pvalue),
            pearson_pred_vs_measured=float(pearsonr(pred[sel], meas[sel]).statistic),
            spearman_spread_vs_abs_error=np.nan,
            spearman_spread_vs_abs_error_p=np.nan,
            fraction_of_population=float(sel.mean()))

    # --- accuracy restricted to the most-confident fraction
    order = np.argsort(spread, kind="mergesort")
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        k = max(int(round(frac * len(order))), 20)
        sel = order[:k]
        rb = spearmanr(pred[sel], meas[sel])
        add("accuracy_vs_confidence", source, prop,
            confident_fraction=frac, n=int(k),
            spread_max_in_subset=float(spread[sel].max()),
            abs_z_error_mean=float(err[sel].mean()),
            spearman_pred_vs_measured=float(rb.statistic),
            spearman_pred_vs_measured_p=float(rb.pvalue))

    # --- retrospective LCB selection, with controls.
    #
    # A plain LCB gain is not by itself evidence that uncertainty information
    # is being used: if the spread is large exactly where the prediction is
    # large, subtracting it is shrinkage toward the mean, which would help for
    # reasons that have nothing to do with uncertainty.  Three penalties are
    # therefore scored side by side on identical rankings:
    #
    #   spread        the real across-fold spread
    #   shuffled      the same spread values permuted across candidates --
    #                 keeps the marginal distribution, destroys the pairing.
    #                 Any gain here is not uncertainty information; it is what
    #                 an arbitrary perturbation of the ranking buys.
    #   spread_fitted the part of the spread that a least-squares fit on the
    #                 prediction itself explains.
    #   spread_resid  the remainder, recentred to the same mean.  If the gain
    #                 survives here it cannot be restated as a function of the
    #                 predicted score.
    #
    # The shuffled control is averaged over several permutations so the
    # comparison is not a single draw.
    rng = np.random.default_rng(0)
    slope, intercept = np.polyfit(pred, spread, 1)
    fitted = intercept + slope * pred
    resid = spread - fitted + float(fitted.mean())
    penalties = {
        "spread": spread,
        "spread_fitted": fitted,
        "spread_resid": resid,
    }
    srt_meas = np.sort(meas)
    add("lcb_penalty_structure", source, prop,
        spearman_spread_vs_pred=float(spearmanr(spread, pred).statistic),
        spearman_spread_vs_abs_pred=float(spearmanr(spread, np.abs((pred - pred.mean()) / pred.std())).statistic),
        n=len(pred))

    for name, pen in penalties.items():
        for kappa in KAPPAS:
            rank = np.argsort(-(pred - kappa * pen), kind="mergesort")
            for k in TOP_K:
                if k > len(rank):
                    continue
                top = rank[:k]
                add("lcb_selection", source, prop, penalty=name, kappa=kappa,
                    top_k=k, n=len(pred),
                    selected_measured_mean=float(meas[top].mean()),
                    selected_measured_max=float(meas[top].max()),
                    selected_measured_quantile_of_population=float(
                        np.searchsorted(srt_meas, meas[top].mean(),
                                        side="right") / meas.size),
                    selected_pred_mean=float(pred[top].mean()),
                    selected_spread_mean=float(spread[top].mean()),
                    n_permutations=0)

    n_perm = 50
    for kappa in KAPPAS:
        for k in TOP_K:
            if k > len(pred):
                continue
            vals, maxes = [], []
            for _ in range(n_perm):
                pen = rng.permutation(spread)
                top = np.argsort(-(pred - kappa * pen), kind="mergesort")[:k]
                vals.append(meas[top].mean())
                maxes.append(meas[top].max())
            add("lcb_selection", source, prop, penalty="shuffled", kappa=kappa,
                top_k=k, n=len(pred),
                selected_measured_mean=float(np.mean(vals)),
                selected_measured_mean_sd=float(np.std(vals, ddof=1)),
                selected_measured_max=float(np.mean(maxes)),
                selected_measured_quantile_of_population=float(
                    np.searchsorted(srt_meas, np.mean(vals), side="right")
                    / meas.size),
                n_permutations=n_perm)


def main() -> None:
    labels = C.load_labels()
    p0, ens = C.load_predictions()

    for prop, meas_col in (("activity", "activity_measured"),
                           ("expression", "expression_measured")):
        spread_col = f"{prop}_std_across_folds"

        # --- fold0: the reward predictor, on its own held-out split
        held = labels.index[labels[f"split_fold{C.REWARD_FOLD}"] == "test"]
        run_source("fold0", prop,
                   p0.loc[held, prop].to_numpy(dtype=np.float64),
                   ens.loc[held, spread_col].to_numpy(dtype=np.float64),
                   labels.loc[held, meas_col].to_numpy(dtype=np.float64),
                   n_total=len(labels))

        # --- cv: every measured variant, scored by the fold that held it out
        pred, spread, meas = [], [], []
        for k in range(5):
            idx = labels.index[labels[f"split_fold{k}"] == "test"]
            pred.append(ens.loc[idx, f"{prop}_fold{k}"].to_numpy(dtype=np.float64))
            spread.append(ens.loc[idx, spread_col].to_numpy(dtype=np.float64))
            meas.append(labels.loc[idx, meas_col].to_numpy(dtype=np.float64))
        run_source("cv", prop, np.concatenate(pred), np.concatenate(spread),
                   np.concatenate(meas), n_total=len(labels))

    df = pd.DataFrame(ROWS)
    front = ["target", "analysis", "prediction_source", "property"]
    df = df[front + [c for c in df.columns if c not in front]]
    df.to_csv(C.OUT / "calibration.csv", index=False, float_format="%.17g")
    print(f"wrote calibration.csv: {len(df)} rows")

    for prop in ("activity", "expression"):
        a = df[(df.analysis == "uncertainty_bins") & (df.bin_label == "all")
               & (df.property == prop)]
        print(f"\n{prop}: spread vs |error|")
        for _, r in a.iterrows():
            print(f"  {r.prediction_source:6s} n={int(r.n):5d} "
                  f"rho(spread,|err|)={r.spearman_spread_vs_abs_error:+.4f} "
                  f"(p={r.spearman_spread_vs_abs_error_p:.2g})  "
                  f"rho(pred,meas)={r.spearman_pred_vs_measured:+.4f}")

    print("\nactivity: LCB selection on the fold-0 held-out split "
          "(mean measured activity of the top-k)")
    s = df[(df.analysis == "lcb_selection") & (df.property == "activity")
           & (df.prediction_source == "fold0")]
    for pen in ("spread", "shuffled", "spread_fitted", "spread_resid"):
        print(f"\n  penalty = {pen}")
        piv = s[s.penalty == pen].pivot(index="kappa", columns="top_k",
                                        values="selected_measured_mean")
        print("  " + piv.to_string(float_format=lambda x: f"{x:+.4f}"
                                   ).replace("\n", "\n  "))
    st = df[(df.analysis == "lcb_penalty_structure")
            & (df.property == "activity")]
    print("\n  penalty structure (is spread just prediction magnitude?)")
    for _, r in st.iterrows():
        print(f"    {r.prediction_source:6s} rho(spread,pred)="
              f"{r.spearman_spread_vs_pred:+.4f}  rho(spread,|pred|)="
              f"{r.spearman_spread_vs_abs_pred:+.4f}")


if __name__ == "__main__":
    main()
