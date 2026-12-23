"""Experiment D, step 3-4: evaluate each method against experimental ground truth.

Writes ``results/uncertainty/main_results.csv`` with one row per
(run or method) x evaluation population, carrying both predicted and
experimental Best@N, the means, the prediction-measurement discrepancy and
measurement coverage.  Rows with ``level='method'`` aggregate the matched
seeds and carry the across-seed standard deviation; rows with ``level='run'``
are the individual seeds.

Evaluation populations, all shared identically across methods:

``full_space``   all 6916 candidates.  Only *predicted* metrics are defined
                 here.  Experimental Best@N is reported as an interval:
                 unmeasured candidates are set to the minimum (lower bound)
                 and to the maximum (upper bound) observed measured activity.
                 The bounds are valid under the stated assumption that
                 unmeasured variants' true activity lies within the measured
                 range; they are wide by construction and are reported to show
                 how much of the unconditional answer is unknown.

``fold0_test``   PRIMARY.  The 1278 measured variants held out from the
                 reward predictor.  The learned distribution is restricted to
                 them and renormalised, so these numbers are conditional on a
                 draw landing in the held-out set; the discarded mass is
                 reported as ``mass_on_population``.

``all_measured`` All 6387 measured variants.  The reward predictor was fitted
                 on 5109 of them, so predicted metrics here are optimistically
                 biased.  Reported as a contrast, never as the headline.

Run:  ./env/bin/python results/uncertainty/scripts/evaluate_d.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as C

ROWS: list[dict] = []


def evaluate_population(run_name, method, seed, p_full, index_full,
                        pred_norm_full, idx, population, labels, scale,
                        full_mass):
    """Conditional metrics for one run on one measured evaluation population."""
    pos = index_full.get_indexer(idx)
    assert (pos >= 0).all()
    p = p_full[pos]
    mass = float(p.sum())
    pred = pred_norm_full[pos]
    meas_raw = labels.loc[idx, "activity_measured"].to_numpy(dtype=np.float64)
    meas_norm = C.minmax(meas_raw, scale["activity_measured_min"],
                         scale["activity_measured_max"])

    rec = dict(
        target=C.TARGET, level="run", method=method,
        method_label=C.METHOD_LABEL[method], run_name=run_name, seed=seed,
        checkpoint_step=C.CHECKPOINT_STEP, population=population,
        n_eval_candidates=len(idx),
        mass_on_population=mass,
        mass_on_measured=full_mass,
        reward_predictor=f"MultiFit fold{C.REWARD_FOLD}",
        experimental_source="ProteinGym Vanella 2023 DMS",
        estimator="exact (complete enumeration, probability-weighted)",
    )
    if mass <= 0:
        return rec

    rec["predicted_mean_activity_normalized"] = C.weighted_mean(p, pred)
    rec["experimental_mean_activity_measured_units"] = C.weighted_mean(p, meas_raw)
    rec["experimental_mean_activity_normalized"] = C.weighted_mean(p, meas_norm)
    rec["experimental_sd_activity_normalized"] = C.weighted_sd(p, meas_norm)
    # Prediction-versus-measurement discrepancy, on the shared normalised
    # scale, weighted by what the method actually proposes.
    rec["discrepancy_mean_pred_minus_meas_normalized"] = (
        rec["predicted_mean_activity_normalized"]
        - rec["experimental_mean_activity_normalized"])
    rec["discrepancy_weighted_spearman"] = C.weighted_spearman(p, pred, meas_norm)
    # The measured activity distribution is strongly left-skewed (min -0.2245,
    # median -0.1000, max 0.4449), so a min-max normalised value is hard to
    # read.  Also express each achieved E[max] as its quantile within the
    # evaluation population's own measured values: 0.90 means "as good as the
    # 90th-percentile measured variant in this population".
    srt = np.sort(meas_raw)
    for n in C.N_GRID:
        rec[f"predicted_best{n}_normalized"] = C.exact_expected_max(p, pred, n)
        e_raw = C.exact_expected_max(p, meas_raw, n)
        rec[f"experimental_best{n}_measured_units"] = e_raw
        rec[f"experimental_best{n}_normalized"] = C.exact_expected_max(
            p, meas_norm, n)
        rec[f"experimental_best{n}_quantile_of_population"] = float(
            np.searchsorted(srt, e_raw, side="right") / srt.size)
    return rec


def evaluate_full_space(run_name, method, seed, p, index, pred_norm, labels,
                        scale, measured_mask):
    """Unconditional metrics over the whole candidate space.

    Experimental Best@N is only bounded here, because 529 of the 6916
    candidates have never been measured.
    """
    lo_v = scale["activity_measured_min"]
    hi_v = scale["activity_measured_max"]
    meas_raw = np.full(index.size, np.nan)
    meas_raw[measured_mask] = labels.loc[
        index[measured_mask], "activity_measured"].to_numpy(dtype=np.float64)
    lower = np.where(measured_mask, meas_raw, lo_v)
    upper = np.where(measured_mask, meas_raw, hi_v)

    rec = dict(
        target=C.TARGET, level="run", method=method,
        method_label=C.METHOD_LABEL[method], run_name=run_name, seed=seed,
        checkpoint_step=C.CHECKPOINT_STEP, population="full_space",
        n_eval_candidates=int(index.size),
        mass_on_population=1.0,
        mass_on_measured=float(p[measured_mask].sum()),
        reward_predictor=f"MultiFit fold{C.REWARD_FOLD}",
        experimental_source="ProteinGym Vanella 2023 DMS",
        estimator="exact (complete enumeration, probability-weighted)",
        predicted_mean_activity_normalized=C.weighted_mean(p, pred_norm),
    )
    for n in C.N_GRID:
        rec[f"predicted_best{n}_normalized"] = C.exact_expected_max(p, pred_norm, n)
        rec[f"experimental_best{n}_lower_bound_normalized"] = C.minmax(
            C.exact_expected_max(p, lower, n), lo_v, hi_v)
        rec[f"experimental_best{n}_upper_bound_normalized"] = C.minmax(
            C.exact_expected_max(p, upper, n), lo_v, hi_v)
    return rec


def main() -> None:
    labels = C.load_labels()
    p0, _ = C.load_predictions()
    scale = C.measured_scale(labels)

    held = labels.index[labels[f"split_fold{C.REWARD_FOLD}"] == "test"]
    pops = {C.P_HELD: held, C.P_MEASURED: labels.index}

    # Reference, not a method: a uniform draw over the candidate space.  The
    # generator's position prior is uniform and frozen, so this is the
    # natural "no preference" baseline and it tells the reader whether
    # post-training beats picking at random on experimental ground truth.
    uni_index = p0.index
    uni_p = np.full(uni_index.size, 1.0 / uni_index.size)
    uni_pred = p0["activity_normalized"].to_numpy(dtype=np.float64)
    uni_measured_mask = uni_index.isin(labels.index)
    ROWS.append(evaluate_full_space(
        "uniform_candidate_space", "uniform_reference", -1, uni_p, uni_index,
        uni_pred, labels, scale, uni_measured_mask))
    for population, idx in pops.items():
        ROWS.append(evaluate_population(
            "uniform_candidate_space", "uniform_reference", -1, uni_p,
            uni_index, uni_pred, idx, population, labels, scale,
            float(uni_p[uni_measured_mask].sum())))

    for method in C.METHOD_ORDER:
        if method == "uniform_reference":
            continue  # synthesised above; not a trained run
        if not C.RUNS[method]:
            # Declare the missing arm as an explicit blank row rather than
            # leaving the reader to notice its absence.
            ROWS.append(dict(
                target=C.TARGET, level="method", method=method,
                method_label=C.METHOD_LABEL[method], run_name="",
                seed=np.nan, checkpoint_step=np.nan, population=C.P_HELD,
                n_eval_candidates=len(held), n_seeds=0,
                availability="unavailable: no uncertainty-aware objective is "
                             "implemented and no run was trained with one",
                estimator="",
            ))
            continue

        for run_name, seed in C.RUNS[method]:
            d = C.load_distribution(run_name)
            index = d.index
            p = d["prob_joint"].to_numpy(dtype=np.float64)
            p = p / p.sum()
            pred_norm = d["activity_normalized"].to_numpy(dtype=np.float64)
            # The run's own exported predictions must be the reward table.
            assert np.allclose(pred_norm,
                               p0.loc[index, "activity_normalized"].to_numpy()), \
                f"{run_name}: exported predictions are not the fold-0 reward"

            measured_mask = index.isin(labels.index)
            full_mass = float(p[measured_mask].sum())

            ROWS.append(evaluate_full_space(run_name, method, seed, p, index,
                                            pred_norm, labels, scale,
                                            measured_mask))
            for population, idx in pops.items():
                ROWS.append(evaluate_population(
                    run_name, method, seed, p, index, pred_norm, idx,
                    population, labels, scale, full_mass))

    df = pd.DataFrame(ROWS)

    # --- method-level aggregates over the matched seeds.
    num = df.select_dtypes(include=[np.number]).columns
    agg_rows = []
    for (method, population), g in df[df.level == "run"].groupby(
            ["method", "population"], sort=False):
        # seed -1 marks the synthesised uniform reference, which has exactly
        # one deterministic "run" and so carries no across-seed sd.
        g = g[g.seed.isin(C.MATCHED_SEEDS) | (g.seed == -1)]
        if g.empty:
            continue
        rec = dict(target=C.TARGET, level="method", method=method,
                   method_label=C.METHOD_LABEL[method],
                   run_name="|".join(sorted(g.run_name)), seed=np.nan,
                   checkpoint_step=C.CHECKPOINT_STEP, population=population,
                   n_seeds=len(g),
                   seeds="|".join(str(int(s)) for s in sorted(g.seed)),
                   availability="available",
                   reward_predictor=f"MultiFit fold{C.REWARD_FOLD}",
                   experimental_source="ProteinGym Vanella 2023 DMS",
                   estimator="exact (complete enumeration, "
                             "probability-weighted); across-seed sd in *_sd")
        for col in num:
            if col in ("seed", "checkpoint_step", "n_seeds"):
                continue
            vals = g[col].to_numpy(dtype=np.float64)
            if np.all(np.isnan(vals)):
                continue
            rec[col] = float(np.nanmean(vals))
            rec[col + "_sd"] = (float(np.nanstd(vals, ddof=1))
                                if len(vals) > 1 else np.nan)
        rec["n_eval_candidates"] = int(g.n_eval_candidates.iloc[0])
        agg_rows.append(rec)

    out = pd.concat([df, pd.DataFrame(agg_rows)], ignore_index=True)
    front = ["target", "level", "method", "method_label", "population",
             "run_name", "seed", "seeds", "n_seeds", "checkpoint_step",
             "n_eval_candidates", "mass_on_population", "mass_on_measured",
             "availability", "reward_predictor", "experimental_source",
             "estimator"]
    cols = [c for c in front if c in out.columns] + \
           [c for c in out.columns if c not in front]
    out = out[cols]
    out.to_csv(C.OUT / "main_results.csv", index=False, float_format="%.17g")
    print(f"wrote main_results.csv: {len(out)} rows")

    # --- the table the brief asks for, printed for inspection.
    print(f"\nMAIN TABLE -- population={C.P_HELD} (held out from the reward "
          f"predictor, n={len(held)})")
    print(f"{'Method':22s} {'Predicted Best@10':>22s} "
          f"{'Experimental Best@10':>24s} {'coverage':>9s} {'n':>5s}")
    sel = out[(out.level == "method") & (out.population == C.P_HELD)]
    for method in C.METHOD_ORDER:
        r = sel[sel.method == method]
        if r.empty or r.iloc[0].get("availability") != "available":
            print(f"{C.METHOD_LABEL[method]:22s} {'--':>22s} {'--':>24s} "
                  f"{'--':>9s} {'--':>5s}   (no run available)")
            continue
        r = r.iloc[0]
        def pm(col):
            sd = r.get(col + "_sd")
            return (f"{r[col]:.4f}" if pd.isna(sd)
                    else f"{r[col]:.4f} +/- {sd:.4f}")
        print(f"{C.METHOD_LABEL[method]:22s} "
              f"{pm('predicted_best10_normalized'):>22s} "
              f"{pm('experimental_best10_normalized'):>24s} "
              f"{r['mass_on_population']:>9.3f} "
              f"{int(r['n_eval_candidates']):>5d}")


if __name__ == "__main__":
    main()
