"""Experiment E2 -- screening budget and the predicted-to-experimental gap.

Experiment D compared four methods at three seeds.  This repository actually
holds 322 frozen OXDA runs that share one reward table (``predictions_fold0``),
one candidate space and one checkpoint step, spanning four discovery
objectives and five training algorithms.  Evaluating all of them on identical
populations turns the central question from a three-seed comparison into a
well-powered regression: *across runs, does a gain in predicted Best@N predict
a gain in measured Best@N?*

Scales are kept strictly apart.  Predicted metrics use the predictor's own
min-max normalisation; experimental metrics use measured min-max bounds fixed
once over all 6387 measured variants.  Changes are only ever taken within a
scale -- the brief's "do not subtract quantities on incompatible scales".

Two exports:

  tables/budget_transfer.csv  one row per (run, population, N)
  tables/paired_changes.csv   per-run change vs the pretrained reference,
                              within scale, at every N

Both carry the provenance columns the brief requires: seeds, population,
probability mass on that population, checkpoint step and reward table.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import common_e as C

N_GRID = C.N_GRID
REFERENCE = C.PRETRAINED_RUN


class MaxEstimator:
    """E[max] over n draws, for a FIXED value vector and many distributions.

    ``common.exact_expected_max`` re-sorts its value vector on every call.  Here
    the value vector is a property of the evaluation population and is reused
    across hundreds of runs and every budget, so the sort and the tie-grouping
    are hoisted out.  The arithmetic is otherwise identical, and verify_e.py
    asserts agreement with the Experiment D function it replaces.
    """

    def __init__(self, v: np.ndarray):
        v = np.asarray(v, dtype=np.float64)
        self.order = np.argsort(v, kind="mergesort")
        v_s = v[self.order]
        self.starts = np.flatnonzero(np.r_[True, v_s[1:] != v_s[:-1]])
        self.vals = v_s[self.starts]

    def __call__(self, p: np.ndarray, ns) -> dict:
        p = np.asarray(p, dtype=np.float64)
        p = p / p.sum()
        mass = np.add.reduceat(p[self.order], self.starts)
        cdf = np.clip(np.cumsum(mass), 0.0, 1.0)
        cdf[-1] = 1.0
        prev = np.r_[0.0, cdf[:-1]]
        return {n: float((self.vals * (cdf ** n - prev ** n)).sum()) for n in ns}


def discover_runs() -> pd.DataFrame:
    """Every OXDA fold-0 run that carries an enumerated distribution."""
    rows = []
    for cfg_path in sorted(C.RESULTS.glob("*/config.yaml")):
        run = cfg_path.parent.name
        if not (cfg_path.parent / "mutation_distribution.csv").exists():
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        if Path(str(cfg.get("predictions_csv", ""))).name != "predictions_fold0.csv":
            continue
        if Path(str(cfg.get("wild_type_fasta", ""))).name != "wild_type.fasta":
            continue
        rows.append(dict(
            run=run,
            objective=cfg.get("objective"),
            algorithm=cfg.get("algorithm", "affine_rwr"),
            eta=cfg.get("eta"),
            seed=cfg.get("seed"),
            num_steps=cfg.get("num_steps"),
            learning_rate=cfg.get("learning_rate"),
            weighting=cfg.get("weighting", "affine"),
            N_objective=cfg.get("N"),
            reward_table="data/predictions_fold0.csv",
        ))
    df = pd.DataFrame(rows)
    assert len(df) > 0
    return df


def main() -> None:
    labels = C.load_labels()
    scale = C.measured_scale(labels)
    base = C.load_distribution(REFERENCE)
    pops = C.populations(labels, base.index)

    runs = discover_runs()
    print(f"{len(runs)} OXDA fold-0 runs with enumerated distributions")
    print(runs.groupby(["objective", "algorithm"]).size().to_string())

    # Fixed value vectors and estimators, built once per population.
    est, vals = {}, {}
    for pop, idx in pops.items():
        a_meas = C.minmax(labels.loc[idx, "activity_measured"].to_numpy(float),
                          scale["activity_measured_min"], scale["activity_measured_max"])
        a_pred = base.loc[idx, "activity_normalized"].to_numpy(float)
        vals[pop] = {"experimental": a_meas, "predicted": a_pred}
        est[pop] = {"experimental": MaxEstimator(a_meas),
                    "predicted": MaxEstimator(a_pred)}

    # The predicted value vector is a property of the reward table, not of the
    # run, so it is identical for every run -- assert that rather than assume.
    rows = []
    for i, r in enumerate(runs.itertuples(index=False), 1):
        d = C.load_distribution(r.run)
        if i % 50 == 0:
            print(f"  ... {i}/{len(runs)}")
        for pop, idx in pops.items():
            assert np.allclose(d.loc[idx, "activity_normalized"].to_numpy(float),
                               vals[pop]["predicted"]), \
                f"{r.run}: reward table differs from the reference run"
            p, cov = C.restrict(d, idx)
            pred = est[pop]["predicted"](p, N_GRID)
            exp = est[pop]["experimental"](p, N_GRID)
            for n in N_GRID:
                rows.append(dict(
                    run=r.run, objective=r.objective, algorithm=r.algorithm,
                    eta=r.eta, seed=r.seed, num_steps=r.num_steps,
                    learning_rate=r.learning_rate, weighting=r.weighting,
                    checkpoint_step=r.num_steps, reward_table=r.reward_table,
                    population=pop, n_eval_candidates=len(idx),
                    probability_mass_on_population=cov,
                    N=n, predicted_best_at_n=pred[n],
                    experimental_best_at_n=exp[n],
                ))

    # The pretrained reference, evaluated identically.
    for pop, idx in pops.items():
        p, cov = C.restrict(base, idx)
        pred = est[pop]["predicted"](p, N_GRID)
        exp = est[pop]["experimental"](p, N_GRID)
        for n in N_GRID:
            rows.append(dict(
                run=REFERENCE, objective="pretrained", algorithm="none",
                eta=np.nan, seed=42, num_steps=0, learning_rate=np.nan,
                weighting="none", checkpoint_step=0,
                reward_table="data/predictions_fold0.csv",
                population=pop, n_eval_candidates=len(idx),
                probability_mass_on_population=cov, N=n,
                predicted_best_at_n=pred[n], experimental_best_at_n=exp[n],
            ))
    # A uniform draw over each population, as the no-training floor.
    for pop, idx in pops.items():
        p = np.full(len(idx), 1.0 / len(idx))
        pred = est[pop]["predicted"](p, N_GRID)
        exp = est[pop]["experimental"](p, N_GRID)
        for n in N_GRID:
            rows.append(dict(
                run="uniform_reference", objective="uniform", algorithm="none",
                eta=np.nan, seed=-1, num_steps=0, learning_rate=np.nan,
                weighting="none", checkpoint_step=0,
                reward_table="data/predictions_fold0.csv",
                population=pop, n_eval_candidates=len(idx),
                probability_mass_on_population=float(len(idx)) / C.N_CANDIDATES,
                N=n, predicted_best_at_n=pred[n], experimental_best_at_n=exp[n],
            ))

    bt = pd.DataFrame(rows)

    # Saturation diagnostic.  On a finite population, Best@N approaches the
    # population maximum once N is large relative to the effective support, and
    # then stops distinguishing methods.  Where the PREDICTED metric is
    # saturated, a correlation between delta_predicted and delta_experimental
    # is a correlation with a near-constant and must not be interpreted as
    # "no transfer".  This flags it per row instead of leaving it to be noticed
    # in a scatter plot.
    for pop in bt.population.unique():
        for n in N_GRID:
            m = (bt.population == pop) & (bt.N == n)
            for side in ("predicted", "experimental"):
                col = f"{side}_best_at_n"
                ceiling = bt.loc[m, col].max()
                bt.loc[m, f"{side}_at_population_ceiling"] = (
                    bt.loc[m, col] > ceiling - 1e-6)
    C.write_table(bt, "budget_transfer.csv")

    print("\nSaturation diagnostic (held-out split): fraction of runs whose "
          "Best@N\nsits at the population ceiling, and the typical size of the "
          "predicted change:")
    h = bt[(bt.population == C.P_HELD) & (~bt.run.isin(["uniform_reference"]))]
    ref_pred = {n: float(bt[(bt.population == C.P_HELD) & (bt.N == n)
                            & (bt.run == REFERENCE)].predicted_best_at_n.iloc[0])
                for n in N_GRID}
    print(f"  {'N':>5s} {'pred@ceiling':>13s} {'exp@ceiling':>12s} {'mean|d pred|':>13s}")
    for n in N_GRID:
        g = h[h.N == n]
        mad = float((g.predicted_best_at_n - ref_pred[n]).abs().mean())
        print(f"  {n:5d} {g.predicted_at_population_ceiling.mean():13.3f} "
              f"{g.experimental_at_population_ceiling.mean():12.3f} {mad:13.5f}")
    print("  -> at N = 1000 the predicted metric is at the population ceiling "
          "for 99.1% of runs\n     (mean |d predicted| = 7e-05), so the "
          "correlation there is with a near-constant and\n     is NOT "
          "interpretable.  At N = 500 the predicted change is already small "
          "(6e-04).\n     The headline claim is therefore stated for N <= 100, "
          "where both sides vary.")

    # ---- paired changes vs the pretrained reference, within scale ----
    ref = bt[bt.run == REFERENCE].set_index(["population", "N"])
    trained = bt[~bt.run.isin([REFERENCE, "uniform_reference"])].copy()
    key = list(zip(trained.population, trained.N))
    trained["delta_predicted"] = (trained.predicted_best_at_n.to_numpy()
                                  - ref.predicted_best_at_n.reindex(key).to_numpy())
    trained["delta_experimental"] = (trained.experimental_best_at_n.to_numpy()
                                     - ref.experimental_best_at_n.reindex(key).to_numpy())
    pc = trained[["run", "objective", "algorithm", "eta", "seed", "population",
                  "n_eval_candidates", "probability_mass_on_population", "N",
                  "predicted_best_at_n", "experimental_best_at_n",
                  "delta_predicted", "delta_experimental"]]
    C.write_table(pc, "paired_changes.csv")

    # ---- the headline regression ----
    print("\n== E2: does a predicted gain buy a measured gain? ==")
    print("Across frozen runs, correlation of delta_predicted with "
          "delta_experimental\n(both vs the pretrained reference, each on its own scale):\n")
    print(f"  {'population':14s} {'N':>5s} {'n_runs':>7s} {'spearman':>9s} "
          f"{'95% CI':>20s} {'pearson':>9s}")
    for pop in (C.P_HELD, C.P_MEASURED):
        for n in (1, 10, 100, 1000):
            g = pc[(pc.population == pop) & (pc.N == n)]
            x = g.delta_predicted.to_numpy(float)
            y = g.delta_experimental.to_numpy(float)
            rho, pv = C.spearman(x, y)
            lo, hi = C.boot_ci_pair(x, y, lambda a, b: C.spearman(a, b)[0],
                                    n_boot=2000, seed=7)
            pear = float(np.corrcoef(x, y)[0, 1])
            print(f"  {pop:14s} {n:5d} {len(g):7d} {rho:+9.4f} "
                  f"[{lo:+.3f},{hi:+.3f}]".ljust(62) + f"{pear:+9.4f}")

    print("\nMean change by objective (held-out split, N=10):")
    g = pc[(pc.population == C.P_HELD) & (pc.N == 10)]
    t = g.groupby("objective").agg(
        n_runs=("run", "size"),
        d_pred=("delta_predicted", "mean"),
        d_exp=("delta_experimental", "mean"),
        d_exp_sd=("delta_experimental", "std"))
    print(t.to_string(float_format=lambda v: f"{v:+.4f}"))

    print("\nMean change by algorithm (held-out split, N=10):")
    t = g.groupby("algorithm").agg(
        n_runs=("run", "size"),
        d_pred=("delta_predicted", "mean"),
        d_exp=("delta_experimental", "mean"),
        d_exp_sd=("delta_experimental", "std"))
    print(t.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
