"""Experiment F0 -- one pass over every frozen run, exporting region profiles.

F1 and F4 both need the same per-run quantities, and loading 322 enumerated
distributions is the only slow step in this study, so it happens exactly once
here and both downstream scripts read the export.

Per (run, population) this records
  * the probability mass the run places in each fixed experimental-reward
    region, and in each fixed predicted-score region (the two conditionings
    the brief asks to keep apart),
  * the experimental mean and SD, and the predicted mean and SD, each on its
    own scale and never differenced across scales,
  * the region-wise terms of the exact decomposition (F1.1) against the
    pretrained reference,
  * measurement coverage: the probability mass that lands in the evaluation
    population at all, which every experimental number is conditional on.

Exports
  tables/run_region_profile.csv     one row per (run, population, conditioning, region)
  tables/run_summary.csv            one row per (run, population)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import common_f as C

POPULATIONS = (C.P_HELD, C.P_MEASURED)


def discover_runs() -> pd.DataFrame:
    """Every OXDA fold-0 run carrying an enumerated distribution.

    Identical filter to Experiment E2 (same three conditions in the same
    order), so the run set is the same 322 and the two studies are directly
    comparable.  verify.py asserts the count against E2's own export.
    """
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
            N_objective=cfg.get("N"),
        ))
    df = pd.DataFrame(rows)
    assert len(df) > 0
    return df


def main() -> None:
    labels = C.load_labels()
    scale = C.measured_scale(labels)
    p0, _ = C.load_predictions()
    base = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(labels, base.index)

    # ---- fixed geometry, built once and shared by every method ----
    geom = {}
    for pop in POPULATIONS:
        idx = pops[pop]
        v_exp = C.minmax(labels.loc[idx, "activity_measured"].to_numpy(float),
                         scale["activity_measured_min"],
                         scale["activity_measured_max"])
        v_pred = base.loc[idx, "activity_normalized"].to_numpy(float)
        # Predicted-score regions use the fold-0 reward table directly, which
        # is what every generator optimised; activity_normalized is the same
        # quantity after the reward's own min-max, so the two give identical
        # regions.  Asserted rather than assumed.
        raw_pred = p0.loc[idx, "activity"].to_numpy(float)
        assert C.spearman(raw_pred, v_pred)[0] > 0.999999
        e_exp = C.region_edges(v_exp)
        e_pred = C.region_edges(v_pred)
        geom[pop] = dict(
            idx=idx, v_exp=v_exp, v_pred=v_pred,
            r_exp=C.region_of(v_exp, e_exp), r_pred=C.region_of(v_pred, e_pred),
            edges_exp=e_exp, edges_pred=e_pred,
        )
        print(f"{pop}: n={len(idx)}  experimental region edges "
              f"{np.round(e_exp, 4).tolist()}")

    runs = discover_runs()
    print(f"\n{len(runs)} OXDA fold-0 runs with enumerated distributions")

    # ---- reference laws ----
    ref_p = {}
    for pop in POPULATIONS:
        ref_p[pop] = C.restrict(base, geom[pop]["idx"])[0]

    def profile(run, meta, p, cov, pop):
        g = geom[pop]
        out_sum = dict(
            run=run, population=pop, n_eval_candidates=len(g["idx"]),
            probability_mass_on_population=cov,
            experimental_mean=C.weighted_mean(p, g["v_exp"]),
            experimental_sd=C.weighted_sd(p, g["v_exp"]),
            predicted_mean=C.weighted_mean(p, g["v_pred"]),
            predicted_sd=C.weighted_sd(p, g["v_pred"]),
            independence=("exploratory_class_B_equals_D" if pop == C.P_HELD
                          else "contaminated_for_reward_predictor"),
            **meta)
        rows = []
        q = ref_p[pop]
        for cond, key, val in (("experimental_quintile", g["r_exp"], g["v_exp"]),
                               ("predicted_quintile", g["r_pred"], g["v_pred"])):
            for r in range(C.N_REGIONS):
                m = key == r
                dp = p[m] - q[m]
                # (F1.1): the region's exact contribution to the mean change.
                contrib = float((dp * val[m]).sum())
                # Split it into a pure mass-shift term evaluated at the
                # reference's within-region mean value, and a composition term
                # that captures reweighting *inside* the region.  Both are
                # exact and the two sum to `contrib` by construction.
                qm = q[m].sum()
                vbar = float((q[m] * val[m]).sum() / qm) if qm > 0 else np.nan
                between = float(dp.sum() * vbar)
                rows.append(dict(
                    run=run, population=pop, conditioning=cond, region=r,
                    region_label=C.REGION_LABELS[r], n_in_region=int(m.sum()),
                    mass=float(p[m].sum()), reference_mass=float(qm),
                    delta_mass=float(dp.sum()),
                    region_mean_value=float((p[m] * val[m]).sum() / p[m].sum())
                    if p[m].sum() > 0 else np.nan,
                    reference_region_mean_value=vbar,
                    contribution_to_mean_change=contrib,
                    contribution_between_region=between,
                    contribution_within_region=contrib - between,
                    **meta))
        return out_sum, rows

    summaries, profiles = [], []
    for i, r in enumerate(runs.itertuples(index=False), 1):
        d = C.load_distribution(r.run)
        meta = dict(objective=r.objective, algorithm=r.algorithm, eta=r.eta,
                    seed=r.seed, checkpoint_step=r.num_steps,
                    learning_rate=r.learning_rate,
                    reward_table="data/predictions_fold0.csv")
        for pop in POPULATIONS:
            # The reward table is a property of the data, not of the run.
            assert np.allclose(d.loc[geom[pop]["idx"], "activity_normalized"]
                               .to_numpy(float), geom[pop]["v_pred"]), \
                f"{r.run}: reward table differs from the reference run"
            p, cov = C.restrict(d, geom[pop]["idx"])
            s, rows = profile(r.run, meta, p, cov, pop)
            summaries.append(s)
            profiles.extend(rows)
        if i % 50 == 0:
            print(f"  ... {i}/{len(runs)}")

    # pretrained reference and the uniform floor, evaluated identically
    for pop in POPULATIONS:
        meta = dict(objective="pretrained", algorithm="none", eta=np.nan,
                    seed=42, checkpoint_step=0, learning_rate=np.nan,
                    reward_table="data/predictions_fold0.csv")
        p, cov = C.restrict(base, geom[pop]["idx"])
        s, rows = profile(C.PRETRAINED_RUN, meta, p, cov, pop)
        summaries.append(s); profiles.extend(rows)

        meta = dict(objective="uniform", algorithm="none", eta=np.nan, seed=-1,
                    checkpoint_step=0, learning_rate=np.nan,
                    reward_table="data/predictions_fold0.csv")
        n = len(geom[pop]["idx"])
        s, rows = profile(C.UNIFORM_RUN, meta, np.full(n, 1.0 / n),
                          float(n) / C.N_CANDIDATES, pop)
        summaries.append(s); profiles.extend(rows)

    sm = pd.DataFrame(summaries)
    pf = pd.DataFrame(profiles)

    # The decomposition must be exact, so check it here before exporting.
    chk = (pf[pf.conditioning == "experimental_quintile"]
           .groupby(["run", "population"]).contribution_to_mean_change.sum())
    tgt = sm.set_index(["run", "population"]).experimental_mean
    ref = tgt.xs(C.PRETRAINED_RUN, level="run")
    err = (chk - (tgt.reindex(chk.index)
                  - ref.reindex(chk.index.get_level_values("population")).to_numpy())).abs()
    print(f"\nexact decomposition check: max |sum of region contributions "
          f"- total mean change| = {err.max():.3e}")
    assert err.max() < 1e-12

    C.write_table(sm, "run_summary.csv")
    C.write_table(pf, "run_region_profile.csv")


if __name__ == "__main__":
    main()
