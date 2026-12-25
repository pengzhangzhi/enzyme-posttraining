"""Experiment F4 -- how consistently do predicted mean gains transfer?

Across every frozen OXDA run, relate the change in *predicted* mean reward to
the change in *measured* mean reward, both against the pretrained model and
each on its own scale -- the two are never differenced against each other.

Non-independence is the whole statistical difficulty here, and the brief is
explicit about it: 322 runs are not 322 biological replicates.  They share one
reward table, one candidate space, one evaluation population and one set of
measurements, and they come in families that differ only by random seed.  Two
things follow and both are implemented:

  * CIs come from a cluster bootstrap that resamples whole configuration
    FAMILIES (every field but the seed), so a family of three seeds counts once
    rather than three times.  The naive per-run CI is reported alongside, and
    is narrower; the difference is the cost of pretending runs are independent.
  * The measured labels are the same 1278 numbers for every run, so none of
    these intervals covers uncertainty in the measurements themselves.  That
    source is quantified separately (F2's bootstrap over observations) and
    cannot be combined with this one by any correlation reported here.

Exports
  tables/mean_transfer.csv        correlations and improvement fractions
  tables/mean_transfer_by_group.csv   the same split by objective and algorithm
  tables/run_mean_changes.csv     per-run changes, the figure's source
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common_f as C

FAMILY_KEYS = ["objective", "algorithm", "eta", "checkpoint_step",
               "learning_rate"]
EPS = 1e-9


def _families(df: pd.DataFrame) -> list[np.ndarray]:
    key = df[FAMILY_KEYS].astype(str).agg("|".join, axis=1)
    pos = {k: np.flatnonzero((key == k).to_numpy()) for k in key.unique()}
    return list(pos.values())


def _stats(d: pd.DataFrame) -> dict:
    x = d.delta_predicted_mean.to_numpy(float)
    y = d.delta_experimental_mean.to_numpy(float)
    return dict(
        spearman=C.spearman(x, y)[0],
        pearson=float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else np.nan,
        frac_both_improve=float(((x > EPS) & (y > EPS)).mean()),
        frac_predicted_up_measured_down=float(((x > EPS) & (y < -EPS)).mean()),
        frac_both_worsen=float(((x < -EPS) & (y < -EPS)).mean()),
        frac_predicted_down_measured_up=float(((x < -EPS) & (y > EPS)).mean()),
        frac_measured_improve=float((y > EPS).mean()),
        mean_delta_predicted=float(x.mean()),
        mean_delta_experimental=float(y.mean()),
        sd_delta_experimental=float(y.std(ddof=1)),
    )


def main() -> None:
    sm = C.read_table("run_summary.csv")

    out_rows, group_rows, change_rows = [], [], []
    for pop, verdict in ((C.P_HELD, "exploratory_class_B_equals_D"),
                         (C.P_MEASURED, "contaminated_for_reward_predictor")):
        s = sm[sm.population == pop].set_index("run")
        ref = s.loc[C.PRETRAINED_RUN]
        d = s.drop(index=[C.PRETRAINED_RUN, C.UNIFORM_RUN]).reset_index()
        d["delta_predicted_mean"] = d.predicted_mean - float(ref.predicted_mean)
        d["delta_experimental_mean"] = d.experimental_mean - float(ref.experimental_mean)
        d["population"] = pop
        d["independence"] = verdict
        change_rows.append(d[[
            "run", "population", "independence", "objective", "algorithm", "eta",
            "seed", "checkpoint_step", "learning_rate", "n_eval_candidates",
            "probability_mass_on_population", "predicted_mean", "experimental_mean",
            "delta_predicted_mean", "delta_experimental_mean"]])

        fams = _families(d)
        st = _stats(d)
        naive_lo, naive_hi = C.boot_ci_pair(
            d.delta_predicted_mean.to_numpy(float),
            d.delta_experimental_mean.to_numpy(float),
            lambda a, b: C.spearman(a, b)[0], n_boot=C.BOOT, seed=11)
        cl_lo, cl_hi = C.cluster_boot_ci(
            fams, lambda i: C.spearman(d.delta_predicted_mean.to_numpy(float)[i],
                                       d.delta_experimental_mean.to_numpy(float)[i])[0],
            n_boot=C.BOOT, seed=11)
        pe_lo, pe_hi = C.cluster_boot_ci(
            fams, lambda i: float(np.corrcoef(
                d.delta_predicted_mean.to_numpy(float)[i],
                d.delta_experimental_mean.to_numpy(float)[i])[0, 1]),
            n_boot=C.BOOT, seed=12)
        out_rows.append(dict(
            population=pop, independence=verdict, n_runs=len(d),
            n_config_families=len(fams), **st,
            spearman_ci_lo_cluster=cl_lo, spearman_ci_hi_cluster=cl_hi,
            spearman_ci_lo_naive=naive_lo, spearman_ci_hi_naive=naive_hi,
            pearson_ci_lo_cluster=pe_lo, pearson_ci_hi_cluster=pe_hi,
            uncertainty_unit="configuration family (all fields but seed)",
            measurement_uncertainty_covered=False,
        ))

        for level in ("objective", "algorithm"):
            for g, sub in d.groupby(level):
                if len(sub) < 3:
                    continue
                st = _stats(sub)
                sf = _families(sub.reset_index(drop=True))
                lo, hi = C.cluster_boot_ci(
                    sf, lambda i, sub=sub: C.spearman(
                        sub.delta_predicted_mean.to_numpy(float)[i],
                        sub.delta_experimental_mean.to_numpy(float)[i])[0],
                    n_boot=500, seed=13)
                group_rows.append(dict(
                    population=pop, independence=verdict, grouping=level,
                    group=g, n_runs=len(sub), n_config_families=len(sf),
                    **st, spearman_ci_lo_cluster=lo, spearman_ci_hi_cluster=hi))

    tr = pd.DataFrame(out_rows)
    gr = pd.DataFrame(group_rows)
    ch = pd.concat(change_rows, ignore_index=True)
    C.write_table(tr, "mean_transfer.csv")
    C.write_table(gr, "mean_transfer_by_group.csv")
    C.write_table(ch, "run_mean_changes.csv")

    print("\n== F4: predicted vs experimental MEAN improvement across frozen runs ==")
    for r in tr.itertuples():
        print(f"\n-- {r.population}  ({r.n_runs} runs in {r.n_config_families} "
              f"configuration families; {r.independence})")
        print(f"   Spearman {r.spearman:+.4f}  cluster 95% CI "
              f"[{r.spearman_ci_lo_cluster:+.4f},{r.spearman_ci_hi_cluster:+.4f}]"
              f"   (naive per-run CI [{r.spearman_ci_lo_naive:+.4f},"
              f"{r.spearman_ci_hi_naive:+.4f}])")
        print(f"   Pearson  {r.pearson:+.4f}  cluster 95% CI "
              f"[{r.pearson_ci_lo_cluster:+.4f},{r.pearson_ci_hi_cluster:+.4f}]")
        print(f"   mean d predicted {r.mean_delta_predicted:+.4f}   "
              f"mean d experimental {r.mean_delta_experimental:+.4f} "
              f"(sd {r.sd_delta_experimental:.4f})")
        print(f"   both improve {r.frac_both_improve:.3f}   "
              f"predicted up / measured down {r.frac_predicted_up_measured_down:.3f}   "
              f"measured improves {r.frac_measured_improve:.3f}")

    for level in ("objective", "algorithm"):
        g = gr[(gr.population == C.P_HELD) & (gr.grouping == level)]
        print(f"\n-- by {level} (held-out split)")
        print(g[["group", "n_runs", "n_config_families", "spearman",
                 "spearman_ci_lo_cluster", "spearman_ci_hi_cluster",
                 "mean_delta_predicted", "mean_delta_experimental",
                 "frac_both_improve", "frac_predicted_up_measured_down"]]
              .to_string(index=False, float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
