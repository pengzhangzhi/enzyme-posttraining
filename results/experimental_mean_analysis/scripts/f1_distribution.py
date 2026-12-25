"""Experiment F1 -- where does the experimental mean improvement come from?

Central question: does post-training raise the experimental mean by *reducing
poor outcomes* or by *increasing exceptional outcomes*?

Decomposition convention (stated explicitly, as the brief requires)
------------------------------------------------------------------
Regions are the quintiles of normalised measured activity over the evaluation
population, with interior edges fixed once and shared by every method.  Write
q for the pretrained law and p for a post-trained law, both restricted to the
population and renormalised; v for normalised measured activity; d_r for the
change in probability mass in region r; vbar_r for the reference law's mean
value inside region r; and vbar for the reference law's overall mean.  Then

  (raw)       Delta mean = sum_r [ sum_{i in r} (p_i - q_i) v_i ]        (F1.1)

  (centred)   Delta mean = sum_r [ d_r (vbar_r - vbar) + W_r ]           (F1.2)
              W_r = sum_{i in r} (p_i - q_i)(v_i - vbar_r)

Both are exact and both sum to the same total; (F1.2) follows from (F1.1)
because probability mass is conserved, sum_r d_r = 0, so subtracting the
constant vbar from every region changes nothing.

(F1.2) is the one to read, and the reason is worth stating because it is the
easiest thing to get wrong here.  In (F1.1) a region's term has the sign of
its mass change, so *draining the bottom quintile* -- the very mechanism the
question is about -- shows up as a NEGATIVE contribution, simply because mass
was removed from somewhere.  Mass is conserved, so raw terms cannot be read as
"this region helped / hurt".  In (F1.2) each term is measured against the
reference mean, so removing mass from a below-average region and adding mass
to an above-average region BOTH contribute positively, and the two mechanisms
in the research question become directly comparable numbers.

W_r is reported separately throughout: it is the part of the change that comes
from reshuffling *within* a quintile, which neither mechanism in the question
accounts for.

Exports
  tables/experimental_distribution.csv   Table 1: mass per quintile + mean
  tables/mean_decomposition.csv          per-region (F1.1) and (F1.2) terms
  tables/region_contributions_all_runs.csv  the same across all 322 runs
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common_f as C

POP = C.P_HELD
COND = "experimental_quintile"


def _agg(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Seed-averaged with the across-seed SD, for every requested column."""
    g = df.groupby("region", sort=True)
    out = pd.DataFrame({"region": sorted(df.region.unique())}).set_index("region")
    for c in cols:
        out[c] = g[c].mean()
        out[f"{c}_seed_sd"] = g[c].std(ddof=1)
    out["n_seeds"] = g["run"].nunique()
    return out.reset_index()


def main() -> None:
    sm = C.read_table("run_summary.csv")
    pf = C.read_table("run_region_profile.csv")
    sm = sm[sm.population == POP]
    pf = pf[(pf.population == POP) & (pf.conditioning == COND)]

    ref_mean = float(sm.loc[sm.run == C.PRETRAINED_RUN, "experimental_mean"].iloc[0])
    uni_mean = float(sm.loc[sm.run == C.UNIFORM_RUN, "experimental_mean"].iloc[0])
    print(f"reference (pretrained) experimental mean = {ref_mean:.4f}; "
          f"uniform = {uni_mean:.4f}")

    # centred decomposition, (F1.2)
    pf = pf.copy()
    pf["contribution_centred_between"] = (
        pf.delta_mass * (pf.reference_region_mean_value - ref_mean))
    pf["contribution_centred_total"] = (pf.contribution_centred_between
                                        + pf.contribution_within_region)

    # ---------------- Table 1 ----------------
    rows = []
    for method in C.METHOD_ORDER:
        runs = C.METHODS[method]
        if method == "uniform":
            runs = [C.UNIFORM_RUN]
        sel = pf[pf.run.isin(runs)]
        ssel = sm[sm.run.isin(runs)]
        assert len(sel) == C.N_REGIONS * len(runs), method
        a = _agg(sel, ["mass"])
        for r in range(C.N_REGIONS):
            rr = a[a.region == r].iloc[0]
            rows.append(dict(
                method=method, method_label=C.METHOD_LABEL[method],
                population=POP, n_eval_candidates=int(ssel.n_eval_candidates.iloc[0]),
                n_runs=len(runs), seeds=",".join(str(s) for s in sorted(ssel.seed)),
                region=r, region_label=C.REGION_LABELS[r],
                n_in_region=int(sel[sel.region == r].n_in_region.iloc[0]),
                mass=rr["mass"], mass_seed_sd=rr["mass_seed_sd"],
                experimental_mean=float(ssel.experimental_mean.mean()),
                experimental_mean_seed_sd=float(ssel.experimental_mean.std(ddof=1))
                if len(runs) > 1 else np.nan,
                predicted_mean=float(ssel.predicted_mean.mean()),
                probability_mass_on_population=float(
                    ssel.probability_mass_on_population.mean()),
                independence="exploratory_class_B_equals_D",
            ))
    t1 = pd.DataFrame(rows)
    C.write_table(t1, "experimental_distribution.csv")

    print("\n== Table 1. Experimental reward distribution "
          f"(held-out fold-0 test, n=1278; mass per fixed quintile) ==")
    piv = t1.pivot_table(index="method_label", columns="region_label",
                         values="mass", sort=False)[list(C.REGION_LABELS)]
    piv["Mean"] = t1.groupby("method_label", sort=False).experimental_mean.first()
    piv = piv.reindex([C.METHOD_LABEL[m] for m in C.METHOD_ORDER])
    print(piv.to_string(float_format=lambda v: f"{v:.4f}"))

    # ---------------- decomposition ----------------
    rows = []
    for method in C.METHOD_ORDER:
        if method in ("uniform", "pretrained"):
            continue
        runs = C.METHODS[method]
        sel = pf[pf.run.isin(runs)]
        a = _agg(sel, ["delta_mass", "contribution_to_mean_change",
                       "contribution_centred_between",
                       "contribution_within_region",
                       "contribution_centred_total"])
        total = float(sm[sm.run.isin(runs)].experimental_mean.mean()) - ref_mean
        s_raw = float(a.contribution_to_mean_change.sum())
        s_cen = float(a.contribution_centred_total.sum())
        assert abs(s_raw - total) < 1e-12, (method, s_raw, total)
        assert abs(s_cen - total) < 1e-12, (method, s_cen, total)
        for r in range(C.N_REGIONS):
            rr = a[a.region == r].iloc[0]
            rows.append(dict(
                method=method, method_label=C.METHOD_LABEL[method],
                population=POP, n_runs=len(runs),
                region=r, region_label=C.REGION_LABELS[r],
                reference_mass=float(sel[sel.region == r].reference_mass.iloc[0]),
                reference_region_mean_value=float(
                    sel[sel.region == r].reference_region_mean_value.iloc[0]),
                delta_mass=rr["delta_mass"], delta_mass_seed_sd=rr["delta_mass_seed_sd"],
                contribution_raw=rr["contribution_to_mean_change"],
                contribution_centred_between=rr["contribution_centred_between"],
                contribution_within_region=rr["contribution_within_region"],
                contribution_centred_total=rr["contribution_centred_total"],
                contribution_centred_total_seed_sd=rr["contribution_centred_total_seed_sd"],
                total_mean_change=total,
                share_of_total=rr["contribution_centred_total"] / total
                if total != 0 else np.nan,
                decomposition_convention="F1.2 centred on the reference mean",
                independence="exploratory_class_B_equals_D",
            ))
    dec = pd.DataFrame(rows)
    C.write_table(dec, "mean_decomposition.csv")

    print("\n== Decomposition (F1.2) of the change in experimental mean vs the "
          "pretrained model ==")
    print("   positive = raised the mean.  'between' = mass moved relative to the "
          "reference mean;\n   'within' = reweighting inside a quintile.\n")
    for method in dec.method.unique():
        g = dec[dec.method == method]
        tot = g.total_mean_change.iloc[0]
        print(f"-- {C.METHOD_LABEL[method]}  (total change {tot:+.4f})")
        print(f"   {'region':12s} {'d mass':>9s} {'between':>9s} {'within':>9s} "
              f"{'total':>9s} {'share':>8s}")
        for r in g.itertuples():
            print(f"   {r.region_label:12s} {r.delta_mass:+9.4f} "
                  f"{r.contribution_centred_between:+9.5f} "
                  f"{r.contribution_within_region:+9.5f} "
                  f"{r.contribution_centred_total:+9.5f} {r.share_of_total:+8.3f}")
        bottom = g[g.region.isin([0, 1])].contribution_centred_total.sum()
        top = g[g.region == 4].contribution_centred_total.sum()
        print(f"   bottom two quintiles contribute {bottom:+.5f} "
              f"({bottom / tot:+.3f} of total); top quintile {top:+.5f} "
              f"({top / tot:+.3f})\n")

    # ---------------- the same across all 322 runs ----------------
    trained = pf[~pf.run.isin([C.PRETRAINED_RUN, C.UNIFORM_RUN])]
    g = trained.groupby(["region", "region_label"], sort=True).agg(
        n_runs=("run", "nunique"),
        delta_mass_mean=("delta_mass", "mean"),
        delta_mass_sd=("delta_mass", "std"),
        contribution_centred_mean=("contribution_centred_total", "mean"),
        contribution_centred_sd=("contribution_centred_total", "std"),
        contribution_between_mean=("contribution_centred_between", "mean"),
        contribution_within_mean=("contribution_within_region", "mean"),
        frac_runs_positive=("contribution_centred_total", lambda s: float((s > 0).mean())),
    ).reset_index()
    tot_all = float(trained.groupby("run").contribution_centred_total.sum().mean())
    g["share_of_mean_total"] = g.contribution_centred_mean / tot_all
    g["population"] = POP
    g["total_mean_change_mean"] = tot_all
    g["decomposition_convention"] = "F1.2 centred on the reference mean"
    C.write_table(g, "region_contributions_all_runs.csv")

    print(f"== Across all {trained.run.nunique()} frozen runs "
          f"(mean total change {tot_all:+.4f}) ==")
    print(g[["region_label", "delta_mass_mean", "contribution_between_mean",
             "contribution_within_mean", "contribution_centred_mean",
             "share_of_mean_total", "frac_runs_positive"]]
          .to_string(index=False, float_format=lambda v: f"{v:+.5f}"))

    n_up = int((trained.groupby("run").contribution_centred_total.sum() > 0).sum())
    print(f"\n{n_up}/{trained.run.nunique()} runs raise the experimental mean "
          f"above the pretrained model.")


if __name__ == "__main__":
    main()
