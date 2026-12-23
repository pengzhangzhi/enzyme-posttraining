#!/usr/bin/env python3
"""Phase 6 section 7: objective effect vs algorithm effect on the enzymes.

The abstract categorical benchmark the brief also asked for was dropped from
this phase at the user's direction, so every effect here is measured on real
generators over the six enzyme targets.  Nothing synthetic enters any number.

The Phase 6 brief says explicitly not to rely on Phase 5's "361x" ratio.  Two
things were wrong with it and both are fixed here.

1.  **Cancellation.**  Phase 5 defined the algorithm main effect as the range
    of algorithm means *after averaging over objectives*.  If an algorithm
    wins under one objective and loses under another, that average is near
    zero and the main effect is understated -- exactly the regime a
    discovery-objective paper lands in.  Here the algorithm effect is
    reported three ways: the cancelling (marginal) version, a
    **non-cancelling** version that averages the per-objective algorithm range
    without letting signs cancel, and the largest single per-objective range.
    Every ratio is quoted against all three.

2.  **The unit of replication.**  On the enzyme benchmark the independent
    unit is the *enzyme*, not the training seed: three seeds on one target
    are three draws from one landscape.  Seeds are averaged within a target
    first, and every test is paired across the six targets (n = 6, or n = 5
    excluding the development target).  Phase 5's enzyme claims were not
    tested this way.

The hypothesis under test is "objective choice matters more than algorithm
choice".  It is scored **supported / contradicted / inconclusive** per
benchmark, and a difference that is merely non-significant is reported as
inconclusive, never as equivalence.

    ./env/bin/python scripts/benchmark/effects.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "benchmark"
DEV = "OXDA_RHOTO"

# A factorial block: one downstream metric, the objectives that are
# legitimately interchangeable for it, and the algorithms run on all of them.
ENZYME_BLOCKS = [
    {"name": "best_of_10", "metric": "expected_max_activity_N10",
     "objectives": ("mean_activity", "best_of_n"),
     "algorithms": ("reinforce", "grpo", "grpo_n1", "affine_rwr"),
     "discovery": "best_of_n", "individual": "mean_activity"},
    {"name": "hypervolume_10", "metric": "expected_hypervolume_N10",
     "objectives": ("scalarized", "hypervolume"),
     "algorithms": ("reinforce", "grpo", "grpo_n1", "affine_rwr"),
     "discovery": "hypervolume", "individual": "scalarized"},
]


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired summary of a - b, with both a t test and a sign-rank test."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    n = len(d)
    out = {"n_pairs": n, "mean_diff": float(d.mean()) if n else None,
           "sd_diff": float(d.std(ddof=1)) if n > 1 else None,
           "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum())}
    if n > 1 and d.std(ddof=1) > 0:
        t, p = stats.ttest_rel(a, b, nan_policy="omit")
        out["t_stat"], out["p_ttest"] = float(t), float(p)
        se = d.std(ddof=1) / np.sqrt(n)
        crit = stats.t.ppf(0.975, n - 1)
        out["ci95_low"] = float(d.mean() - crit * se)
        out["ci95_high"] = float(d.mean() + crit * se)
        if n >= 6:
            try:
                out["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue)
            except ValueError:
                out["p_wilcoxon"] = None
    return out


def cell_table(df: pd.DataFrame, block: dict, unit: list[str],
               algorithms: tuple) -> pd.DataFrame:
    """Mean of `metric` per (objective, algorithm, replicate unit)."""
    sub = df[df.objective.isin(block["objectives"])
             & df.algorithm.isin(algorithms)]
    if "variant" in sub:
        sub = sub[sub.variant == "primary"]
    return (sub.groupby(["objective", "algorithm"] + unit)[block["metric"]]
               .mean().reset_index())


def analyse(df: pd.DataFrame, blocks: list[dict], unit: list[str],
            benchmark: str, algorithms_of) -> tuple[list, list, list, dict]:
    obj_rows, alg_rows, int_rows = [], [], []
    verdicts = {}
    for block in blocks:
        algs = algorithms_of(block)
        cells = cell_table(df, block, unit, algs)
        key = cells[unit].astype(str).agg("|".join, axis=1)
        cells = cells.assign(_unit=key)
        piv = cells.pivot_table(index="_unit",
                               columns=["objective", "algorithm"],
                               values=block["metric"])
        # Only replicates with every cell present -- a paired design needs the
        # complete block, and dropping incomplete ones is stated, not hidden.
        want = [(o, a) for o in block["objectives"] for a in algs]
        have = [c for c in want if c in piv.columns]
        if len(have) < len(want):
            verdicts[block["name"]] = {
                "benchmark": benchmark, "status": "insufficient evidence",
                "reason": "incomplete factorial block",
                "missing_cells": [f"{o}/{a}" for o, a in want if c_missing(piv, o, a)]}
            continue
        full = piv[want].dropna()
        n_rep = len(full)
        if n_rep < 2:
            verdicts[block["name"]] = {
                "benchmark": benchmark, "status": "insufficient evidence",
                "reason": f"only {n_rep} complete replicate(s)"}
            continue

        # --- objective effect, algorithm held fixed
        per_alg_obj = {}
        for a in algs:
            d = paired(full[(block["discovery"], a)].to_numpy(),
                       full[(block["individual"], a)].to_numpy())
            per_alg_obj[a] = d["mean_diff"]
            obj_rows.append({"benchmark": benchmark, "block": block["name"],
                             "metric": block["metric"], "algorithm_fixed": a,
                             "objective_from": block["individual"],
                             "objective_to": block["discovery"],
                             "n_replicates": n_rep, **d})

        # --- algorithm effect, objective held fixed (all pairs, signed)
        per_obj_alg_range = {}
        for o in block["objectives"]:
            means = {a: float(full[(o, a)].mean()) for a in algs}
            per_obj_alg_range[o] = max(means.values()) - min(means.values())
            for a1, a2 in combinations(algs, 2):
                d = paired(full[(o, a1)].to_numpy(), full[(o, a2)].to_numpy())
                alg_rows.append({"benchmark": benchmark, "block": block["name"],
                                 "metric": block["metric"], "objective_fixed": o,
                                 "algorithm_a": a1, "algorithm_b": a2,
                                 "n_replicates": n_rep, **d})

        # --- interaction: does the objective effect depend on the algorithm?
        for a1, a2 in combinations(algs, 2):
            d1 = full[(block["discovery"], a1)] - full[(block["individual"], a1)]
            d2 = full[(block["discovery"], a2)] - full[(block["individual"], a2)]
            d = paired(d1.to_numpy(), d2.to_numpy())
            int_rows.append({"benchmark": benchmark, "block": block["name"],
                             "metric": block["metric"],
                             "algorithm_a": a1, "algorithm_b": a2,
                             "effect": "difference of objective effects",
                             "n_replicates": n_rep, **d})

        # --- the three readings of the algorithm main effect
        obj_marginal = {o: float(np.mean([full[(o, a)].mean() for a in algs]))
                        for o in block["objectives"]}
        objective_effect = abs(obj_marginal[block["discovery"]]
                               - obj_marginal[block["individual"]])
        alg_marginal = {a: float(np.mean([full[(o, a)].mean()
                                          for o in block["objectives"]]))
                        for a in algs}
        alg_cancelling = max(alg_marginal.values()) - min(alg_marginal.values())
        alg_noncancel = float(np.mean(list(per_obj_alg_range.values())))
        alg_worst = float(max(per_obj_alg_range.values()))

        # Is the objective effect larger than the algorithm effect, with
        # uncertainty?  Compare the smallest objective effect across
        # algorithms against the largest algorithm gap across objectives.
        min_obj_effect = min(abs(v) for v in per_alg_obj.values())
        biggest_alg = max(
            (r for r in alg_rows if r["block"] == block["name"]
             and r["benchmark"] == benchmark),
            key=lambda r: abs(r["mean_diff"] or 0.0))
        obj_sig = all(
            (r.get("p_ttest") is not None and r["p_ttest"] < 0.05
             and (r["mean_diff"] or 0) > 0)
            for r in obj_rows
            if r["block"] == block["name"] and r["benchmark"] == benchmark)
        if min_obj_effect > abs(biggest_alg["mean_diff"] or 0.0) and obj_sig:
            status = "supported"
        elif min_obj_effect < abs(biggest_alg["mean_diff"] or 0.0) and \
                (biggest_alg.get("p_ttest") or 1.0) < 0.05:
            status = "contradicted"
        else:
            status = "inconclusive"
        verdicts[block["name"]] = {
            "benchmark": benchmark, "status": status,
            "n_replicates": n_rep, "replicate_unit": "|".join(unit),
            "objective_main_effect": objective_effect,
            "algorithm_main_effect_cancelling": alg_cancelling,
            "algorithm_main_effect_noncancelling": alg_noncancel,
            "algorithm_main_effect_worst_objective": alg_worst,
            "ratio_vs_cancelling": (objective_effect / alg_cancelling
                                    if alg_cancelling else None),
            "ratio_vs_noncancelling": (objective_effect / alg_noncancel
                                       if alg_noncancel else None),
            "ratio_vs_worst": (objective_effect / alg_worst
                               if alg_worst else None),
            "objective_effect_per_algorithm": per_alg_obj,
            "algorithm_range_per_objective": per_obj_alg_range,
            "largest_algorithm_gap": {
                "objective": biggest_alg["objective_fixed"],
                "pair": f"{biggest_alg['algorithm_a']} - {biggest_alg['algorithm_b']}",
                "mean_diff": biggest_alg["mean_diff"],
                "p_ttest": biggest_alg.get("p_ttest")},
            "note": ("A non-significant difference is reported as "
                     "inconclusive, never as equivalence."),
        }
    return obj_rows, alg_rows, int_rows, verdicts


def c_missing(piv, o, a) -> bool:
    return (o, a) not in piv.columns


def main() -> None:
    obj_all, alg_all, int_all, verdict_all = [], [], [], {}

    ef = OUT / "enzyme_per_run.csv"
    if ef.exists():
        df = pd.read_csv(ef)
        for scope, sub in (("all6", df),
                           ("no_dev", df[df.target != DEV])):
            o, a, i, v = analyse(sub, ENZYME_BLOCKS, ["target"],
                                 f"enzyme-{scope}",
                                 lambda b: b["algorithms"])
            obj_all += o; alg_all += a; int_all += i
            verdict_all[f"enzyme-{scope}"] = v
    else:
        print(f"note: {ef} absent; enzyme blocks skipped")

    if not verdict_all:
        sys.exit("no benchmark data found")
    pd.DataFrame(obj_all).to_csv(OUT / "objective_effects.csv", index=False)
    pd.DataFrame(alg_all).to_csv(OUT / "algorithm_effects.csv", index=False)
    pd.DataFrame(int_all).to_csv(OUT / "interaction_effects.csv", index=False)
    (OUT / "effect_verdicts.json").write_text(
        json.dumps(verdict_all, indent=2, default=float) + "\n")

    for bench, blocks in verdict_all.items():
        print(f"\n=== {bench}")
        for name, v in blocks.items():
            if v["status"] in ("insufficient evidence",):
                print(f"  {name}: {v['status']} ({v.get('reason')})")
                continue
            print(f"  {name}: {v['status'].upper()}  "
                  f"n={v['n_replicates']} ({v['replicate_unit']})")
            print(f"    objective main effect      {v['objective_main_effect']:.4f}")
            print(f"    algorithm, cancelling      {v['algorithm_main_effect_cancelling']:.4f}"
                  f"   ratio {v['ratio_vs_cancelling']:.1f}x"
                  if v["ratio_vs_cancelling"] else "")
            print(f"    algorithm, non-cancelling  {v['algorithm_main_effect_noncancelling']:.4f}"
                  f"   ratio {v['ratio_vs_noncancelling']:.1f}x"
                  if v["ratio_vs_noncancelling"] else "")
            print(f"    algorithm, worst objective {v['algorithm_main_effect_worst_objective']:.4f}"
                  f"   ratio {v['ratio_vs_worst']:.1f}x"
                  if v["ratio_vs_worst"] else "")
            g = v["largest_algorithm_gap"]
            print(f"    largest algorithm gap      {g['pair']} under {g['objective']}: "
                  f"{g['mean_diff']:+.4f} (p={g['p_ttest']})")
    print(f"\nwrote {OUT/'effect_verdicts.json'} and the three effect CSVs")


if __name__ == "__main__":
    main()
