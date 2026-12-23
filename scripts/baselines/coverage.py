#!/usr/bin/env python3
"""Phase 5 sections 2 and 11: which of the requested methods actually exist.

Cross-references the eleven methods the Phase 5 brief names against the
inventory, and states for each where it is evaluated (enzyme targets,
controlled benchmark, both, or neither) and what would be needed to close the
gap.  This is the "identify missing comparisons" deliverable.

    ./env/bin/python scripts/baselines/coverage.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "baselines" / "method_coverage.csv"

# The eleven methods named in the brief, in its order.
#
# A method can enter the controlled benchmark in either of two ways, and
# conflating them would misstate coverage: as an *arm* (a distinct update
# rule) or as an *objective* (a distinct per-sample signal that every arm can
# be paired with).  Mean reward and scalarization are objectives, not update
# rules, so they appear in the benchmark's objective axis; REINFORCE and GRPO
# are update rules with no objective of their own.
REQUESTED = [
    # (brief's name, inventory method, benchmark arm, benchmark objective)
    ("Uniform random sampling", "Uniform random sampling", "uniform", None),
    ("Pretrained generator", "Pretrained generator", "initial", None),
    ("Expected reward maximization", "Expected reward maximization", None,
     "mean_activity"),
    ("Equal-weight scalarization", "Equal-weight scalarization", None,
     "scalarized"),
    ("Rejection fine-tuning", None, "rejection", None),
    ("Exponential reward-weighted regression",
     "Exponential reward-weighted regression", "exp_rwr", None),
    ("REINFORCE", None, "reinforce", None),
    ("GRPO", None, "grpo", None),
    ("Max@k optimization", "Max@k / Best-of-N optimization", None,
     "best_of_n"),
    ("Hypervolume fine-tuning", "Hypervolume fine-tuning", None,
     "hypervolume"),
    ("Our proposed framework", "Ours (preference-averaged best-of-N)", "ours",
     "preference_best_of_n"),
]

NOTES = {
    "Uniform random sampling": (
        "Added in Phase 5 as an analytic reference on all six targets; needs "
        "no run directory (p_i = 1/|M| exactly)."),
    "Pretrained generator": (
        "Evaluated at step 0 on all six targets."),
    "Expected reward maximization": (
        "Three seeds on all six targets at the standard 500-step budget."),
    "Equal-weight scalarization": (
        "Three seeds on all six targets at alpha = 0.5. Implemented as a "
        "controlled-benchmark objective too, but the reported grid runs the "
        "three objectives that differ structurally (mean / best-of-N / "
        "hypervolume); equal-weight scalarization is a fixed-alpha special "
        "case of the preference-averaged objective at N = 1."),
    "Rejection fine-tuning": (
        "No enzyme run exists. Evaluated on the controlled benchmark only, as "
        "section 7 directs -- closing the enzyme gap would need 6 targets x 3 "
        "seeds of new GPU training, which the brief defers."),
    "Exponential reward-weighted regression": (
        "Two OXDA-only runs exist as a Phase 3 weighting ablation, not as a "
        "tuned baseline; they are marked non-comparable in the inventory. The "
        "tuned comparison is on the controlled benchmark."),
    "REINFORCE": (
        "No enzyme run. Present in the Phase 3 tabular study (Experiment 6) "
        "and, tuned and paired, in the Phase 5 controlled benchmark."),
    "GRPO": (
        "Newly implemented in Phase 5 (clipped ratio, z-scored advantage, "
        "off-policy inner steps). Controlled benchmark only."),
    "Max@k optimization": (
        "Three seeds on all six targets. Our best_of_n marginal reward is "
        "max@k's reward transformation up to an additive constant -- verified "
        "to 1e-15 in equivalence_checks.json."),
    "Hypervolume fine-tuning": (
        "Three seeds on all six targets (eight on the development target). "
        "The marginal reward is exactly HVFT's first variation / n."),
    "Our proposed framework": (
        "Eight seeds on the development target only. The five evaluation "
        "targets were never trained with it; those cells are empty in the "
        "main tables, not imputed. This is the single largest evidence gap "
        "in Phase 5 and is reported as such."),
}


def main() -> None:
    inv = pd.read_csv(REPO / "results" / "baselines" / "baseline_inventory.csv")
    retro = pd.read_csv(REPO / "results" / "baselines" / "retro_per_run.csv")

    rows = []
    for requested, inv_method, arm, bench_obj in REQUESTED:
        if inv_method is not None:
            sub = inv[inv.method == inv_method]
            n_runs = len(sub)
            n_comp = int((sub.directly_comparable.isin(["yes", "reference"])).sum())
            tgts = sorted(retro[retro.method == inv_method]["target"].unique()) \
                if inv_method in set(retro.method) else []
        else:
            n_runs, n_comp, tgts = 0, 0, []
        if requested == "Uniform random sampling":
            tgts = sorted(retro[retro.method == inv_method]["target"].unique())
            n_runs, n_comp = len(tgts), len(tgts)

        enzyme = "yes" if tgts else "no"
        bench = "yes" if (arm is not None or bench_obj is not None) else "no"
        if enzyme == "yes" and bench == "yes":
            where = "both"
        elif enzyme == "yes":
            where = "enzyme targets only"
        elif bench == "yes":
            where = "controlled benchmark only"
        else:
            where = "NOT EVALUATED"

        rows.append({
            "requested_method": requested,
            "inventory_method_name": inv_method or "",
            "benchmark_arm": arm or "",
            "benchmark_objective": bench_obj or "",
            "evaluated_on_enzymes": enzyme,
            "evaluated_on_controlled_benchmark": bench,
            "coverage": where,
            "n_enzyme_runs": n_runs,
            "n_directly_comparable_runs": n_comp,
            "n_targets_covered": len(tgts),
            "targets_covered": ";".join(tgts),
            "note": NOTES[requested],
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df[["requested_method", "coverage", "n_targets_covered",
              "n_directly_comparable_runs"]].to_string(index=False))
    print(f"\nwrote {OUT.relative_to(REPO)}")
    print("\ngaps:")
    for _, r in df.iterrows():
        if r.coverage != "both" or r.n_targets_covered < 6:
            print(f"  - {r.requested_method}: {r.coverage}, "
                  f"{r.n_targets_covered}/6 targets")


if __name__ == "__main__":
    main()
