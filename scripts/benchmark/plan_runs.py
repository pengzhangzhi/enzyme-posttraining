#!/usr/bin/env python
"""Enumerate the Phase 6 enzyme run matrix as a task list.

Two modes.

`tune`
    Hyperparameter selection, on the OXDA_RHOTO *development* target only,
    with seeds 900/901 that are never used for any reported number.  Every
    algorithm gets the SAME budget: four configurations x two seeds x two
    objectives.  The grid is the algorithm's natural scale knob plus, for
    REINFORCE, the learning rate -- REINFORCE has no other scale parameter,
    and Phase 5 gave it no tuning budget at all, which quietly favoured the
    tuned arms.  Selection is on the objective's own downstream metric, never
    on a held-out experimental label.

    `affine_rwr` is NOT re-tuned here: its eta was selected in Phase 2 over a
    six-point grid, a LARGER budget than any arm gets here.  That asymmetry
    favours our method and is reported, not corrected for.

`main`
    The reported matrix: 6 targets x 12 (algorithm, objective) cells x 3
    evaluation seeds (42/43/44), at the tuned hyperparameters.  The
    affine_rwr cells already exist from Phase 4 and are skipped unless
    --include-existing is given.

Usage
    python scripts/benchmark/plan_runs.py tune  > tasks_tune.tsv
    python scripts/benchmark/plan_runs.py main  > tasks_main.tsv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

TARGETS = ("OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
           "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN")
OBJECTIVES_ALL = ("mean_activity", "best_of_n", "scalarized", "hypervolume")

# Residue count -> the largest micro-batch that fits an 80 GB A100.  Memory
# only: gradient accumulation reproduces the full weighted batch mean exactly.
MICRO = {"OXDA_RHOTO": 256, "VKOR1_HUMAN": 256, "PTEN_HUMAN": 128,
         "HXK4_HUMAN": 64, "CP2C9_HUMAN": 64, "SRC_HUMAN": 32}

# Table A is built from the single-property objectives, table B from the
# two-property ones.  (objective, algorithm) cells, per the Phase 6 brief.
TABLE_A = [("mean_activity", a) for a in
           ("rejection", "dpo", "reinforce", "grpo", "grpo_n1", "affine_rwr")] + \
          [("best_of_n", a) for a in
           ("reinforce", "grpo", "grpo_n1", "affine_rwr")]
TABLE_B = [("scalarized", a) for a in
           ("rejection", "dpo", "reinforce", "grpo", "grpo_n1", "affine_rwr")] + \
          [("hypervolume", a) for a in
           ("reinforce", "grpo", "grpo_n1", "affine_rwr")]
CELLS = TABLE_A + TABLE_B

TUNE_SEEDS = (900, 901)
RUN_SEEDS = (42, 43, 44)
TUNE_OBJECTIVES = OBJECTIVES_ALL

# Four configurations per algorithm -- equal budget by construction, and the
# same SHAPE of grid for every arm: two learning rates x two values of the
# algorithm's own knob.  The learning rate is in every grid on purpose.  The
# five arms produce gradients of very different norm (pilot, 20 steps, OXDA:
# affine_rwr 140, rejection 6.0, grpo 3.3, reinforce 0.47, dpo 0.35), and
# although AdamW's per-parameter normalisation absorbs most of a global scale
# factor, comparing arms at one fixed learning rate would still leave the
# effective step size unmatched.  Tuning it for every arm, including ours,
# removes that objection.
#
# `affine_rwr` is included even though Phase 2 already selected its eta: if
# the competing arms get a learning-rate grid and ours does not, a win for a
# competitor is not interpretable.  Its Phase 2 eta search covered six values
# at one learning rate, so its *total historical* budget is still the largest
# of any arm; that is reported in BASELINE_BENCHMARK.md, not corrected for.
GRID: dict[str, list[dict]] = {
    "rejection": [{"top_q": q, "learning_rate": lr}
                  for q in (0.125, 0.25) for lr in (1e-5, 3e-5)],
    "reinforce": [{"adv_norm": a, "learning_rate": lr}
                  for a in ("center", "std") for lr in (1e-5, 3e-5)],
    "grpo": [{"clip": c, "learning_rate": lr}
             for c in (0.1, 0.2) for lr in (1e-5, 3e-5)],
    "dpo": [{"dpo_beta": b, "learning_rate": lr}
            for b in (0.1, 1.0) for lr in (1e-5, 3e-5)],
    "affine_rwr": [{"eta": e, "learning_rate": lr}
                   for e in (60.0, 100.0) for lr in (1e-5, 3e-5)],
}
TUNED_ALGS = tuple(GRID)

# Every reported objective is tuned directly, so nothing transfers.  Kept as an
# identity map so the selection lookup reads the same either way.
TRANSFER = {o: o for o in OBJECTIVES_ALL}

HP_PATH = REPO / "results" / "benchmark" / "tuned_hyperparameters.json"


def tag(hp: dict) -> str:
    return "_".join(f"{k}{v:g}" if isinstance(v, (int, float)) else f"{k}{v}"
                    for k, v in sorted(hp.items()))


def emit(run: str, cfg: str, seed: int, micro: int, hp: dict,
         algorithm: str) -> str:
    extra = [f"--algorithm {algorithm}", f"--seed {seed}",
             f"--run-name {run}", f"--micro-batch {micro}"]
    for k, v in sorted(hp.items()):
        # No repr(): the worker expands the task file's third field unquoted,
        # and bash does not strip quotes from an expanded variable, so a
        # repr'd string arrived at train.py as "'std'" and was rejected.
        extra.append(f"--set {k}={v}" if isinstance(v, str)
                     else f"--set {k}={v:g}")
    return f"{run}\t{cfg}\t{' '.join(extra)}"


def plan_tune() -> list[str]:
    out = []
    for obj in TUNE_OBJECTIVES:
        cfg = f"configs/cross_enzyme/ce_OXDA_RHOTO_{obj}.yaml"
        for alg in TUNED_ALGS:
            for hp in GRID[alg]:
                hp = dict(hp)
                if alg == "grpo":
                    hp["n_inner"] = 2
                for seed in TUNE_SEEDS:
                    run = f"tune_OXDA_RHOTO_{obj}_{alg}_{tag(hp)}_seed{seed}"
                    micro = MICRO["OXDA_RHOTO"]
                    if alg == "dpo":
                        micro //= 2      # a frozen reference model shares the GPU
                    out.append(emit(run, cfg, seed, micro, hp, alg))
    return out


def plan_main(include_existing: bool) -> list[str]:
    if not HP_PATH.exists():
        sys.exit(f"missing {HP_PATH}; run the tuning sweep and "
                 "scripts/benchmark/select_hparams.py first")
    tuned = json.loads(HP_PATH.read_text())["selected"]
    out = []
    for target in TARGETS:
        for obj, alg in CELLS:
            if alg == "affine_rwr" and not include_existing:
                # The Phase 6 tuning sweep re-selected affine_rwr on the same
                # grid as every other arm and recovered the Phase 4 setting
                # exactly for all four objectives (eta 100 for mean_activity /
                # best_of_n / scalarized, eta 60 for hypervolume, lr 1e-5,
                # batch 256, 500 steps).  The 72 Phase 4 runs are therefore
                # the tuned configuration, not a legacy approximation, and
                # enzyme_eval.py resolves them by their historical run names.
                # Re-running them would burn ~13 GPU-hours to reproduce the
                # same configuration under a new directory name.  Pass
                # --include-existing to emit them anyway.
                continue
            inherit = "grpo" if alg == "grpo_n1" else alg
            hp = dict(tuned[TRANSFER[obj]][inherit]) if inherit in TUNED_ALGS else {}
            if alg == "grpo_n1":
                hp["n_inner"] = 1
            if alg == "grpo":
                # n_inner > 1 is what makes the clipped ratio active at all;
                # it is fixed, not tuned, and costs n_inner x the gradient
                # evaluations of the other arms at the same reward budget.
                hp.setdefault("n_inner", 2)
            micro = MICRO[target]
            if alg == "dpo":
                micro //= 2
            cfg = f"configs/cross_enzyme/ce_{target}_{obj}.yaml"
            algorithm = "grpo" if alg == "grpo_n1" else alg
            for seed in RUN_SEEDS:
                run = f"ce_{target}_{obj}_{alg}_seed{seed}"
                out.append(emit(run, cfg, seed, micro, hp, algorithm))
    return out


# The brief's row lists put Rejection FT and DPO only under the individual-
# reward objectives, so the first pass of the matrix left four cells unrun.
# They are filled anyway, for two reasons.  First, without them Rejection FT
# and DPO appear under one objective each and therefore contribute nothing at
# all to the objective-by-algorithm factorial, which is the phase's central
# question.  Second, there is a real hypothesis to test rather than assert: the
# set-level objectives produce a marginal reward that is zero for most
# candidates, and Rejection FT consumes only the rank of that reward while DPO
# consumes only the sign of a pairwise gap, so both should degrade on a
# landscape of near-ties.  Running them measures that instead of arguing it.
FILL = [(o, a) for o in ("best_of_n", "hypervolume")
        for a in ("rejection", "dpo")]


def plan_fill() -> list[str]:
    if not HP_PATH.exists():
        sys.exit(f"missing {HP_PATH}; run select_hparams.py first")
    tuned = json.loads(HP_PATH.read_text())["selected"]
    out = []
    for target in TARGETS:
        for obj, alg in FILL:
            hp = dict(tuned[obj][alg])
            micro = MICRO[target] // (2 if alg == "dpo" else 1)
            cfg = f"configs/cross_enzyme/ce_{target}_{obj}.yaml"
            for seed in RUN_SEEDS:
                run = f"ce_{target}_{obj}_{alg}_seed{seed}"
                out.append(emit(run, cfg, seed, micro, hp, alg))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("tune", "main", "fill"))
    ap.add_argument("--include-existing", action="store_true",
                    help="also emit the affine_rwr cells, which by default reuse the "
                         "Phase 4 runs because Phase 6 tuning reselected their exact "
                         "configuration")
    args = ap.parse_args()
    lines = ({"tune": plan_tune, "fill": plan_fill}[args.mode]()
             if args.mode in ("tune", "fill")
             else plan_main(args.include_existing))
    print("\n".join(lines))
    print(f"# {len(lines)} runs", file=sys.stderr)


if __name__ == "__main__":
    main()
