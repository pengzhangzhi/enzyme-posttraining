#!/usr/bin/env python3
"""Phase 5 section 8: per-arm hyperparameter tuning on held-out landscapes.

Each optimizer has one scale hyperparameter that is not comparable across
arms: `eta` for ours, `beta` for exponential weighting, the keep-fraction `q`
for rejection.  Comparing arms at an arbitrary value of each would make the
result a statement about our tuning, not about the methods.  So every arm gets
the *same* tuning budget on landscape seeds that are **not** used for any
reported result, the winner is frozen, and the budget is recorded.

Tuning landscapes: seeds 900 and 901.  Reported results use seeds 0-4.
Selection metric: mean exact objective value at the end of training, averaged
over tuning landscapes, objectives and seeds -- never a test-seed number.

    ./env/bin/python scripts/baselines/tune_arms.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "baselines"))

from optimizers import RunConfig, run  # noqa: E402

OUT = REPO / "results" / "baselines"

TUNE_SEEDS = (900, 901)
TUNE_LANDSCAPES = ("dense", "sparse", "conflicting")
TUNE_OBJECTIVES = ("best_of_n", "hypervolume")
RUN_SEEDS = (0, 1)

GRID = {
    "ours":      ("eta",   [5.0, 20.0, 60.0, 200.0]),
    "exp_rwr":   ("beta",  [0.05, 0.1, 0.3, 1.0]),
    "rejection": ("top_q", [0.05, 0.125, 0.25, 0.5]),
    "grpo":      ("clip",  [0.1, 0.2, 0.4]),
}

STEPS, LR, K, BATCH = 400, 0.01, 256, 256


def main() -> None:
    rows = []
    for arm, (hp, values) in GRID.items():
        for val, lsc, obj, lseed, seed in itertools.product(
                values, TUNE_LANDSCAPES, TUNE_OBJECTIVES, TUNE_SEEDS, RUN_SEEDS):
            cfg = RunConfig(arm=arm, objective=obj, landscape=lsc, K=K,
                            landscape_seed=lseed, seed=seed, steps=STEPS,
                            batch_size=BATCH, lr=LR, grad_var_every=0,
                            eval_every=100, **{hp: val})
            res = run(cfg)
            init = res["trajectory"][0]["objective_value"]
            fin = res["final"]
            rows.append({"arm": arm, "hyperparameter": hp, "value": val,
                         "landscape": lsc, "landscape_seed": lseed,
                         "objective": obj, "seed": seed,
                         "init": init,
                         "final_objective": fin["objective_value"],
                         "improvement": fin["objective_value"] - init,
                         "kl": fin["kl_from_init"]})
            print(f"{arm:10s} {hp}={val:<7} {lsc:12s} {obj:12s} "
                  f"ls{lseed} s{seed}  obj={fin['objective_value']:.5f} "
                  f"kl={fin['kl_from_init']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "tuning_sweep.csv", index=False)

    # Winner per arm: highest mean improvement across the tuning grid.
    chosen = {}
    print("\n=== selected hyperparameters (tuning landscapes only) ===")
    for arm, (hp, _) in GRID.items():
        sub = df[df.arm == arm]
        agg = sub.groupby("value")["improvement"].mean().sort_values(
            ascending=False)
        best = float(agg.index[0])
        chosen[arm] = {"hyperparameter": hp, "value": best,
                       "mean_improvement": float(agg.iloc[0]),
                       "grid": [float(v) for v in agg.index],
                       "grid_mean_improvement": [float(v) for v in agg.values]}
        print(f"  {arm:10s} {hp} = {best}   "
              f"(mean improvement {agg.iloc[0]:.5f}; "
              f"grid {[f'{v:.4f}' for v in agg.values]})")

    chosen["_protocol"] = {
        "tuning_landscape_seeds": list(TUNE_SEEDS),
        "reported_landscape_seeds": [0, 1, 2, 3, 4],
        "tuning_landscapes": list(TUNE_LANDSCAPES),
        "tuning_objectives": list(TUNE_OBJECTIVES),
        "runs_per_grid_point": len(TUNE_LANDSCAPES) * len(TUNE_OBJECTIVES)
                               * len(TUNE_SEEDS) * len(RUN_SEEDS),
        "total_tuning_runs": len(rows),
        "selection_metric": "mean exact objective improvement on tuning seeds",
        "note": "reinforce has no scale hyperparameter (centred advantage, "
                "Adam-normalised), so it received no tuning budget; this "
                "favours the tuned arms and is stated, not corrected for.",
    }
    (OUT / "tuned_hyperparameters.json").write_text(
        json.dumps(chosen, indent=2) + "\n")
    print(f"\nwrote results/baselines/tuning_sweep.csv ({len(df)} runs)")
    print("wrote results/baselines/tuned_hyperparameters.json")


if __name__ == "__main__":
    main()
