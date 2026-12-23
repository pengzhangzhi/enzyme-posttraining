#!/usr/bin/env python3
"""Phase 5 sections 5-6: run the full optimizer x objective x landscape grid.

One grid serves both experiments, so no configuration is trained twice:

  Experiment A (section 5)  all arms, compared per objective
  Experiment B (section 6)  the 2 x 3 sub-grid of
                            {reinforce, ours} x {mean_activity, best_of_n,
                            hypervolume}

Replication: 3 landscape instances (seeds 0-2) x 3 training seeds (0-2) = 9
replicates per cell.  Arms are *paired* by (landscape_seed, training_seed),
so every arm sees byte-identical reward tables and the same initial
distribution within a replicate, which makes paired tests valid.

Hyperparameters come from `tuned_hyperparameters.json`, selected on landscape
seeds 900-901, which appear nowhere in this grid.

    ./env/bin/python scripts/baselines/run_benchmark.py --procs 4
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "baselines"))

from optimizers import ARMS, RunConfig, run  # noqa: E402
import categorical_benchmark as cb  # noqa: E402

OUT = REPO / "results" / "baselines"

OBJECTIVES = ("mean_activity", "best_of_n", "hypervolume")
LANDSCAPE_SEEDS = (0, 1, 2)
TRAIN_SEEDS = (0, 1, 2)
STEPS, LR, K, BATCH = 400, 0.01, 256, 256


def load_hparams() -> dict:
    f = OUT / "tuned_hyperparameters.json"
    if not f.exists():
        raise SystemExit("run tune_arms.py first (tuned_hyperparameters.json "
                         "missing) -- refusing to run the grid at untuned "
                         "defaults, which would not be a fair comparison")
    d = json.loads(f.read_text())
    return {a: (v["hyperparameter"], v["value"])
            for a, v in d.items() if not a.startswith("_")}


def one(task: tuple) -> list[dict]:
    arm, objective, landscape, lseed, tseed, hp = task
    kw = {}
    if arm in hp:
        kw[hp[arm][0]] = hp[arm][1]
    cfg = RunConfig(arm=arm, objective=objective, landscape=landscape, K=K,
                    landscape_seed=lseed, seed=tseed, steps=STEPS,
                    batch_size=BATCH, lr=LR, eval_every=20,
                    grad_var_every=100, grad_var_reps=16, **kw)
    res = run(cfg)
    init = res["trajectory"][0]
    fin = res["final"]
    diag = res["diagnostics"]
    base = {"arm": arm, "objective": objective, "landscape": landscape,
            "landscape_seed": lseed, "train_seed": tseed,
            **{f"hp_{k}": v for k, v in kw.items()}}

    # Trajectory rows, for the drift and efficiency figures.
    rows = []
    for t in res["trajectory"]:
        rows.append({**base, "kind": "trajectory", **t})
    # Gradient diagnostics.
    for d in diag:
        rows.append({**base, "kind": "diagnostic", **d})
    # One summary row per run.
    rows.append({
        **base, "kind": "summary", "step": fin["step"],
        "init_objective": init["objective_value"],
        "objective_value": fin["objective_value"],
        "improvement": fin["objective_value"] - init["objective_value"],
        "kl_from_init": fin["kl_from_init"],
        "entropy_nats": fin["entropy_nats"],
        "train_time_s": fin["train_time_s"],
        "reward_evals": fin["reward_evals"],
        **{k: v for k, v in fin.items() if k.startswith("obj_")},
        **({"grad_var_trace": diag[-1]["grad_var_trace"],
            "grad_cos_to_exact": diag[-1]["grad_cos_to_exact"],
            "grad_snr": diag[-1]["grad_snr"]} if diag else {}),
    })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()

    hp = load_hparams()
    print("tuned hyperparameters:", {a: f"{k}={v}" for a, (k, v) in hp.items()})

    tasks = [(arm, obj, lsc, ls, ts, hp) for arm, obj, lsc, ls, ts
             in itertools.product(ARMS, OBJECTIVES, cb.LANDSCAPES,
                                  LANDSCAPE_SEEDS, TRAIN_SEEDS)]
    print(f"{len(tasks)} runs on {args.procs} processes")

    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.procs) as ex:
        for i, rows in enumerate(ex.map(one, tasks, chunksize=4), 1):
            all_rows.extend(rows)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    df = pd.DataFrame(all_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df[df.kind == "summary"].to_csv(OUT / "benchmark_summary.csv", index=False)
    df[df.kind == "trajectory"].to_csv(OUT / "benchmark_trajectories.csv",
                                       index=False)
    df[df.kind == "diagnostic"].to_csv(OUT / "benchmark_diagnostics.csv",
                                       index=False)
    print(f"\nwrote benchmark_summary.csv ({(df.kind=='summary').sum()} runs), "
          f"benchmark_trajectories.csv, benchmark_diagnostics.csv")


if __name__ == "__main__":
    # Each worker is single-threaded; parallelism is across runs.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    main()
