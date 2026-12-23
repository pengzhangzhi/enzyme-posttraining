#!/usr/bin/env python3
"""Phase 5: does the objective still matter once the budget is large?

Motivation
----------
For a *single* property, E_p[r] and E[max of N draws] are maximised by the
same distribution -- the point mass on argmax r.  (E[max of N] of a point
mass at x is r(x), maximised at argmax; and E_p[r] likewise.)  So in the
infinite-budget limit, training on best-of-N and training on expected reward
must arrive at the same place, and any gap between them is a statement about
the optimisation *path*, not the destination.

Yet on the enzyme targets best-of-N beats expected reward on E[best-of-10] by
a wide, highly significant margin.  Both facts can be true only if the
generator never gets near the optimum -- which is exactly the regime a real
365-position protein model with a 500-step budget is in.

This script tests that reconciliation directly: it sweeps the training budget
and asks whether the objective gap shrinks toward zero.  A confirmed
prediction would say the discovery objective earns its keep by *where it goes
first*, which is the only thing a budget-limited practitioner ever sees.

The multi-objective case is different in kind and is run alongside as a
control: the expected-hypervolume optimum is a *spread* over the Pareto front,
not a point mass, so there the objective changes the destination too and the
gap should NOT vanish with budget.

    ./env/bin/python scripts/baselines/budget_sweep.py
"""
from __future__ import annotations

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "baselines"))

from optimizers import RunConfig, run  # noqa: E402
import categorical_benchmark as cb  # noqa: E402

OUT = REPO / "results" / "baselines" / "budget_sweep.csv"

BUDGETS = (100, 200, 400, 800, 1600, 3200)
LANDSCAPES = ("dense", "sparse", "heavy_tail", "correlated", "conflicting",
              "multimodal")
SEEDS = (0, 1, 2)
# (trained objective, downstream metric it is being judged on)
PAIRS = (("best_of_n", "obj_best_of_n"),
         ("mean_activity", "obj_best_of_n"),
         ("hypervolume", "obj_hypervolume"),
         ("mean_activity", "obj_hypervolume"))


def one(task):
    obj, dcol, lsc, seed, steps = task
    cfg = RunConfig(arm="ours", objective=obj, landscape=lsc, K=256,
                    landscape_seed=seed, seed=seed, steps=steps,
                    batch_size=256, lr=0.01, eta=20.0, grad_var_every=0,
                    eval_every=max(steps // 4, 1))
    res = run(cfg)
    fin = res["final"]
    return {"trained_objective": obj, "downstream": dcol, "landscape": lsc,
            "seed": seed, "steps": steps, "value": fin[dcol],
            "kl_from_init": fin["kl_from_init"],
            "entropy_nats": fin["entropy_nats"]}


def main() -> None:
    tasks = [(obj, dcol, lsc, s, b)
             for (obj, dcol), lsc, s, b
             in itertools.product(PAIRS, LANDSCAPES, SEEDS, BUDGETS)]
    print(f"{len(tasks)} runs")
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(one, tasks, chunksize=4), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    print("\n=== objective gap vs training budget ===")
    print("(mean over 6 landscapes x 3 seeds; gap = discovery objective "
          "minus expected reward, on the SAME downstream metric)\n")
    for dcol, disc in (("obj_best_of_n", "best_of_n"),
                       ("obj_hypervolume", "hypervolume")):
        sub = df[df.downstream == dcol]
        piv = sub.pivot_table(index="steps", columns="trained_objective",
                              values="value", aggfunc="mean")
        if disc not in piv.columns or "mean_activity" not in piv.columns:
            continue
        piv["gap"] = piv[disc] - piv["mean_activity"]
        name = ("E[best-of-10 activity]" if dcol == "obj_best_of_n"
                else "E[hypervolume@10]")
        print(f"--- downstream: {name} ---")
        print(piv.to_string(float_format=lambda v: f"{v:.5f}"))
        print()
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    main()
