#!/usr/bin/env python3
"""Experiment 4, offline: how accurate must the marginal reward estimate be?

Scores the M-reference-group estimator used in training against the **exact
population** marginal reward from `exact_rewards.py`.

No GPU and no model forward pass: a run's exported `mutation_distribution.csv`
is its exact categorical law over all 6,916 single mutants, so batches can be
drawn from it directly and pushed through the real `marginal_reward` code.
The exact value is computed from the same law, so the two are compared on
identical ground truth.

Reports error **before** min-max normalisation (the estimation error proper)
and **after** (what the loss actually sees).  min-max is batch-dependent and
outlier-driven, so it contributes error of its own and the two can differ a
lot.

    ./env/bin/python scripts/estimator_accuracy_offline.py \
        --run results/bon_eta20 --m-values 1 2 8 32 128 512 \
        --out results/estacc_bon_eta20.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact_rewards import exact_best_of_n_marginal, exact_hypervolume_marginal
from objectives import marginal_reward, minmax_norm

REPO = Path(__file__).resolve().parents[1]


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.double() - a.double().mean()
    b = b.double() - b.double().mean()
    d = float(a.norm() * b.norm())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    def rank(t):
        o = t.argsort()
        r = torch.empty_like(o, dtype=torch.float64)
        r[o] = torch.arange(t.numel(), dtype=torch.float64)
        return r
    return pearson(rank(a), rank(b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--objective", default=None)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--m-values", type=int, nargs="+",
                    default=[1, 2, 8, 32, 128, 512])
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    run = Path(a.run) if Path(a.run).is_absolute() else REPO / a.run
    cfg = yaml.safe_load((run / "config.yaml").read_text()) or {}
    objective = a.objective or cfg["objective"]
    N = a.N if a.N is not None else cfg.get("N", 10)
    B = cfg.get("batch_size", 256)
    ref_pt = tuple(cfg.get("reference_point", (0.0, 0.0)))

    d = pd.read_csv(run / "mutation_distribution.csv")
    p = torch.tensor(d["prob_joint"].to_numpy(), dtype=torch.float64)
    p = p / p.sum()
    rn = torch.tensor(
        d[["activity_normalized", "expression_normalized"]].to_numpy(),
        dtype=torch.float64)

    t0 = time.time()
    if objective == "best_of_n":
        exact = exact_best_of_n_marginal(p, rn[:, 0], N)
    elif objective == "hypervolume":
        exact = exact_hypervolume_marginal(p, rn, N, ref_pt)
    else:
        raise SystemExit(f"no exact form implemented for {objective!r}")
    exact_secs = time.time() - t0

    rng = torch.Generator().manual_seed(a.seed)
    cat = torch.distributions.Categorical(p)
    # Same rollouts for every M, so differences are the estimator's alone.
    rollouts = [cat.sample((B,)) for _ in range(a.batches)]

    out = {"run": run.name, "objective": objective, "N": N, "batch_size": B,
           "batches": a.batches, "seed": a.seed,
           "support_size": int(p.numel()),
           "exact_wall_clock_s": exact_secs,
           "exact_population_mean_g": float((p * exact).sum()),
           "by_M": []}

    for M in a.m_values:
        est, tru, estn, trun = [], [], [], []
        t0 = time.time()
        for idx in rollouts:
            g = marginal_reward(rn[idx].float(), objective=objective, N=N, M=M,
                                reference_point=ref_pt, generator=rng)
            t = exact[idx]
            est.append(g.double()); tru.append(t)
            estn.append(minmax_norm(g).double())
            trun.append(minmax_norm(t))
        secs = (time.time() - t0) / a.batches
        e, t = torch.cat(est), torch.cat(tru)
        en, tn = torch.cat(estn), torch.cat(trun)
        rec = {
            "M": M,
            "pearson_raw": pearson(e, t), "spearman_raw": spearman(e, t),
            "mse_raw": float((e - t).pow(2).mean()),
            "bias_raw": float((e - t).mean()),
            "relative_rmse_raw": float(((e - t).pow(2).mean().sqrt()
                                        / (t.std() + 1e-12))),
            "pearson_normalized": pearson(en, tn),
            "spearman_normalized": spearman(en, tn),
            "mse_normalized": float((en - tn).pow(2).mean()),
            "frac_zero_estimate": float((e == 0).double().mean()),
            "frac_zero_exact": float((t == 0).double().mean()),
            "est_std": float(e.std()), "exact_std": float(t.std()),
            "wall_clock_s_per_batch": secs,
        }
        out["by_M"].append(rec)
        print(f"M={M:4d}  rho_raw={rec['spearman_raw']:.4f}  "
              f"r_raw={rec['pearson_raw']:.4f}  "
              f"relRMSE={rec['relative_rmse_raw']:.3f}  "
              f"rho_norm={rec['spearman_normalized']:.4f}  "
              f"{secs*1000:7.2f} ms/batch", flush=True)

    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nexact population mean g = {out['exact_population_mean_g']:.6e} "
          f"({exact_secs:.2f} s)\nwrote {a.out}")


if __name__ == "__main__":
    main()
