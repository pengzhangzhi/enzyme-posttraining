#!/usr/bin/env python3
"""Experiment 3: the shape of the normalised marginal reward, measured offline.

The loss weight is `1 + eta * minmax_norm(g)`.  By the on-policy identity

    E[ g * grad CE ] = Cov( g, grad CE )

only the *variation* of `minmax_norm(g)` across the batch carries signal -- its
mean contributes nothing.  This script measures that variation directly.

It needs no GPU and no model forward pass: a run's exported
`mutation_distribution.csv` is its exact categorical law over all 6,916 single
mutants, so batches can be drawn from it on the CPU and run through the real
`marginal_reward` estimator.

    ./env/bin/python scripts/reward_shape.py --runs results/bon_eta20 ... \
        --out results/reward_shape.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from objectives import marginal_reward, minmax_norm

REPO = Path(__file__).resolve().parents[1]


def shape_for(run: Path, batches: int, seed: int,
              objective: str | None = None, N: int | None = None,
              M: int | None = None) -> dict | None:
    dist = run / "mutation_distribution.csv"
    cfgp = run / "config.yaml"
    if not dist.exists() or not cfgp.exists():
        return None
    cfg = yaml.safe_load(cfgp.read_text()) or {}
    objective = objective or cfg.get("objective")
    N = N if N is not None else cfg.get("N", 10)
    M = M if M is not None else cfg.get("M", 32)
    B = cfg.get("batch_size", 256)

    d = pd.read_csv(dist)
    p = torch.tensor(d["prob_joint"].to_numpy(), dtype=torch.float64)
    p = p / p.sum()
    rn = torch.tensor(
        d[["activity_normalized", "expression_normalized"]].to_numpy(),
        dtype=torch.float32)

    g_rng = torch.Generator().manual_seed(seed)
    cat = torch.distributions.Categorical(p)
    stats = {k: [] for k in ("std_gn", "mean_gn", "frac_zero", "p90_gn",
                             "skew_gn", "max_over_mean",
                             "top5pct_weight_share", "eff_sample_frac")}
    for _ in range(batches):
        idx = cat.sample((B,))
        g = marginal_reward(rn[idx], objective=objective, N=N, M=M,
                            alpha=cfg.get("alpha", 0.5),
                            reference_point=tuple(cfg.get("reference_point",
                                                          (0.0, 0.0))),
                            generator=g_rng)
        gn = minmax_norm(g).double()
        c = gn - gn.mean()
        sd = float(gn.std())
        stats["std_gn"].append(sd)
        stats["mean_gn"].append(float(gn.mean()))
        stats["frac_zero"].append(float((g == 0).double().mean()))
        stats["p90_gn"].append(float(gn.quantile(0.90)))
        stats["skew_gn"].append(float((c.pow(3).mean() / (sd ** 3 + 1e-12)))
                                if sd > 0 else 0.0)
        stats["max_over_mean"].append(
            float(g.max() / (g.mean() + 1e-12)))
        # What the optimizer actually sees: the share of total CE weight that
        # lands on the top 5% of the batch, at this run's eta.  A direct
        # objective spreads weight evenly (5% of samples -> ~5-10% of mass);
        # a skewed marginal reward concentrates it.
        eta = cfg.get("eta", 1.0) or 1.0
        w = 1.0 + eta * gn
        k = max(1, int(round(0.05 * B)))
        top = w.sort(descending=True).values[:k].sum()
        stats["top5pct_weight_share"].append(float(top / w.sum()))
        # Kish effective sample size as a fraction of B: how many samples the
        # weighted batch is "worth".
        stats["eff_sample_frac"].append(
            float(w.sum().pow(2) / (B * w.pow(2).sum())))
    out = {"run": run.name, "objective": objective, "N": N, "M": M,
           "eta": cfg.get("eta"), "batch_size": B, "batches": batches}
    for k, v in stats.items():
        out[k] = sum(v) / len(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--objective", default=None,
                    help="override, to score one distribution under another "
                         "objective's estimator")
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--M", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = []
    for r in a.runs:
        path = Path(r) if Path(r).is_absolute() else REPO / r
        got = shape_for(path, a.batches, a.seed, a.objective, a.N, a.M)
        if got is None:
            print(f"  (skipping {path.name}: no distribution or config)")
            continue
        rows.append(got)

    hdr = f"{'run':28} {'objective':14} {'N':>3} {'M':>4} " \
          f"{'eta':>5} {'std(gn)':>9} {'mean(gn)':>9} {'frac0':>7} {'skew':>7} " \
          f"{'top5%w':>7} {'effN/B':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: -x["std_gn"]):
        print(f"{r['run']:28} {str(r['objective']):14} {r['N']:>3} {r['M']:>4} "
              f"{(r['eta'] or 0):>5g} {r['std_gn']:>9.4f} {r['mean_gn']:>9.4f} "
              f"{r['frac_zero']:>7.3f} {r['skew_gn']:>7.2f} "
              f"{r['top5pct_weight_share']:>7.3f} {r['eff_sample_frac']:>7.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2) + "\n")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
