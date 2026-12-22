#!/usr/bin/env python3
"""Experiment 5: pick eta for each weighting function so update strength matches.

`affine` (1 + eta*gn), `pure` (gn) and `exp` (exp(eta*gn)) produce wildly
different gradient scales at the same eta, so comparing them at "identical
eta" compares nothing.  The brief asks for a matched update-strength
diagnostic instead.

The statistic matched here is the **share of total CE weight landing on the
top 5% of the batch**, measured in Experiment 3 to be what eta actually
controls.  It is scale-free, which matters because AdamW is invariant to a
global rescaling of the loss -- so absolute weight magnitude is not the
comparable quantity, concentration is.

`pure` has no free parameter: w = gn exactly.  Its concentration is whatever
the reward's shape gives, and it is reported rather than matched.

    ./env/bin/python scripts/match_weighting.py --run results/bon_eta20 --eta 20
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from objectives import marginal_reward, minmax_norm

REPO = Path(__file__).resolve().parents[1]


def concentration(w: torch.Tensor, frac: float = 0.05) -> float:
    k = max(1, int(round(frac * w.numel())))
    return float(w.sort(descending=True).values[:k].sum() / w.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--eta", type=float, required=True,
                    help="the affine eta whose concentration is the target")
    ap.add_argument("--batches", type=int, default=32)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()

    run = Path(a.run) if Path(a.run).is_absolute() else REPO / a.run
    cfg = yaml.safe_load((run / "config.yaml").read_text()) or {}
    d = pd.read_csv(run / "mutation_distribution.csv")
    p = torch.tensor(d["prob_joint"].to_numpy(), dtype=torch.float64)
    p = p / p.sum()
    rn = torch.tensor(
        d[["activity_normalized", "expression_normalized"]].to_numpy(),
        dtype=torch.float32)
    B = cfg.get("batch_size", 256)

    g_rng = torch.Generator().manual_seed(a.seed)
    cat = torch.distributions.Categorical(p)
    gns = []
    for _ in range(a.batches):
        idx = cat.sample((B,))
        g = marginal_reward(rn[idx], objective=cfg["objective"],
                            N=cfg.get("N", 10), M=cfg.get("M", 32),
                            alpha=cfg.get("alpha", 0.5),
                            reference_point=tuple(cfg.get("reference_point",
                                                          (0.0, 0.0))),
                            generator=g_rng)
        gns.append(minmax_norm(g).double())

    def mean_conc(fn):
        return sum(concentration(fn(gn)) for gn in gns) / len(gns)

    target = mean_conc(lambda gn: 1.0 + a.eta * gn)
    print(f"run              {run.name}  ({cfg['objective']}, N={cfg.get('N')})")
    print(f"target           affine eta={a.eta:g}: top-5% weight share "
          f"= {target:.4f}\n")

    pure = mean_conc(lambda gn: gn)
    print(f"pure   w = gn                       top-5% = {pure:.4f}  "
          f"(no free parameter)")

    # bisect eta_exp so that exp(eta*gn) matches the target concentration
    lo, hi = 1e-3, 1e3
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if mean_conc(lambda gn: torch.exp(mid * gn)) < target:
            lo = mid
        else:
            hi = mid
    eta_exp = math.sqrt(lo * hi)
    got = mean_conc(lambda gn: torch.exp(eta_exp * gn))
    print(f"exp    w = exp(eta*gn), eta={eta_exp:7.3f}   top-5% = {got:.4f}  "
          f"(matched)")
    print(f"\nuse  eta: {eta_exp:.3f}  for the exp arm")


if __name__ == "__main__":
    main()
