#!/usr/bin/env python3
"""Experiment 6: reward-weighted CE vs REINFORCE vs the exact population gradient.

The real post-training loop optimises an ESM2 generator, so the objective it
reaches confounds the *algorithm* with the *generator's capacity*.  This script
removes the generator: the policy is a plain tabular softmax over the same
7,280 single mutations, initialised at the pretrained generator's exact
categorical law and optimised on the same exact landscape.  Any gap between
methods here is attributable to the update rule alone, and the exact-gradient
arm gives a ceiling for what any method could reach on this landscape.

Three arms, matched in optimiser, learning rate, step count and batch size:

  exact      ascend the exact population objective directly (no sampling)
  rwce       the method: loss = mean( (1 + eta * minmax(g)) * CE(x) )
  reinforce  loss = -mean( (g - mean g) * log p(x) )     [centred REINFORCE]

Best-of-N only.  The exact expected hypervolume needs a 2-D grid over all
distinct support values, which is ~5e7 cells here -- fine to evaluate once but
not to backpropagate through every step, so the exact arm is not available for
it and the comparison would no longer be matched.

    ./env/bin/python scripts/tabular_optimizers.py --out results/exp6_tabular.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from objectives import marginal_reward, minmax_norm

REPO = Path(__file__).resolve().parents[1]


def exact_expected_max_diff(logp: torch.Tensor, r_sorted: torch.Tensor,
                            order: torch.Tensor, N: int) -> torch.Tensor:
    """Differentiable E[max of N iid draws]; `order` sorts values ascending.

    E[max] = sum_i r_(i) * (F_i^N - F_{i-1}^N).  The sort order depends only on
    the fixed reward table, never on the policy, so it is a constant here and
    the expression is differentiable in the probabilities.
    """
    p = torch.softmax(logp, 0)[order]
    F = torch.cumsum(p, 0).clamp(max=1.0)
    FN = F ** N
    prev = torch.cat([torch.zeros(1, dtype=FN.dtype, device=FN.device), FN[:-1]])
    return (r_sorted * (FN - prev)).sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/full_base_esm2")
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--eta", type=float, default=20.0)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, nargs="+", default=[3e-3, 1e-2, 3e-2],
                    help="swept per method; the best is reported, so no method "
                         "is penalised for a step size that suits another")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    run = Path(a.run) if Path(a.run).is_absolute() else REPO / a.run
    d = pd.read_csv(run / "mutation_distribution.csv")
    p0 = torch.tensor(d["prob_joint"].to_numpy(), dtype=torch.float64)
    p0 = p0 / p0.sum()
    act = torch.tensor(d["activity_normalized"].to_numpy(), dtype=torch.float64)
    raw = torch.tensor(d["activity"].to_numpy(), dtype=torch.float64)

    order = torch.argsort(raw)
    raw_sorted = raw[order]
    init = p0.clamp_min(1e-30).log()

    def objective(logp):
        with torch.no_grad():
            return float(exact_expected_max_diff(logp, raw_sorted, order, a.N))

    def entropy(logp):
        with torch.no_grad():
            q = torch.softmax(logp, 0)
            return float(-(q * q.clamp_min(1e-300).log()).sum())

    base = objective(init)
    print(f"landscape: {len(p0)} mutations   base E[best-of-{a.N}] = {base:.4f}")


    out = {"base": base, "N": a.N, "eta": a.eta, "M": a.M, "steps": a.steps,
           "batch": a.batch, "lr_swept": a.lr, "arms": {}, "by_lr": {}}

    for method in ("exact", "rwce", "reinforce"):
      best_mean, best_lr, best_runs = -float("inf"), None, None
      out["by_lr"][method] = {}
      for lr in a.lr:
        runs = []
        for seed in a.seeds:
            torch.manual_seed(seed)
            g_rng = torch.Generator().manual_seed(seed)
            logp = init.clone().requires_grad_(True)
            opt = torch.optim.AdamW([logp], lr=lr, weight_decay=0.0)
            curve = [(0, base, entropy(init))]
            for step in range(1, a.steps + 1):
                opt.zero_grad()
                if method == "exact":
                    # no sampling: ascend the exact population objective
                    loss = -exact_expected_max_diff(logp, raw_sorted, order, a.N)
                else:
                    with torch.no_grad():
                        probs = torch.softmax(logp, 0)
                        idx = torch.multinomial(probs, a.batch, replacement=True,
                                                generator=g_rng)
                        g = marginal_reward(
                            act[idx].float().unsqueeze(1).repeat(1, 2),
                            objective="best_of_n", N=a.N, M=a.M,
                            generator=g_rng).double()
                    lsm = torch.log_softmax(logp, 0)[idx]
                    if method == "rwce":
                        w = 1.0 + a.eta * minmax_norm(g)
                        loss = (w * (-lsm)).mean()
                    else:
                        loss = -((g - g.mean()) * lsm).mean()
                loss.backward()
                opt.step()
                if step % a.eval_every == 0:
                    curve.append((step, objective(logp.detach()),
                                  entropy(logp.detach())))
            runs.append({"seed": seed, "lr": lr, "curve": curve})
        m = sum(r["curve"][-1][1] for r in runs) / len(runs)
        h = sum(r["curve"][-1][2] for r in runs) / len(runs)
        out["by_lr"][method][f"{lr:g}"] = m
        print(f"{method:>10} lr={lr:<7g} final mean {m:.4f}  entropy {h:.3f}")
        if m > best_mean:
            best_mean, best_lr, best_runs = m, lr, runs
      out["arms"][method] = best_runs
      out["by_lr"][method]["best"] = best_lr
      print(f"{method:>10} -> best lr {best_lr:g}\n")

    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nfinal E[best-of-{a.N}] at each method's best lr, "
          f"mean +- std over {len(a.seeds)} seeds:")
    for m, runs in out["arms"].items():
        f = torch.tensor([r["curve"][-1][1] for r in runs])
        print(f"  {m:>10}  {f.mean():.4f} +- "
              f"{f.std(0, unbiased=len(a.seeds) > 1):.4f}   "
              f"(lr {out['by_lr'][m]['best']:g}, "
              f"{100 * (f.mean() - base) / (out['arms']['exact'][0]['curve'][-1][1] - base):.0f}% "
              f"of the exact arm's gain)")
    # The unconstrained optimum of E[best-of-N] is a point mass on the single
    # best candidate, so the final value does not discriminate between update
    # rules -- they all get there.  Compare them where it is still a real
    # optimisation problem: at matched entropy.
    print(f"\nE[best-of-{a.N}] at matched entropy (the comparison that "
          f"discriminates):")
    targets = [7.5, 7.0, 6.5, 6.0, 5.0, 4.0]
    print(f"{'entropy':>10} " + " ".join(f"{m:>11}" for m in out["arms"]))
    for t in targets:
        cells = []
        for m, runs in out["arms"].items():
            vals = []
            for r in runs:
                # the value AT the first crossing of entropy t, not the best
                # value after it -- entropy falls monotonically here, so
                # "after" is dominated by the endpoint and compares nothing
                hit = next((v for _, v, h in r["curve"] if h <= t), None)
                vals.append(hit if hit is not None else float("nan"))
            cells.append(float("nan") if any(v != v for v in vals)
                         else sum(vals) / len(vals))
        print(f"{t:>10.1f} " + " ".join(f"{c:>11.4f}" for c in cells))
    print(f"  (base entropy {entropy(init):.3f}; the ESM2 runs end near 6.4-6.6)")

    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
