#!/usr/bin/env python3
"""Experiment 4: how accurate are the M-reference-group marginal rewards?

Takes a generator (pretrained or a checkpoint), enumerates its exact
categorical distribution over all 19L single mutants, and compares:

  * the exact population marginal reward (``exact_rewards.py``), against
  * the batch estimator actually used in training, for several values of M.

The estimator is scored on the same footing as training uses it: it is fed an
on-policy batch of ``batch_size`` samples, and its per-sample estimate is
compared to the exact value for that sample's mutation.  Correlations are
reported both *before* min-max normalisation (the estimation error proper) and
*after* (what the loss actually sees), since min-max is batch-dependent and
contributes error of its own.

    ./env/bin/python scripts/estimator_accuracy.py \
        --base --objective best_of_n --out results/estacc_base_bon.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact_rewards import exact_best_of_n_marginal, exact_hypervolume_marginal
from generator import ESM2MutationGenerator
from objectives import marginal_reward, minmax_norm
from rewards import RewardTable, load_wild_type
from train import Config

REPO = Path(__file__).resolve().parents[1]


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    def rank(t):
        order = t.argsort()
        r = torch.empty_like(order, dtype=torch.float64)
        r[order] = torch.arange(t.numel(), dtype=torch.float64, device=t.device)
        return r
    return pearson(rank(a), rank(b))


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.double() - a.double().mean()
    b = b.double() - b.double().mean()
    d = float(a.norm() * b.norm())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="results/<run> to load checkpoint_last from")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--objective", choices=["best_of_n", "hypervolume"],
                    required=True)
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--m-values", type=int, nargs="+", default=[1, 8, 32, 128])
    ap.add_argument("--batches", type=int, default=16,
                    help="independent on-policy batches to pool per M")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="override micro_batch_size; this only changes memory "
                         "use, since gradient accumulation reproduces the full "
                         "weighted batch mean exactly (up to float summation "
                         "order).  Lets the diagnostics run on smaller GPUs.")
    ap.add_argument("--max-forward-batch", type=int, default=None,
                    help="override the rollout forward chunk; memory only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    run = Path(a.run) if a.run else None
    cfg = Config.load(a.config or (run / "config.yaml" if run
                                   else REPO / "configs/default.yaml"))
    if a.micro_batch:
        cfg.micro_batch_size = a.micro_batch
    if a.max_forward_batch:
        cfg.max_forward_batch = a.max_forward_batch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, wild_type = load_wild_type(REPO / cfg.wild_type_fasta)
    table = RewardTable(REPO / cfg.predictions_csv, wild_type, device=device)
    weights_from = cfg.model_name if a.base else str(run / "checkpoint_last")
    gen = ESM2MutationGenerator(
        wild_type, model_name=weights_from, device=device,
        temperature=cfg.temperature, max_forward_batch=cfg.max_forward_batch,
        amp_dtype=None,
    )
    gen.model.train(False)

    # ---- exact population marginal reward over the whole enumerated support
    joint = gen.joint_probabilities()                     # [L, 20], sums to 1
    rewards_n = table.normalize(table.raw).double()      # [L, 20, 2] in [0,1]
    t0 = time.time()
    if a.objective == "best_of_n":
        exact = exact_best_of_n_marginal(joint, rewards_n[..., 0], a.N)
    else:
        exact = exact_hypervolume_marginal(joint, rewards_n, a.N)
        if exact is None:
            raise SystemExit("exact hypervolume grid exceeded max_cells")
    exact_secs = time.time() - t0
    exact = exact.reshape(joint.shape)

    rng = torch.Generator(device=device).manual_seed(a.seed)
    out = {
        "run": str(run) if run else "base", "objective": a.objective,
        "N": a.N, "batch_size": cfg.batch_size, "batches": a.batches,
        "seed": a.seed, "support_size": int(joint.numel()),
        "exact_wall_clock_s": exact_secs,
        "exact_mean": float((joint * exact).sum()),   # population mean of g
        "by_M": [],
    }

    # Reuse the same rollouts for every M so differences are the estimator's,
    # not the samples'.
    rollouts = []
    with torch.no_grad():
        for _ in range(a.batches):
            pos, aa = gen.sample(cfg.batch_size, generator=rng)
            rollouts.append((pos, aa, table.normalize(table(pos, aa)).float()))

    for M in a.m_values:
        est, tru = [], []
        t0 = time.time()
        with torch.no_grad():
            for pos, aa, rn in rollouts:
                g = marginal_reward(
                    rn, objective=a.objective, N=a.N, M=M,
                    reference_point=tuple(cfg.reference_point), generator=rng,
                )
                est.append(g.double())
                tru.append(exact[pos, aa].double())
        secs = (time.time() - t0) / a.batches
        e = torch.cat(est)
        t = torch.cat(tru)
        # normalised comparison, per batch, exactly as the loss sees it
        en = torch.cat([minmax_norm(x).double() for x in est])
        tn = torch.cat([minmax_norm(x).double() for x in tru])
        out["by_M"].append({
            "M": M,
            "pearson_raw": pearson(e, t), "spearman_raw": spearman(e, t),
            "mse_raw": float((e - t).pow(2).mean()),
            "bias_raw": float((e - t).mean()),
            "pearson_normalized": pearson(en, tn),
            "spearman_normalized": spearman(en, tn),
            "mse_normalized": float((en - tn).pow(2).mean()),
            "frac_zero_estimate": float((e == 0).double().mean()),
            "frac_zero_exact": float((t == 0).double().mean()),
            "est_std": float(e.std()), "exact_std": float(t.std()),
            "wall_clock_s_per_batch": secs,
        })
        print(f"M={M:4d}  pearson={out['by_M'][-1]['pearson_raw']:.4f}  "
              f"spearman={out['by_M'][-1]['spearman_raw']:.4f}  "
              f"mse={out['by_M'][-1]['mse_raw']:.3e}  "
              f"zero_est={out['by_M'][-1]['frac_zero_estimate']:.3f}  "
              f"zero_exact={out['by_M'][-1]['frac_zero_exact']:.3f}  "
              f"{secs*1000:.1f} ms/batch", flush=True)

    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nexact population mean g = {out['exact_mean']:.6f} "
          f"(computed in {exact_secs:.2f} s)")


if __name__ == "__main__":
    main()
