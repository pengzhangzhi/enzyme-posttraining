#!/usr/bin/env python3
"""Experiment 3: decompose the training gradient into its two components.

The loss is exactly separable:

    loss = ((1 + eta * gn) * ce).mean()
         = ce.mean()  +  eta * (gn * ce).mean()
         = loss_self  +  eta * loss_reward

This script measures the two gradients separately over several *independent*
on-policy batches at a fixed checkpoint.  It never calls `optimizer.step()`, so
it cannot perturb training -- it is run offline against saved checkpoints.

Two population identities make the naive reading of `weight_mean` invalid, and
motivate measuring this directly instead:

    E_{x~p}[ grad CE(x) ]       = 0
    E_{x~p}[ gn(x) grad CE(x) ] = Cov_{x~p}( gn(x), grad CE(x) )

So `loss_self` has zero population gradient, and only the *variation* of gn
carries signal.  What we want to know is how large each component's
finite-sample estimate actually is, and how noisy.

Parameter subset: all trainable parameters of the 35M-parameter generator
(~34.8M floats).  Two running vectors are kept, so memory is ~280 MB; nothing
is subsampled.

    ./env/bin/python scripts/gradient_diagnostics.py \
        --run results/bon_eta20 --batches 8 --out results/graddiag_bon_eta20.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generator import ESM2MutationGenerator
from objectives import marginal_reward, minmax_norm
from rewards import RewardTable, load_wild_type
from train import Config

REPO = Path(__file__).resolve().parents[1]


def flat_grad(model) -> torch.Tensor:
    return torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
        for p in model.parameters() if p.requires_grad
    ])


def component_grad(gen, positions, amino_acids, weights, micro: int,
                   ) -> torch.Tensor:
    """Gradient of (weights * ce).mean() -- `weights=1` gives loss_self."""
    B = positions.shape[0]
    gen.model.zero_grad(set_to_none=True)
    for start in range(0, B, micro):
        sl = slice(start, start + micro)
        ce = gen.ce_loss(positions[sl], amino_acids[sl])
        ((weights[sl] * ce).sum() / B).backward()
    return flat_grad(gen.model).double()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="results/<run> directory to load a checkpoint from")
    ap.add_argument("--config", help="config to use (default: the run's own config.yaml)")
    ap.add_argument("--base", action="store_true",
                    help="diagnose the pretrained model instead of a checkpoint")
    ap.add_argument("--batches", type=int, default=8,
                    help="independent on-policy batches to average over")
    ap.add_argument("--seed", type=int, default=9001,
                    help="diagnostic RNG; deliberately distinct from the training seed")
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
    cfg_path = a.config or (run / "config.yaml" if run else "configs/default.yaml")
    cfg = Config.load(cfg_path)
    if a.micro_batch:
        cfg.micro_batch_size = a.micro_batch
    if a.max_forward_batch:
        cfg.max_forward_batch = a.max_forward_batch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, wild_type = load_wild_type(REPO / cfg.wild_type_fasta)
    table = RewardTable(REPO / cfg.predictions_csv, wild_type, device=device)

    # A checkpoint directory is loaded by passing it as `model_name`, the same
    # convention evaluate.py uses.
    if a.base:
        weights_from = cfg.model_name
    else:
        weights_from = str(run / "checkpoint_last")
        if not Path(weights_from).exists():
            raise SystemExit(f"no checkpoint at {weights_from}")
    gen = ESM2MutationGenerator(
        wild_type, model_name=weights_from, device=device,
        temperature=cfg.temperature, max_forward_batch=cfg.max_forward_batch,
        # fp32 throughout: bf16 rollouts are fine for training but would add
        # quantisation noise to a gradient-noise measurement.
        amp_dtype=None,
    )
    gen.model.train(False)  # dropout off, as in training

    rng = torch.Generator(device=device).manual_seed(a.seed)
    B, micro = cfg.batch_size, cfg.micro_batch_size

    n = 0
    sum_self = sum_rew = None          # running sums of the gradient vectors
    sq_self = sq_rew = 0.0             # running sums of squared norms
    dots = []                          # per-batch cos(grad_self, grad_reward)
    spars, stds, gmeans = [], [], []

    for _ in range(a.batches):
        with torch.no_grad():
            positions, amino_acids = gen.sample(B, generator=rng)
            rewards_n = table.normalize(table(positions, amino_acids)).float()
            g = marginal_reward(
                rewards_n, objective=cfg.objective, N=cfg.N, M=cfg.M,
                alpha=cfg.alpha, reference_point=tuple(cfg.reference_point),
                generator=rng,
            )
            gn = minmax_norm(g)

        g_self = component_grad(gen, positions, amino_acids,
                                torch.ones_like(gn), micro)
        g_rew = component_grad(gen, positions, amino_acids, gn, micro)

        sum_self = g_self if sum_self is None else sum_self + g_self
        sum_rew = g_rew if sum_rew is None else sum_rew + g_rew
        sq_self += float(g_self.pow(2).sum())
        sq_rew += float(g_rew.pow(2).sum())
        cos = float(torch.nn.functional.cosine_similarity(
            g_self, g_rew, dim=0))
        dots.append(cos)
        spars.append(float((g == 0).float().mean()))
        stds.append(float(gn.std()))
        gmeans.append(float(gn.mean()))
        n += 1
        del g_self, g_rew

    def stats(total, sqsum, label):
        mean = total / n
        mean_norm2 = float(mean.pow(2).sum())
        avg_norm2 = sqsum / n
        # tr(Cov) of the per-batch gradient estimate
        tr_cov = max(avg_norm2 - mean_norm2, 0.0)
        return {
            f"{label}_mean_grad_norm": mean_norm2 ** 0.5,
            f"{label}_rms_batch_grad_norm": avg_norm2 ** 0.5,
            f"{label}_sqrt_tr_cov": tr_cov ** 0.5,
            # ||E[g]|| / sqrt(tr Cov[g]): how much of a single batch's gradient
            # is signal rather than noise.
            f"{label}_snr": (mean_norm2 ** 0.5 / tr_cov ** 0.5) if tr_cov > 0 else float("inf"),
        }

    out = {
        "run": str(run) if run else "base",
        "objective": cfg.objective, "eta": cfg.eta, "N": cfg.N, "M": cfg.M,
        "batch_size": B, "batches": n, "diagnostic_seed": a.seed,
        "parameters": int(sum_self.numel()),
        **stats(sum_self, sq_self, "self"),
        **stats(sum_rew, sq_rew, "reward"),
        "cos_self_reward_mean": sum(dots) / n,
        "cos_self_reward_min": min(dots), "cos_self_reward_max": max(dots),
        "frac_zero_marginal_reward": sum(spars) / n,
        "normalized_reward_std": sum(stds) / n,
        "normalized_reward_mean": sum(gmeans) / n,
    }
    # The combined gradient is loss_self + eta*loss_reward, so its mean norm
    # follows from the two component means without a third backward pass.
    comb = (sum_self + cfg.eta * sum_rew) / n
    out["combined_mean_grad_norm"] = float(comb.pow(2).sum()) ** 0.5
    out["eta_times_reward_over_self"] = (
        cfg.eta * out["reward_mean_grad_norm"] / out["self_mean_grad_norm"]
        if out["self_mean_grad_norm"] > 0 else float("inf"))

    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
