#!/usr/bin/env python3
"""Experiment 2, additional analysis: marginal rewards of fixed candidates
over training.

Picks representative mutations from different regions of the
activity-expression landscape, then -- for each saved checkpoint of a run --
recomputes the *exact population* marginal hypervolume contribution of those
same mutations under that checkpoint's distribution.

The question is whether a candidate's value falls as the generator starts
producing other candidates representing the same trade-off.  Because the
marginal reward is exact (``exact_rewards.py``) rather than estimated, any
movement is a property of the distribution, not estimator noise.

    ./env/bin/python scripts/track_marginal_rewards.py \
        --run results/hv_eta60 --out results/track_hv_eta60.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact_rewards import exact_hypervolume_marginal
from generator import ESM2MutationGenerator
from rewards import RewardTable, load_wild_type
from train import Config

REPO = Path(__file__).resolve().parents[1]


def pick_representatives(rn: torch.Tensor, k_per_region: int = 3) -> dict:
    """Representative mutations from distinct regions of objective space.

    Regions are defined on the *fixed* normalised reward table, so the same
    mutations are tracked for every run and every checkpoint.
    """
    act, exp = rn[..., 0].flatten(), rn[..., 1].flatten()
    regions = {
        "high_act_high_exp": (act > act.quantile(0.98)) & (exp > exp.quantile(0.98)),
        "high_act_low_exp": (act > act.quantile(0.98)) & (exp < exp.quantile(0.30)),
        "low_act_high_exp": (act < act.quantile(0.30)) & (exp > exp.quantile(0.98)),
        "balanced_mid": (act > act.quantile(0.70)) & (act < act.quantile(0.80))
                        & (exp > exp.quantile(0.70)) & (exp < exp.quantile(0.80)),
        "low_both": (act < act.quantile(0.10)) & (exp < exp.quantile(0.10)),
    }
    out = {}
    for name, mask in regions.items():
        idx = mask.nonzero().flatten()
        if idx.numel() == 0:
            continue
        # deterministic pick: highest activity first, for reproducibility
        chosen = idx[act[idx].argsort(descending=True)][:k_per_region]
        out[name] = chosen.tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoints", nargs="+", default=None,
                    help="checkpoint dirs; default: the run's checkpoint_last")
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--max-forward-batch", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    run = Path(a.run)
    cfg = Config.load(run / "config.yaml")
    if a.max_forward_batch:
        cfg.max_forward_batch = a.max_forward_batch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, wild_type = load_wild_type(REPO / cfg.wild_type_fasta)
    table = RewardTable(REPO / cfg.predictions_csv, wild_type, device=device)
    rn = table.normalize(table.raw).double()               # [L, 20, 2]
    reps = pick_representatives(rn)

    cks = ([Path(c) for c in a.checkpoints] if a.checkpoints
           else [run / "checkpoint_last"])
    # The pretrained model is the step-0 reference point.
    stages = [("base", cfg.model_name)] + [(c.name, str(c)) for c in cks]

    series = {}
    for label, weights in stages:
        gen = ESM2MutationGenerator(
            wild_type, model_name=weights, device=device,
            temperature=cfg.temperature,
            max_forward_batch=cfg.max_forward_batch, amp_dtype=None,
        )
        gen.model.train(False)
        joint = gen.joint_probabilities()
        g = exact_hypervolume_marginal(joint, rn, a.N,
                                       tuple(cfg.reference_point))
        gflat = g.flatten()
        pflat = joint.flatten()
        series[label] = {
            "population_mean_g": float((pflat * gflat).sum()),
            "regions": {
                name: {
                    "indices": idx,
                    "marginal_reward": [float(gflat[i]) for i in idx],
                    "probability": [float(pflat[i]) for i in idx],
                }
                for name, idx in reps.items()
            },
        }
        print(f"{label:>18s}  population mean g = "
              f"{series[label]['population_mean_g']:.6e}", flush=True)
        for name in reps:
            r = series[label]["regions"][name]
            print(f"    {name:20s} g={['%.3e' % v for v in r['marginal_reward']]} "
                  f"p={['%.2e' % v for v in r['probability']]}")
        del gen

    Path(a.out).write_text(json.dumps(
        {"run": str(run), "N": a.N, "objective": cfg.objective,
         "reference_mode": cfg.reference_mode, "stages": series}, indent=2) + "\n")


if __name__ == "__main__":
    main()
