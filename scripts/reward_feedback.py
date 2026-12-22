#!/usr/bin/env python3
"""Experiment 2, mechanism: does a candidate's marginal reward fall as the
generator starts covering its region?

This isolates the feedback from training.  Rather than watching a real run, it
takes a generator's exact categorical law and *synthetically* concentrates it
toward the high-reward region, then recomputes each candidate's exact
population marginal reward at every concentration level.

Concentration is a tilt: `p_t(x) proportional to p_0(x) * exp(t * s(x))`, where
`s` is the candidate's scalarized normalised reward.  `t = 0` is the original
distribution; larger `t` is a generator that increasingly produces good
candidates.  Nothing is trained, so any change in a candidate's marginal
reward is caused purely by what the *rest* of the distribution is doing.

    ./env/bin/python scripts/reward_feedback.py --run results/full_base_esm2 \
        --out results/reward_feedback.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact_rewards import exact_hypervolume_marginal

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/full_base_esm2")
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--tilts", type=float, nargs="+",
                    default=[0.0, 1.0, 2.0, 4.0, 8.0, 16.0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    run = Path(a.run) if Path(a.run).is_absolute() else REPO / a.run
    d = pd.read_csv(run / "mutation_distribution.csv")
    p0 = torch.tensor(d["prob_joint"].to_numpy(), dtype=torch.float64)
    p0 = p0 / p0.sum()
    rn = torch.tensor(
        d[["activity_normalized", "expression_normalized"]].to_numpy(),
        dtype=torch.float64)
    scal = 0.5 * rn[:, 0] + 0.5 * rn[:, 1]
    names = d["mutation"].tolist()

    # Representative candidates from distinct regions, chosen once on the
    # fixed reward table so the same mutations are tracked at every tilt.
    act, exp = rn[:, 0], rn[:, 1]
    regions = {
        "high_act_high_exp": (act > act.quantile(0.98)) & (exp > exp.quantile(0.98)),
        "high_act_low_exp": (act > act.quantile(0.98)) & (exp < exp.quantile(0.30)),
        "low_act_high_exp": (act < act.quantile(0.30)) & (exp > exp.quantile(0.98)),
        "balanced_mid": (act > act.quantile(0.70)) & (act < act.quantile(0.80))
                        & (exp > exp.quantile(0.70)) & (exp < exp.quantile(0.80)),
    }
    picks = {}
    for name, mask in regions.items():
        idx = mask.nonzero().flatten()
        if idx.numel():
            picks[name] = int(idx[act[idx].argsort(descending=True)][0])

    out = {"run": run.name, "N": a.N, "tilts": a.tilts,
           "candidates": {k: names[i] for k, i in picks.items()},
           "series": []}
    print(f"{'tilt':>6} {'mass>q98':>9} {'pop mean g':>12}  " +
          "  ".join(f"{k[:16]:>16}" for k in picks))
    for t in a.tilts:
        logp = p0.log() + t * scal
        p = torch.softmax(logp, 0)
        g = exact_hypervolume_marginal(p, rn, a.N)
        hi = float(p[scal > scal.quantile(0.98)].sum())
        rec = {"tilt": t, "mass_above_q98": hi,
               "population_mean_g": float((p * g).sum()),
               "per_candidate": {k: {"g": float(g[i]), "p": float(p[i])}
                                 for k, i in picks.items()}}
        out["series"].append(rec)
        print(f"{t:>6g} {hi:>9.4f} {rec['population_mean_g']:>12.5e}  " +
              "  ".join(f"{rec['per_candidate'][k]['g']:>16.4e}" for k in picks))

    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print("\nrelative to tilt 0:")
    base = out["series"][0]["per_candidate"]
    for k in picks:
        ratios = [s["per_candidate"][k]["g"] / base[k]["g"] for s in out["series"]]
        print(f"  {k:20s} " + "  ".join(f"{r:6.3f}" for r in ratios))
    print(f"  {'population mean':20s} " + "  ".join(
        f"{s['population_mean_g']/out['series'][0]['population_mean_g']:6.3f}"
        for s in out["series"]))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
