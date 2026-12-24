#!/usr/bin/env python3
"""Phase 6 section 6: computational and information budgets, both benchmarks.

What is matched and what is not, stated rather than equalised:

* **Reward evaluations are matched exactly.**  Every arm draws the same
  on-policy batch of 256 and scores all 256 against the predictor table, for
  the same 500 steps.  The *information* budget is therefore identical.
* **Gradient evaluations are not matched, and cannot be.**  Rejection
  fine-tuning backpropagates through only the kept fraction of the batch;
  GRPO takes `n_inner` gradient steps on one rollout; DPO adds a frozen
  reference forward over every sampled item.  Equalising them would mean
  changing the number of reward observations, which is the budget that
  actually matters for a discovery campaign.  Both are reported.
* **Wall clock is reported but is the weakest of the three.**  Enzyme runs
  landed on a mix of A100-80GB and H200 nodes and used a per-target
  micro-batch chosen by protein length, so a wall-clock ratio is only
  meaningful *within* one target, and even there it mixes GPU models.  The
  ratio column is computed within (target, objective) against affine_rwr for
  that reason, and the GPU model is carried alongside.

Writes results/benchmark/computational_cost.csv.

    ./env/bin/python scripts/benchmark/cost.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "benchmark"
RESULTS = REPO / "results"


def gpu_of(run: str) -> str | None:
    f = RESULTS / run / "run_metadata.json"
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text()).get("environment", {}).get("gpu")
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.parse_args()

    f = OUT / "enzyme_per_run.csv"
    if not f.exists():
        sys.exit(f"missing {f}; run scripts/benchmark/enzyme_eval.py first")
    df = pd.read_csv(f)
    df = df[(df.variant == "primary") & df.objective.ne("-")].copy()
    df["gpu"] = df.run.map(gpu_of)

    cols = {"total_reward_evals": "reward_evals",
            "total_sampled_backwards": "sampled_backwards",
            "total_reference_forwards": "reference_forwards",
            "wall_clock_s": "wall_clock_s"}
    have = {k: v for k, v in cols.items() if k in df.columns}

    g = (df.groupby(["target", "objective", "algorithm"])
           .agg(n_runs=("run", "size"),
                gpus=("gpu", lambda s: "|".join(sorted(set(x for x in s if x)))),
                micro_batch=("micro_batch_size", "max"),
                **{v: (k, "mean") for k, v in have.items()},
                **{f"{v}_sd": (k, "std") for k, v in have.items()})
           .reset_index())

    # Wall-clock ratio against affine_rwr within the same (target, objective):
    # the only grouping where the comparison is not confounded by protein
    # length.  Still mixes GPU models, which `gpus` records.
    base = (g[g.algorithm == "affine_rwr"]
            .set_index(["target", "objective"])["wall_clock_s"])
    g["wall_clock_ratio_vs_affine_rwr"] = [
        (r.wall_clock_s / base.get((r.target, r.objective))
         if base.get((r.target, r.objective)) else None)
        for r in g.itertuples()]
    # The Phase 4 affine_rwr runs predate the budget counters, so their
    # measured gradient-evaluation count is absent.  It is not unknown: the
    # affine loss takes exactly one backward pass over the full rollout per
    # step, so the count is batch_size x reached_step by construction, and the
    # Phase 6 runs that *are* instrumented confirm that identity.  Fall back to
    # the analytic value rather than leaving every ratio blank, and record
    # which of the two each row used.
    if "sampled_backwards" not in g.columns:
        g["sampled_backwards"] = pd.NA
    analytic = (df.groupby(["target", "objective", "algorithm"])
                  .apply(lambda s: float((s.batch_size * s.reached_step).mean()),
                         include_groups=False)
                  .rename("analytic_backwards").reset_index())
    g = g.merge(analytic, on=["target", "objective", "algorithm"], how="left")
    g["sampled_backwards_source"] = [
        "measured" if pd.notna(v) else "analytic (batch_size x steps)"
        for v in g.sampled_backwards]
    g["sampled_backwards"] = g.sampled_backwards.fillna(g.analytic_backwards)
    bb = (g[g.algorithm == "affine_rwr"]
          .set_index(["target", "objective"])["sampled_backwards"])
    g["gradient_evals_ratio_vs_affine_rwr"] = [
        (r.sampled_backwards / bb.get((r.target, r.objective))
         if pd.notna(bb.get((r.target, r.objective)))
         and bb.get((r.target, r.objective)) else None)
        for r in g.itertuples()]
    g.insert(0, "benchmark", "enzyme")
    g.to_csv(OUT / "computational_cost.csv", index=False)

    print("per-algorithm budget, averaged over the six targets "
          "(reward evaluations are matched by construction):")
    for c in ("reward_evals", "reference_forwards"):
        if c not in g.columns:
            g[c] = pd.NA
    summary = (g.groupby("algorithm")
                 .agg(reward_evals=("reward_evals", "mean"),
                      gradient_evals=("sampled_backwards", "mean"),
                      reference_forwards=("reference_forwards", "mean"),
                      grad_ratio=("gradient_evals_ratio_vs_affine_rwr", "mean"),
                      wall_ratio=("wall_clock_ratio_vs_affine_rwr", "mean"),
                      n_runs=("n_runs", "sum")))
    print(summary.to_string(float_format=lambda v: f"{v:,.3f}"))

    print(f"wrote {OUT/'computational_cost.csv'}")


if __name__ == "__main__":
    main()
