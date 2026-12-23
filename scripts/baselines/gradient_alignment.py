#!/usr/bin/env python3
"""Phase 5 section 5: bias and variance of each arm's gradient estimator.

Measured at the *initial* distribution, before any arm has moved, because
that is the only point at which all arms are comparable: once they diverge,
each is measuring its own gradient at its own parameters, and a low cosine
could mean a bad estimator or simply a converged one with a near-zero true
gradient.

Two numbers per arm:

  grad_cos_to_exact   cosine between the arm's *mean* update direction over
                      many independent batches and the exact population
                      gradient of the objective.  This is a bias measure: an
                      unbiased estimator scores 1 however noisy it is.
  grad_var_trace      trace of the per-batch gradient covariance.  This is a
                      variance measure, independent of the bias.

Reading the result, and what it does NOT say
--------------------------------------------
A cosine below 1 is not automatically a defect.  `exp_rwr` implements the
exponential tilt whose fixed point is p ∝ p_0 * exp(g/beta) -- a
KL-regularised target that is deliberately *not* the maximiser of E[g].  Its
low cosine therefore measures "aims somewhere else by design", not "is
broken".  The same caution applies to `rejection`, which discards the
gradient information carried by the rejected samples.  What the table does
establish is which arms are chasing the stated objective and which are
chasing a surrogate -- a distinction that matters when a paper claims a
method optimises a discovery objective.

    ./env/bin/python scripts/baselines/gradient_alignment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "baselines"))

from optimizers import RunConfig, STOCHASTIC, _grad_diagnostics  # noqa: E402
import categorical_benchmark as cb  # noqa: E402

OUT = REPO / "results" / "baselines" / "gradient_alignment.csv"
OBJECTIVES = ("mean_activity", "best_of_n", "hypervolume")
BATCH, REPS = 1024, 32


def main() -> None:
    hp = {}
    f = REPO / "results" / "baselines" / "tuned_hyperparameters.json"
    if f.exists():
        import json
        hp = {a: (v["hyperparameter"], v["value"])
              for a, v in json.loads(f.read_text()).items()
              if not a.startswith("_")}

    rows = []
    for lsc in cb.LANDSCAPES:
        for lseed in (0, 1, 2):
            land = cb.make_landscape(lsc, K=256, seed=lseed)
            for obj in OBJECTIVES:
                for arm in STOCHASTIC:
                    kw = {hp[arm][0]: hp[arm][1]} if arm in hp else {}
                    cfg = RunConfig(arm=arm, objective=obj, landscape=lsc,
                                    K=256, landscape_seed=lseed,
                                    batch_size=BATCH, grad_var_reps=REPS, **kw)
                    d = _grad_diagnostics(land.logits0.clone(), land, cfg,
                                          torch.Generator().manual_seed(3))
                    rows.append({"landscape": lsc, "landscape_seed": lseed,
                                 "objective": obj, "arm": arm,
                                 "batch_size": BATCH, "reps": REPS, **kw, **d})
            print(f"  {lsc} seed{lseed} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    print("\n=== mean gradient cosine to the exact population gradient ===")
    piv = df.pivot_table(index="arm", columns="objective",
                         values="grad_cos_to_exact", aggfunc="mean")
    print(piv.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n=== gradient variance (trace of covariance), log10 ===")
    import numpy as np
    piv2 = df.pivot_table(index="arm", columns="objective",
                          values="grad_var_trace", aggfunc="mean")
    print(piv2.apply(np.log10).to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\nwrote {OUT.relative_to(REPO)}  ({len(df)} measurements)")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
