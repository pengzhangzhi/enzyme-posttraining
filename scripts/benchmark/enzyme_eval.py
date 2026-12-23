#!/usr/bin/env python3
"""Phase 6 section 4: evaluate every completed enzyme generator, exactly.

No training happens here.  Every number comes from a saved
`mutation_distribution.csv` passed through `crosseval.evaluate`, the same
estimator Phase 4 and Phase 5 used, so a Phase 6 row is directly comparable
to theirs.  All metrics are the closed-form values computed from the
enumerated 19L categorical law -- never a Monte Carlo substitute.

What this adds over the Phase 5 retrospective:

* **The (objective, algorithm) factorisation.**  A run is identified by its
  target, objective and algorithm, so tables A and B are slices of one frame.
* **KL from the pretrained generator**, computed exactly between the two
  enumerated laws on the same support.  Needed for the matched-drift
  comparison, which is the only way the equal-compute ranking can be read
  honestly (Phase 5 found the ranking reverses once drift is matched).
* **Budget accounting** -- reward evaluations, sample-level backward passes,
  reference forwards and wall clock, summed over the run from metrics.csv.
* **A matched training budget, enforced.**  Any run whose config or metrics
  show a step count other than 500 is excluded and the exclusion recorded.

    ./env/bin/python scripts/benchmark/enzyme_eval.py
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "cross_enzyme"))

import crosseval  # noqa: E402
from targets import TARGETS  # noqa: E402

RESULTS = REPO / "results"
OUT = RESULTS / "benchmark"
REWARDS = RESULTS / "cross_enzyme" / "rewards"
STANDARD_STEPS = 500

# The pretrained generator's run directory, per target.  OXDA's predates the
# cross-enzyme naming convention.
BASE_RUN = {t: (f"ce_{t}_base" if t != "OXDA_RHOTO" else "full_base_esm2")
            for t in TARGETS}

# Only the screening budgets the Phase 6 tables use.  The exact hypervolume
# grid is the dominant cost of this script (SRC has 10,184 mutations, so its
# survival grid is ~1e8 cells); computing it for five values of N when the
# tables report one is waste.  N = 10 is the reported budget, unchanged from
# Phase 4, and N = 1 is free and equals the mean.
N_VALUES = (1, 10)

OBJECTIVES = ("mean_activity", "best_of_n", "scalarized", "hypervolume")
# `grpo_n1` is GRPO with n_inner = 1: one gradient step per fresh rollout, so
# the importance ratio is exactly 1 and the clip provably cannot bind.  It is
# the configuration Phase 5's GRPO arm actually ran, and it is the ONLY GRPO
# variant matched to the other arms on gradient steps as well as on reward
# evaluations (n_inner = 2 gets 1,000 Adam steps for 500 rollouts).  Both are
# reported; see tests/test_algorithms.py for the proof that n_inner = 1 is
# exactly std-normalised REINFORCE.
ALGORITHMS = ("affine_rwr", "rejection", "dpo", "reinforce", "grpo", "grpo_n1")

# Phase 2-4 ran the affine_rwr cells before the `_affine_rwr` suffix existed.
# The five evaluation targets used the cross-enzyme naming; OXDA, the
# development target, predates even that.  Those runs are still evaluated and
# reported, as `variant="legacy"` rows, but the reported tables use the
# `variant="primary"` Phase 6 runs, which sit at the hyperparameters selected
# on the SAME four-point grid the competing arms got.  Keeping both is what
# lets the paper say whether the Phase 6 selection changed anything.
OXDA_LEGACY_STEM = {"mean_activity": "meanact_eta100", "scalarized": "scal_eta100",
                    "best_of_n": "bon_eta100", "hypervolume": "hv_eta60"}


def affine_legacy(target: str, obj: str, seed: int) -> list[str]:
    """Legacy directory names for one cell, most specific first.

    Seed 42 is the trap.  Phase 2 wrote the OXDA seed-42 runs twice: once as
    the bare stem and once as an explicit `_seed42` directory, and for
    `bon_eta100` and `hv_eta60` the bare stem was later resumed to 2,000 steps
    while the `_seed42` directory stayed at 500.  Phase 5 excluded the
    2,000-step stem -- correctly -- but never picked up the valid 500-step
    `_seed42` run, so those two arms were averaged over 2 and 7 seeds while
    ours kept all 3 and all 8.  Restoring them flips the OXDA winner of Phase
    5's main table A.  The explicit `_seed42` directory therefore comes first
    for every seed, and the bare stem is only a fallback.
    """
    stem = (OXDA_LEGACY_STEM[obj] if target == "OXDA_RHOTO"
            else f"ce_{target}_{obj}")
    cands = [f"{stem}_seed{seed}"]
    if seed == 42:
        cands.append(stem)
    return cands


def kl_exact(p: torch.Tensor, q: torch.Tensor) -> float:
    """KL(p || q) in nats, over the shared enumerated support.

    `q` is the pretrained law.  Post-training can drive an entry of `p` to
    zero (no contribution, 0 log 0 = 0) but the pretrained generator assigns
    strictly positive probability everywhere, so the sum is finite and no
    clamping that would hide an infinity is applied.
    """
    mask = p > 0
    if bool((q[mask] <= 0).any()):
        raise ValueError("reference distribution has a zero where p is positive; "
                         "KL is infinite and must not be clamped away")
    return float((p[mask] * (p[mask].log() - q[mask].log())).sum())


def run_budget(run_dir: Path) -> dict:
    f = run_dir / "metrics.csv"
    if not f.exists():
        return {}
    m = pd.read_csv(f)
    out = {"wall_clock_s": float(m["wall_clock_s"].max()),
           "reached_step": int(m["step"].max())}
    for c in ("reward_evals", "sampled_forwards", "sampled_backwards",
              "reference_forwards"):
        if c in m:
            out[f"total_{c}"] = float(m[c].fillna(0).sum())
    for c in m.columns:
        if c.startswith("alg/"):
            out[c.replace("alg/", "alg_")] = float(m[c].dropna().mean()) \
                if m[c].notna().any() else None
    return out


def do_target(tname: str):
    rows, excluded, missing = [], [], []
    if True:
        land = crosseval.load_landscape(tname, REWARDS)
        n_mut = land.n_mutations

        # --- analytical uniform reference: p_i = 1/|M| exactly, no run needed
        uni = torch.full((n_mut,), 1.0 / n_mut, dtype=torch.float64)
        rows.append({"target": tname, "objective": "-", "algorithm": "uniform",
                     "seed": -1, "run": "(analytical)", "variant": "primary",
                     "source": "analytical",
                     **crosseval.evaluate(uni, land, n_values=N_VALUES), "kl_from_pretrained": None})

        # --- pretrained generator
        base_dir = RESULTS / BASE_RUN[tname]
        if not (base_dir / "mutation_distribution.csv").exists():
            missing.append({"target": tname, "objective": "-",
                            "algorithm": "pretrained", "seed": 42,
                            "expected_run": BASE_RUN[tname],
                            "reason": "missing artifact",
                            "detail": "no mutation_distribution.csv"})
            base_p = None
        else:
            base_p = crosseval.load_distribution(base_dir, land)
            rows.append({"target": tname, "objective": "-",
                         "algorithm": "pretrained", "seed": 42,
                         "run": BASE_RUN[tname], "variant": "primary",
                         "source": "phase1-4",
                         **crosseval.evaluate(base_p, land, n_values=N_VALUES),
                         "kl_from_pretrained": 0.0, **run_budget(base_dir)})

        # --- the (objective x algorithm x seed) matrix
        for obj in OBJECTIVES:
            for alg in ALGORITHMS:
                for seed in (42, 43, 44):
                    cands = [f"ce_{tname}_{obj}_{alg}_seed{seed}"]
                    if alg == "affine_rwr":
                        cands += affine_legacy(tname, obj, seed)
                    found = [c for c in cands
                             if (RESULTS / c / "final_metrics.json").exists()]
                    if not found:
                        missing.append({
                            "target": tname, "objective": obj, "algorithm": alg,
                            "seed": seed, "expected_run": cands[0],
                            "reason": "no experiment available",
                            "detail": "run directory absent or run did not finish"})
                        continue
                    for rank, hit in enumerate(found):
                        emit(rows, excluded, missing, land, base_p, tname,
                             obj, alg, seed, hit,
                             variant="primary" if rank == 0 else "legacy")
    return rows, excluded, missing


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, excluded, missing = [], [], []
    # Six independent targets on four cores, with other CPU work in flight:
    # torch is pinned to one thread per worker so the processes do not fight
    # over the same cores.  P6_WORKERS overrides the default.
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("P6_WORKERS", 3))) as ex:
        for r, e, m in ex.map(do_target, TARGETS):
            rows += r; excluded += e; missing += m

    pd.DataFrame(rows).to_csv(OUT / "enzyme_per_run.csv", index=False)
    pd.DataFrame(missing).to_csv(OUT / "missing_experiments.csv", index=False)
    (OUT / "enzyme_excluded.json").write_text(
        json.dumps(excluded, indent=2) + "\n")
    print(f"\n{len(rows)} evaluations, {len(missing)} missing, "
          f"{len(excluded)} excluded -> {OUT/'enzyme_per_run.csv'}")


def emit(rows, excluded, missing, land, base_p, tname, obj, alg, seed, hit,
         variant):
    d = RESULTS / hit
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    bud = run_budget(d)
    steps = cfg.get("num_steps")
    reached = bud.get("reached_step")
    if cfg.get("batch_size") != 256 or cfg.get("reference_mode", "onpolicy") != "onpolicy":
        missing.append({
            "target": tname, "objective": obj, "algorithm": alg,
            "seed": seed, "expected_run": hit,
            "reason": "incompatible evaluation protocol",
            "detail": f"batch_size={cfg.get('batch_size')}, "
                      f"reference_mode={cfg.get('reference_mode')}"})
        return
    if steps != STANDARD_STEPS or reached != STANDARD_STEPS:
        # The brief's five-way classification.  A run trained past the
        # protocol's 500 steps has a checkpoint at the wrong step, which is a
        # different defect from a run configured with a different batch size
        # or weighting -- the first is a checkpoint mismatch, the second an
        # incompatible protocol, and conflating them hides which runs could be
        # rescued by re-exporting a checkpoint.
        reason = ("checkpoint mismatch"
                  if (reached or 0) > STANDARD_STEPS
                  else "incompatible evaluation protocol")
        excluded.append({
            "target": tname, "objective": obj, "algorithm": alg,
            "seed": seed, "run": hit, "reason": reason,
            "detail": f"num_steps={steps}, reached_step={reached}, "
                      f"standard is {STANDARD_STEPS}"})
        missing.append({
            "target": tname, "objective": obj, "algorithm": alg,
            "seed": seed, "expected_run": hit, "reason": reason,
            "detail": f"num_steps={steps}, reached_step={reached}, "
                      f"standard is {STANDARD_STEPS}"})
        return
    try:
        p = crosseval.load_distribution(d, land)
    except (FileNotFoundError, ValueError, KeyError) as e:
        missing.append({
            "target": tname, "objective": obj, "algorithm": alg,
            "seed": seed, "expected_run": hit,
            "reason": "missing artifact", "detail": str(e)})
        return
    rows.append({
        "target": tname, "objective": obj, "algorithm": alg,
        "seed": seed, "run": hit, "variant": variant,
        "source": "phase6" if variant == "primary" else "phase2-4",
        **crosseval.evaluate(p, land, n_values=N_VALUES),
        "kl_from_pretrained": (kl_exact(p, base_p)
                               if base_p is not None else None),
        **bud,
        **{k: cfg.get(k) for k in
           ("eta", "top_q", "adv_norm", "clip", "n_inner",
            "dpo_beta", "learning_rate", "batch_size",
            "micro_batch_size")},
    })
    print(f"  {hit}", flush=True)


if __name__ == "__main__":
    main()
