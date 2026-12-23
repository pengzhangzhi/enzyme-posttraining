#!/usr/bin/env python3
"""Phase 5 section 7: retrospective evaluation of every completed baseline.

No training happens here.  Every number comes from a saved
`mutation_distribution.csv` passed through the *same* `crosseval.evaluate`
used by Phase 4, so a Phase 5 row and a Phase 4 row are the same estimator on
the same landscape.

Two things this script does that Phase 4 did not:

* **Adds the analytical uniform reference.**  Uniform sampling over the 19L
  single-mutant space needs no run directory -- it is `p_i = 1/|M|` exactly,
  so it is evaluated at machine precision for every target.  It is the only
  honest lower anchor: the pretrained generator is already a strong prior, so
  "better than pretrained" and "better than chance" are different claims.

* **Enforces a matched training budget.**  Two OXDA runs (`bon_eta100`,
  `hv_eta60`, both seed 42) were resumed to 2,000 steps, so their exported
  distribution is the step-2,000 law, not step-500.  Including them would
  compare a 2,000-step arm against 500-step arms.  They are *excluded* here
  and the exclusion is recorded in the output, rather than silently averaged
  in.  The seed-43+ replicas of the same arms ran the standard 500 steps and
  are used instead.

Missing arms are reported as missing.  `preference_best_of_n` was only ever
trained on the development target, so its row is OXDA-only; the five
evaluation targets are left empty rather than filled.

    ./env/bin/python scripts/baselines/retro_cross_enzyme.py
"""
from __future__ import annotations

import csv
import json
import sys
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
OUT = RESULTS / "baselines"
REWARDS = RESULTS / "cross_enzyme" / "rewards"

TARGET_ORDER = ["OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
                "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN"]

# Canonical method order for every Phase 5 table.
METHOD_ORDER = [
    "Uniform random sampling",
    "Pretrained generator",
    "Expected reward maximization",
    "Equal-weight scalarization",
    "Max@k / Best-of-N optimization",
    "Hypervolume fine-tuning",
    "Ours (preference-averaged best-of-N)",
]

# OXDA (development target) arm -> method.  The eta for each is the one
# Phase 2 selected and Phase 4 transferred unchanged.
OXDA_ARMS = {
    "Pretrained generator": ["full_base_esm2"],
    "Expected reward maximization": ["meanact_eta100", "meanact_eta100_seed43",
                                     "meanact_eta100_seed44"],
    "Equal-weight scalarization": ["scal_eta100", "scal_eta100_seed43",
                                   "scal_eta100_seed44"],
    # seed 42 ('bon_eta100') resumed to 2,000 steps -> excluded, see docstring
    "Max@k / Best-of-N optimization": ["bon_eta100_seed43", "bon_eta100_seed44"],
    # seed 42 ('hv_eta60') resumed to 2,000 steps -> excluded
    "Hypervolume fine-tuning": [f"hv_eta60_seed{s}" for s in range(43, 50)],
    "Ours (preference-averaged best-of-N)": (
        ["pref_eta200"] + [f"pref_eta200_seed{s}" for s in range(43, 50)]),
}

# The five evaluation targets: objective -> method, three seeds each.
CE_OBJ = {
    "mean_activity": "Expected reward maximization",
    "scalarized": "Equal-weight scalarization",
    "best_of_n": "Max@k / Best-of-N optimization",
    "hypervolume": "Hypervolume fine-tuning",
}

EXCLUDED = [
    {"run": "results/bon_eta100", "target": "OXDA_RHOTO",
     "reason": "resumed to 2,000 steps; exported distribution is step 2,000, "
               "not the step-500 budget every other arm uses"},
    {"run": "results/hv_eta60", "target": "OXDA_RHOTO",
     "reason": "resumed to 2,000 steps; exported distribution is step 2,000, "
               "not the step-500 budget every other arm uses"},
]


def arms_for(target: str) -> dict[str, list[str]]:
    """method -> list of run directory names, for one target."""
    if target == "OXDA_RHOTO":
        return dict(OXDA_ARMS)
    out = {"Pretrained generator": [f"ce_{target}_base"]}
    for obj, method in CE_OBJ.items():
        runs = [f"ce_{target}_{obj}"] + [
            f"ce_{target}_{obj}_seed{s}" for s in (43, 44)]
        out[method] = [r for r in runs if (RESULTS / r).is_dir()]
    return out


def steps_of(run: Path) -> int | None:
    cfg = run / "config.yaml"
    if not cfg.exists():
        return 0          # eval-only pretrained arm
    return yaml.safe_load(cfg.read_text()).get("num_steps")


def main() -> None:
    rows: list[dict] = []
    missing: list[dict] = []

    for target in TARGET_ORDER:
        land = crosseval.load_landscape(target, REWARDS, fold=0)
        n_mut = land.n_mutations
        print(f"\n=== {target}  ({n_mut} mutations) ===")

        # ---- analytical uniform reference -------------------------------
        uni = torch.full((n_mut,), 1.0 / n_mut, dtype=torch.float64)
        res = crosseval.evaluate(uni, land)
        rows.append({"target": target, "method": "Uniform random sampling",
                     "run_dir": "(analytic)", "seed": "", "train_steps": 0,
                     **{k: v for k, v in res.items() if k != "target"}})
        print(f"  {'Uniform random sampling':38s} "
              f"bo10={res['expected_max_activity_N10']:.5f}  "
              f"hv10={res.get('expected_hypervolume_N10') or float('nan'):.5f}")

        # ---- saved distributions ----------------------------------------
        for method, runs in arms_for(target).items():
            for name in runs:
                rd = RESULTS / name
                if not rd.is_dir():
                    missing.append({"target": target, "method": method,
                                    "run_dir": f"results/{name}",
                                    "reason": "run directory does not exist"})
                    continue
                if not (rd / "mutation_distribution.csv").exists():
                    missing.append({"target": target, "method": method,
                                    "run_dir": f"results/{name}",
                                    "reason": "no exported mutation_distribution.csv"})
                    continue
                probs = crosseval.load_distribution(rd, land)
                res = crosseval.evaluate(probs, land)
                cfg = {}
                if (rd / "config.yaml").exists():
                    cfg = yaml.safe_load((rd / "config.yaml").read_text())
                rows.append({
                    "target": target, "method": method,
                    "run_dir": f"results/{name}", "seed": cfg.get("seed", ""),
                    "train_steps": steps_of(rd),
                    "eta": cfg.get("eta", ""),
                    **{k: v for k, v in res.items() if k != "target"}})
                print(f"  {method:38s} {name:34s} "
                      f"bo10={res['expected_max_activity_N10']:.5f}  "
                      f"hv10={res.get('expected_hypervolume_N10') or float('nan'):.5f}")

        # ---- record the methods with no run on this target ---------------
        have = {r["method"] for r in rows if r["target"] == target}
        for m in METHOD_ORDER:
            if m not in have:
                missing.append({
                    "target": target, "method": m, "run_dir": "",
                    "reason": "never trained on this target; left empty rather "
                              "than imputed"})

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "retro_per_run.csv", index=False)

    with (OUT / "retro_excluded.json").open("w") as fh:
        json.dump({"excluded_runs": EXCLUDED, "missing_arms": missing},
                  fh, indent=2)

    print(f"\nwrote results/baselines/retro_per_run.csv  ({len(df)} evaluations)")
    print(f"wrote results/baselines/retro_excluded.json  "
          f"({len(EXCLUDED)} excluded, {len(missing)} missing arms)")


if __name__ == "__main__":
    main()
