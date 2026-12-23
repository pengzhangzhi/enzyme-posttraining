#!/usr/bin/env python3
"""Phase 5 section 2: machine-readable inventory of every existing run.

Walks `results/*/`, reads each run's `config.yaml`, `run_metadata.json` and
step history, and emits one row per run describing *what was actually
trained* -- method, objective, target, seed, budgets, reward normalisation,
checkpoint step and which evaluation artifacts survive on disk.

The `directly_comparable` column is the important one.  A run is marked
comparable only if it could appear in a main table beside our method without
an asterisk: affine weighting, on-policy references, the standard 500-step /
batch-256 budget, and a tuned-or-transferred eta.  Exploratory ablations
(fixed references, pure/exp weighting, eta sweeps, resumed 2000-step runs)
are recorded but marked non-comparable, with the reason in `notes`.

    ./env/bin/python scripts/baselines/audit_baselines.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
OUT = RESULTS / "baselines" / "baseline_inventory.csv"

# Directories under results/ that aggregate other runs rather than being runs.
NOT_A_RUN = {"baselines", "cross_enzyme", "figures", "graddiag", "paper",
             "preference"}

# objective (+ weighting) -> canonical method name used in every Phase 5 table.
METHOD = {
    "mean_activity": "Expected reward maximization",
    "mean_expression": "Expected reward maximization (expression)",
    "scalarized": "Equal-weight scalarization",
    "best_of_n": "Max@k / Best-of-N optimization",
    "hypervolume": "Hypervolume fine-tuning",
    "preference_best_of_n": "Ours (preference-averaged best-of-N)",
}

STANDARD_STEPS = 500
STANDARD_BATCH = 256


def phase_of(name: str) -> str:
    if name.startswith("pilot_"):
        return "1-pilot"
    if name.startswith("full_"):
        return "1-full"
    if name.startswith("ce_"):
        return "4-cross-enzyme"
    if name.startswith("pref"):
        return "C-preference"
    if "_ref_" in name or name.endswith("_wpure") or name.endswith("_wexp"):
        return "3-ablation"
    if "_eta" in name:
        return "2-sweep"
    return "other"


def target_of(cfg: dict, name: str) -> str:
    """Enzyme the run was trained on, from the wild-type FASTA path."""
    fasta = str(cfg.get("wild_type_fasta", ""))
    stem = Path(fasta).name
    if stem.endswith("_wild_type.fasta"):
        return stem[: -len("_wild_type.fasta")]
    if stem == "wild_type.fasta":
        return "OXDA_RHOTO"
    return "unknown"


def last_step(run: Path) -> int | None:
    """Final step present in metrics.csv, or 0 for an eval-only arm."""
    mcsv = run / "metrics.csv"
    if not mcsv.exists():
        return 0 if (run / "final_metrics.json").exists() else None
    step = None
    with mcsv.open() as fh:
        for row in csv.DictReader(fh):
            if row.get("step"):
                step = int(float(row["step"]))
    return step


def main() -> None:
    rows = []
    for run in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        if run.name in NOT_A_RUN:
            continue
        cfg_path = run / "config.yaml"
        base_only = not cfg_path.exists()
        cfg = yaml.safe_load(cfg_path.read_text()) if not base_only else {}

        meta = {}
        mpath = run / "run_metadata.json"
        if mpath.exists():
            meta = json.loads(mpath.read_text())

        objective = cfg.get("objective", "")
        weighting = cfg.get("weighting", "affine")
        eta = cfg.get("eta")
        refmode = cfg.get("reference_mode", "onpolicy")
        steps = cfg.get("num_steps")
        batch = cfg.get("batch_size")
        micro = cfg.get("micro_batch_size")
        reached = last_step(run)

        # --- method name -------------------------------------------------
        if base_only or "base" in run.name:
            method = "Pretrained generator"
            objective = objective or "none"
        elif weighting == "exp":
            method = "Exponential reward-weighted regression"
        elif weighting == "pure":
            method = f"{METHOD.get(objective, objective)} (pure weighting)"
        else:
            method = METHOD.get(objective, objective or "unknown")

        # --- comparability -------------------------------------------------
        notes = []
        if base_only or "base" in run.name:
            comparable = "reference"
            notes.append("untrained pretrained distribution; evaluated at step 0")
        else:
            comparable = "yes"
            if weighting != "affine":
                comparable = "no"
                notes.append(f"{weighting} weighting (Phase 3 ablation, not the method)")
            if refmode != "onpolicy":
                comparable = "no"
                notes.append(f"reference_mode={refmode} (Phase 3 ablation)")
            if steps and steps != STANDARD_STEPS:
                comparable = "no"
                notes.append(f"trained {steps} steps, not {STANDARD_STEPS}")
            if reached and reached > STANDARD_STEPS:
                comparable = "step-pinned"
                notes.append(f"resumed to step {reached}; compare only at step {STANDARD_STEPS}")
            if batch and batch != STANDARD_BATCH:
                comparable = "no"
                notes.append(f"batch {batch} != {STANDARD_BATCH}")
            if micro and batch and micro != batch:
                notes.append(f"micro-batch {micro} (exact; memory only)")
            if phase_of(run.name) == "2-sweep":
                notes.append("eta-sweep arm; only the selected eta enters main tables")
            if phase_of(run.name) == "1-pilot":
                comparable = "no"
                notes.append("pilot run, superseded by the full run")

        artifacts = [n for n in ("metrics.csv", "final_metrics.json",
                                 "mutation_distribution.csv", "summary.md",
                                 "config.yaml", "run_metadata.json")
                     if (run / n).exists()]

        rows.append({
            "run_dir": f"results/{run.name}",
            "phase": phase_of(run.name),
            "method": method,
            "objective": objective or "none",
            "weighting": weighting if not base_only else "none",
            "target": target_of(cfg, run.name) if not base_only else "OXDA_RHOTO",
            "seed": cfg.get("seed", meta.get("seed", "")),
            "eta": "" if eta is None else eta,
            "N_train": cfg.get("N", ""),
            "M_groups": cfg.get("M", ""),
            "reference_mode": refmode if not base_only else "none",
            "train_steps_config": steps if steps else 0,
            "train_steps_reached": reached if reached is not None else "",
            "batch_size": batch if batch else "",
            "micro_batch_size": micro if micro else "",
            "learning_rate": cfg.get("learning_rate", ""),
            "eval_budget_N": cfg.get("eval", {}).get("primary_N", 10) if cfg else 10,
            "eval_exact_hv": cfg.get("eval", {}).get("exact_hv", "") if cfg else "",
            "reward_normalization": (meta.get("reward_normalization")
                                     or "fixed min-max over the reward table"),
            "predictor_fold": cfg.get("predictor_fold", ""),
            "checkpoint_step": STANDARD_STEPS if comparable == "step-pinned" else reached,
            "artifacts": ";".join(artifacts),
            "directly_comparable": comparable,
            "notes": "; ".join(notes),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {OUT.relative_to(REPO)}  ({len(rows)} runs)")
    from collections import Counter
    print("\nby comparability:")
    for k, v in Counter(r["directly_comparable"] for r in rows).most_common():
        print(f"  {v:4d}  {k}")
    print("\nby method:")
    for k, v in Counter(r["method"] for r in rows).most_common():
        print(f"  {v:4d}  {k}")
    print("\nby phase:")
    for k, v in Counter(r["phase"] for r in rows).most_common():
        print(f"  {v:4d}  {k}")


if __name__ == "__main__":
    main()
