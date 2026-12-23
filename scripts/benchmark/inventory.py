#!/usr/bin/env python3
"""Phase 6 section 2: a machine-readable inventory of every generator run.

Walks `results/*/` and records, for each run that has a config, the fields a
reader needs to decide whether two rows may be compared: the objective, the
algorithm and its hyperparameters, the target, the seed, the reward
normalisation, the step the reported checkpoint sits at, which artifacts
survive, and a verdict on direct comparability.

The verdict is mechanical, not editorial:

    reference     a pretrained / untrained reference distribution
    tuning        a seed-900/901 run; excluded from every reported number
    yes           500 steps, batch 256, on-policy reference, reached step 500
    no            differs from that protocol in a way that changes the result
    step-pinned   trained past 500 steps; its exported law is not the step-500 law

Exploratory ablations are not conflated with benchmark arms: the `phase`
column says which experiment a run belongs to, and only `phase6-benchmark`
and `phase4-cross-enzyme` rows feed the main tables.

    ./env/bin/python scripts/benchmark/inventory.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
OUT = REPO / "results" / "benchmark"
NOT_A_RUN = {"baselines", "benchmark", "cross_enzyme", "figures", "graddiag",
             "paper", "preference", "distribution_analysis"}
STANDARD_STEPS, STANDARD_BATCH = 500, 256
TARGETS = ("OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
           "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN")


def phase_of(name: str, cfg: dict) -> str:
    if name.startswith("tune_"):
        return "phase6-tuning"
    if any(f"_{a}_seed" in name for a in
           ("rejection", "dpo", "reinforce", "grpo", "affine_rwr")):
        return "phase6-benchmark"
    if name.startswith("ce_"):
        return "phase4-cross-enzyme"
    if name.startswith("pref"):
        return "experiment-c-preference"
    if cfg.get("weighting") != "affine" or cfg.get("reference_mode") != "onpolicy":
        return "phase3-ablation"
    if cfg.get("num_steps", 0) < 500:
        return "phase1-pilot"
    return "phase2-sweep"


def target_of(name: str, cfg: dict) -> str:
    for t in TARGETS:
        if t in name:
            return t
    wt = str(cfg.get("wild_type_fasta", ""))
    for t in TARGETS:
        if t in wt:
            return t
    return "OXDA_RHOTO"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(RESULTS.iterdir()):
        if not d.is_dir() or d.name in NOT_A_RUN:
            continue
        cf = d / "config.yaml"
        if not cf.exists():
            continue
        cfg = yaml.safe_load(cf.read_text()) or {}
        final = d / "final_metrics.json"
        met = d / "metrics.csv"
        reached = None
        if met.exists():
            try:
                reached = int(pd.read_csv(met, usecols=["step"])["step"].max())
            except Exception:
                reached = None
        base_only = "base" in d.name
        norm = None
        rm = d / "run_metadata.json"
        if rm.exists():
            try:
                j = json.loads(rm.read_text())
                norm = (j.get("reward_normalization")
                        or (j.get("reward_table") or {}).get("normalization"))
            except Exception:
                pass

        steps = cfg.get("num_steps")
        batch = cfg.get("batch_size")
        if base_only:
            verdict = "reference"
        elif d.name.startswith("tune_"):
            verdict = "tuning"
        else:
            verdict = "yes"
            if cfg.get("weighting", "affine") != "affine" and \
                    cfg.get("algorithm", "affine_rwr") == "affine_rwr":
                verdict = "no"
            if cfg.get("reference_mode", "onpolicy") != "onpolicy":
                verdict = "no"
            if batch and batch != STANDARD_BATCH:
                verdict = "no"
            if steps and steps != STANDARD_STEPS:
                verdict = "no"
            if reached and reached > STANDARD_STEPS:
                verdict = "step-pinned"
            if phase_of(d.name, cfg) == "phase1-pilot":
                verdict = "no"

        artifacts = [n for n in ("final_metrics.json", "metrics.csv",
                                 "mutation_distribution.csv", "config.yaml",
                                 "run_metadata.json", "summary.md")
                     if (d / n).exists()]
        rows.append({
            "run": d.name,
            "phase": phase_of(d.name, cfg),
            "target": target_of(d.name, cfg),
            "objective": cfg.get("objective"),
            "algorithm": cfg.get("algorithm", "affine_rwr"),
            "weighting": cfg.get("weighting"),
            "reference_mode": cfg.get("reference_mode"),
            "eta": cfg.get("eta"), "top_q": cfg.get("top_q"),
            "adv_norm": cfg.get("adv_norm"), "clip": cfg.get("clip"),
            "n_inner": cfg.get("n_inner"), "dpo_beta": cfg.get("dpo_beta"),
            "learning_rate": cfg.get("learning_rate"),
            "seed": cfg.get("seed"),
            "N": cfg.get("N"), "M": cfg.get("M"), "alpha": cfg.get("alpha"),
            "batch_size": batch, "micro_batch_size": cfg.get("micro_batch_size"),
            "num_steps": steps, "reached_step": reached,
            "checkpoint_step": reached,
            "reward_normalization": norm,
            "predictor_fold": cfg.get("predictor_fold"),
            "complete": final.exists(),
            "artifacts": ";".join(artifacts),
            "directly_comparable": verdict,
        })
    df = pd.DataFrame(rows).sort_values(["phase", "target", "objective",
                                         "algorithm", "seed"])
    df.to_csv(OUT / "baseline_inventory.csv", index=False)
    print(f"{len(df)} runs inventoried -> {OUT/'baseline_inventory.csv'}")
    print(df.groupby(["phase", "directly_comparable"]).size().to_string())
    print("\nby algorithm (benchmark + cross-enzyme phases only):")
    main_rows = df[df.phase.isin(("phase6-benchmark", "phase4-cross-enzyme"))]
    print(main_rows.groupby(["algorithm", "objective"]).size().to_string())


if __name__ == "__main__":
    main()
