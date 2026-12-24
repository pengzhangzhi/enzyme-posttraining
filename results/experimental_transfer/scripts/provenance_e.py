"""Provenance record for Experiment E.

Records what was read, what was produced and what each artifact is, with
SHA-256 digests for every committed export and every input that is not itself
committed.  Deliberately records NO raw predictor bounds, no checkpoint paths
beyond run-relative names, and no per-variant content.

The measured-activity min-max bounds ARE recorded: they are published
ProteinGym / Vanella et al. 2023 DMS values, not collaborator output.  The
MultiFit predictor's own score range stays out, as in Experiment D.
"""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import common_e as C


def digest(p: Path) -> dict:
    return {"path": str(p.relative_to(C.REPO)) if C.REPO in p.parents or p.is_relative_to(C.REPO)
            else str(p),
            "sha256": C.sha256_file(p), "bytes": p.stat().st_size}


def main() -> None:
    labels = C.load_labels()
    scale = C.measured_scale(labels)
    git = C.git_commit()

    # ---- inputs ----
    inputs = []
    for rel in ("data/predictions_fold0.csv", "data/predictions_ensemble.csv",
                "data/wild_type.fasta"):
        p = C.REPO / rel
        if p.exists():
            d = digest(p)
            d["committed"] = False
            d["note"] = ("collaborator's unpublished MultiFit predictor output; "
                         "gitignored, never committed")
            inputs.append(d)
    for k in range(5):
        p = C.DATA / f"measured_labels_fold{k}.csv"
        if p.exists():
            d = digest(p)
            d["committed"] = False
            d["note"] = ("published ProteinGym DMS measurements (Vanella et al. "
                         "2023) with this fold's split assignment; gitignored")
            inputs.append(d)
    p = C.DATA / "splits_fold0" / "fold_0_test.csv"
    if p.exists():
        d = digest(p)
        d["committed"] = False
        d["note"] = "definition of the primary evaluation population"
        inputs.append(d)

    # ---- runs evaluated ----
    import yaml
    runs = []
    for cfg_path in sorted(C.RESULTS.glob("*/config.yaml")):
        run = cfg_path.parent.name
        dist = cfg_path.parent / "mutation_distribution.csv"
        if not dist.exists():
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        if Path(str(cfg.get("predictions_csv", ""))).name != "predictions_fold0.csv":
            continue
        if Path(str(cfg.get("wild_type_fasta", ""))).name != "wild_type.fasta":
            continue
        runs.append({
            "run": run, "objective": cfg.get("objective"),
            "algorithm": cfg.get("algorithm", "affine_rwr"),
            "eta": cfg.get("eta"), "seed": cfg.get("seed"),
            "num_steps": cfg.get("num_steps"),
            "learning_rate": cfg.get("learning_rate"),
            "weighting": cfg.get("weighting", "affine"),
            "reward_table": "data/predictions_fold0.csv",
            "source_artifact": f"results/{run}/mutation_distribution.csv",
            "source_artifact_sha256": C.sha256_file(dist),
            "source_artifact_committed": False,
        })

    # ---- trajectory snapshots (recomputed, cached off-repo) ----
    traj = []
    for run, (mode, seed) in C.TRAJECTORY_RUNS.items():
        for step in (100, 200, 300, 400, 500):
            f = C.CACHE / run / f"step{step:05d}.csv"
            if not f.exists():
                continue
            traj.append({
                "run": run, "reference_mode": mode, "seed": seed, "step": step,
                "checkpoint": f"results/{run}/checkpoint_step{step:05d}",
                "recomputed_by": "evaluate.py --checkpoint ... "
                                 "--export-distribution (deterministic forward "
                                 "pass; no sampling, no training)",
                # The absolute cache location is deliberately NOT recorded,
                # matching Experiment D's treatment of off-repo collaborator
                # paths.  The digest is enough to verify a regenerated file.
                "cache_file": f"{run}/step{step:05d}.csv",
                "cache_sha256": C.sha256_file(f),
                "committed": False,
                "note": "carries per-variant predictor scores; off-repo only",
            })

    # ---- outputs ----
    outputs = []
    for f in sorted(C.TABLES.glob("*.csv")):
        d = digest(f); d["committed"] = True
        d["rows"] = int(sum(1 for _ in open(f)) - 1)
        outputs.append(d)
    for name in ("data_audit.csv", "main_tables.tex", "appendix_tables.tex",
                 "README.md"):
        f = C.OUT / name
        if f.exists():
            d = digest(f); d["committed"] = True
            outputs.append(d)
    figures = []
    for f in sorted(C.FIGURES.glob("*")):
        d = digest(f); d["committed"] = True
        figures.append(d)
    scripts = []
    for f in sorted((C.OUT / "scripts").glob("*.py")):
        d = digest(f); d["committed"] = True
        scripts.append(d)

    # figure -> source table mapping
    import figures_e
    fig_sources = {k: v for k, v in figures_e.SOURCES.items()}

    rec = {
        "experiment": "E -- bridging the gap between predicted and "
                      "experimental discovery",
        "target": C.TARGET,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git,
        "reference_commit_in_brief": "6a854ea",
        "nature_of_work": (
            "retrospective. No model was trained and nothing was sampled. "
            "Enumerated distributions at intermediate checkpoints were "
            "recomputed by a deterministic forward pass over the 19L candidate "
            "space; the step-500 recomputation reproduces each run's published "
            "distribution to a total variation below 4e-8."),
        "candidate_space": {"sequence_length": C.SEQ_LENGTH,
                            "n_single_mutants": C.N_CANDIDATES,
                            "n_measured": C.N_MEASURED,
                            "enumerable": True},
        "evaluation_populations": {
            C.P_HELD: {"n": 1278, "role": "primary; independent of the reward "
                                          "predictor", "class": "B (= D)"},
            C.P_MEASURED: {"n": C.N_MEASURED,
                           "role": "contrast only; the reward predictor was "
                                   "fitted on 5109 of these", "class": "A + B"},
            C.P_SEEN: {"n": 5109, "role": "explicit contamination contrast",
                       "class": "A"},
        },
        "observation_classes": {
            "A_used_by_reward_predictor": 5109,
            "B_independent_of_reward_predictor": 1278,
            "C_independent_of_all_ensemble_members": 0,
            "D_previously_inspected": 1278,
            "note": "B and D coincide exactly, so every analysis on the only "
                    "reward-independent population is exploratory rather than "
                    "confirmatory. C is empty because the five folds' test "
                    "sets partition the measured set.",
        },
        "measured_label_source": scale["source"],
        "measured_activity_bounds": {
            "min": scale["activity_measured_min"],
            "max": scale["activity_measured_max"],
            "n": scale["n"],
            "disclosure_note": "published DMS values; recorded deliberately. "
                               "The MultiFit predictor's own score range and "
                               "reward normalisation bounds are NOT recorded.",
        },
        "n_runs_evaluated": len(runs),
        "runs": runs,
        "trajectory_snapshots": traj,
        "screening_budget_grid": list(C.N_GRID),
        "inputs": inputs,
        "outputs": outputs,
        "figures": figures,
        "figure_sources": fig_sources,
        "scripts": scripts,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "limitations": [
            "The only population independent of the reward predictor is also "
            "the only one Experiment D already reported on; there is no "
            "untouched confirmatory split.",
            "No measured variant has a fully out-of-sample ensemble spread, so "
            "the uncertainty signal analysed is cross-validation variability, "
            "not epistemic uncertainty.",
            "The training trajectory is available for one objective "
            "(hypervolume) at one reward strength (eta=60); it does not "
            "generalise across objectives.",
            "Snapshots are 100 steps apart; dynamics between them are "
            "undetermined and nothing is interpolated.",
            "eta and learning rate were selected on predictor metrics, a "
            "surrogate-selection bias shared by every arm.",
            "All results are OXDA_RHOTO only. No cross-target claim is made.",
            "At N=1000 the predicted metric is at the population ceiling for "
            "99% of runs, so the transfer correlation there is not "
            "interpretable.",
        ],
        "claims_not_made": [
            "No biological improvement is claimed anywhere.",
            "Predictor scores are not measurements and are never substituted "
            "for them.",
            "Correlations are not interpreted causally.",
            "It is NOT claimed that increasing the screening budget "
            "necessarily increases the total error.",
        ],
    }

    out = C.OUT / "provenance.json"
    out.write_text(json.dumps(rec, indent=2, default=str) + "\n")
    print(f"wrote {out.relative_to(C.REPO)}")
    print(f"  runs {len(runs)}, snapshots {len(traj)}, inputs {len(inputs)}, "
          f"tables {len(outputs)}, figures {len(figures)}, scripts {len(scripts)}")


if __name__ == "__main__":
    main()
