"""Write `results/calibrated_rewards/provenance.json`.

Records inputs with checksums, the design decisions that cannot be read off
the tables, and -- deliberately -- the claims Experiment G does *not* make.

The 21 post-training runs and the calibrated reward tables are referenced by
name and by the structural facts needed to rebuild them, never by content:
the tables are transformed proprietary predictor output and are gitignored.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import common_g as C

sys.path.insert(0, str(C.RESULTS_G / "scripts"))
import g5_evaluate_runs as G5  # noqa: E402


def main() -> None:
    inputs = {}
    for rel in ("data/predictions_fold0.csv", "data/predictions_fold0.meta.json",
                "data/predictions_ensemble.csv", "data/wild_type.fasta",
                *[f"data/measured_labels_fold{k}.csv" for k in range(5)]):
        p = C.REPO / rel
        inputs[rel] = {"sha256": C.sha256_file(p), "bytes": p.stat().st_size}
    for k in range(5):
        for s in ("train", "val", "test"):
            rel = f"data/splits_fold{k}/fold_{k}_{s}.csv"
            inputs[rel] = {"sha256": C.sha256_file(C.REPO / rel)}

    sel = json.loads((C.TABLES / "selected_method.json").read_text())
    tabs = sorted(p.name for p in C.TABLES.glob("*.csv"))
    figs = sorted(p.stem for p in C.FIGURES.glob("*.pdf"))
    g = G5.discover_g_runs()

    lab = C.load_labels()
    sc = C.measured_scale(lab)

    prov = {
        "experiment": "G -- post-training with calibrated rewards",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": C.git_commit(),
        "protocol": "results/calibrated_rewards/PROTOCOL.md (pre-registered)",
        "target": "OXDA_RHOTO, 19L = 6916 single mutants, 6387 measured",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "inputs": inputs,
        "data_roles": {
            "FIT": "each predictor fold's own train+val; never used here",
            "DEV": {
                "definition": "union of the fold-1..4 test sets",
                "n": C.N_DEV,
                "predictions": "out-of-fold: each variant scored by the fold "
                               "that held it out",
                "used_for": ["reward-model characterisation (G1)",
                             "calibration fitting and method selection (G2)",
                             "the affine rescaling that makes a representation "
                             "an estimator (G4)"],
            },
            "EVAL": {
                "definition": "the fold-0 test set",
                "n": C.N_EVAL,
                "predictions": "the fold-0 predictor, out-of-sample there",
                "used_for": ["the single evaluation pass (G5)"],
                "status": "EXPLORATORY -- inspected by Experiments D, E and F",
            },
            "disjointness": "DEV and EVAL are disjoint by construction; the five "
                            "KFold test sets partition the 6387 measured variants",
        },
        "design": {
            "affine_invariance": (
                "train.py weights are 1 + eta * minmax_norm(g); minmax_norm is "
                "invariant to r -> a*r + b for a > 0, so `original` and `linear` "
                "are the same post-training method and calibration quality is "
                "scored modulo positive affine maps"),
            "score_scale": ("predicted activity standardised within its own fold's "
                            "6916-row candidate table, a positive affine map"),
            "primary_calibration_metric": "5-fold cross-validated affine-optimal MSE on DEV",
            "selection_rule": sel["selection_rule"],
            "selected_method": sel["selected_method"],
            "post_hoc_arms": sel.get("excluded_post_hoc_arms", []),
            "uncertainty": {
                "variant-level": "nonparametric bootstrap over variants; paired "
                                 "bootstrap for between-method MSE differences",
                "run-level": "cluster bootstrap over configuration families "
                             "(every config field but the seed)",
                "arm-level": "exact permutation over 3 vs 3 seeds (20 arrangements), "
                             "so p < 0.1 is unreachable by construction",
            },
            "null_reference": ("Gaussian copula matched to the observed Spearman and "
                               "rank-mapped onto the empirical measured margin; "
                               "identical to Experiment F"),
            "measured_scale": sc,
        },
        "reward_tables": {
            "location": "data/predictions_calibrated_<method>.csv",
            "tracked_by_git": False,
            "reason": "transformed proprietary predictor output",
            "rebuild": "results/calibrated_rewards/scripts/g3_build_reward_tables.py",
            "methods": list(C.METHODS_POST),
        },
        "runs": {
            "new": sorted(g["run"].tolist()),
            "n_new": int(len(g)),
            "reused_standard_arm": G5.STANDARD_RUNS,
            "reused_pretrained": C.PRETRAINED_RUN,
            "frozen_runs_for_the_retrospective": 322,
            "matched_on": ["objective", "eta", "num_steps", "batch_size",
                           "learning_rate", "model_name", "temperature",
                           "weighting", "seeds"],
            "differs_only_in": "predictions_csv",
        },
        "scripts": sorted(p.name for p in (C.RESULTS_G / "scripts").glob("*.py"))
                   + ["verify.py"],
        "tables": tabs,
        "figures": figs,
        "limitations": [
            "EVAL is the fold-0 test set, already inspected in Experiments D, E "
            "and F, so every EVAL number is exploratory, not confirmatory. No "
            "untouched measured population exists for a fold-0-reward generator.",
            "The calibration map is fit on folds 1-4 and applied to fold-0 scores. "
            "It is correct only where the fold-0 predictor is itself out-of-sample "
            "-- 1278 of 6916 candidates. On the other 5638 the fold-0 score is "
            "optimistic and so is its calibrated value.",
            "The endpoint has a measured noise floor of sd 0.0128 (max 0.0201) "
            "per arm, established by an analytically exact no-op: `linear` is a "
            "positive affine rescaling of `original`, which train.py's weights "
            "are invariant to. No difference below that floor is interpretable, "
            "and at 8 runs per arm the minimum detectable difference is 0.0179 "
            "against a total post-training effect of 0.0196. Resolving a 10% "
            "method effect would need roughly 100 runs per arm.",
            "The floor is chaos, not nondeterminism: on fixed hardware the "
            "pipeline is bit-reproducible (max TV 1.0e-13 across identical "
            "reruns). The 1e-8 epsilon in objectives.py's minmax_norm does not "
            "scale with the reward, leaving a 4.0e-06 residual in the training "
            "weights that 500 steps amplify ~5000x into the endpoint. Changing "
            "GPU model (H200 vs A100) perturbs the trajectory comparably, which "
            "is why the frozen Experiment D-F runs do not reproduce exactly on "
            "the A100s used here.",
            "By extension, three-seed comparisons anywhere in this repository "
            "cannot resolve differences below roughly 0.03. This bears on "
            "several objective comparisons in Experiments D and F. It does not "
            "bear on findings that involve no training.",
            "eta = 100 was inherited from the existing arms, not tuned for a "
            "calibrated reward, whose spacing eta multiplies differently.",
            "Wang et al.'s LSC derivation assumes an exponential-tilt objective, "
            "pi* proportional to pi_0 exp(u/gamma). This repository's affine "
            "weighting with in-batch min-max normalisation discards the absolute "
            "reward scale that derivation depends on, so only the *shape* of LSC "
            "transfers, not the method.",
            "Every reward is a frozen predictor score. The measured labels are "
            "published ProteinGym (Vanella et al. 2023) DMS values, not new "
            "measurements, and nothing here was validated in a laboratory.",
            "The retrospective estimator comparison uses one target, one "
            "predictor family and one proposal shape; the bias cancellation that "
            "favours the coarse maps is specific to how concentrated these "
            "proposals are.",
        ],
        "claims_not_made": [
            "No claim that any method improves a biological property.",
            "No claim that calibrated rewards beat the standard reward at this "
            "sample size; the seed spread exceeds the between-arm differences.",
            "No claim that the DEV-fitted conditional mean is the correct reward "
            "for the affine weighting rule -- that rule is not an expected-value "
            "maximiser.",
            "No causal claim that saturation explains the estimation bias; the "
            "decomposition is descriptive and both are measured on the same runs.",
            "No confirmatory inference: classes B (reward-independent) and D "
            "(previously inspected) coincide on EVAL, as in Experiment F.",
        ],
    }
    C.dump_json(prov, C.RESULTS_G / "provenance.json")


if __name__ == "__main__":
    main()
