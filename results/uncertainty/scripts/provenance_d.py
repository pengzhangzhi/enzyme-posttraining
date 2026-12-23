"""Write results/uncertainty/provenance.json.

Records what was read, what was computed and what was deliberately withheld.

Withheld on purpose, and noted in the file itself:
  * the reward normalisation bounds and the raw MultiFit score range -- these
    are collaborator predictor output and the whole analysis is reported in
    normalised units, so the bounds are not needed to reproduce a number here.
    The input tables are pinned by sha256 instead.
  * every per-variant identity, sequence and score.

The measured activity min-max bounds ARE recorded, because the measurements
are published ProteinGym DMS values and the bounds are needed to convert the
reported normalised experimental numbers back to measured units.

Run:  ./env/bin/python results/uncertainty/scripts/provenance_d.py
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone

import pandas as pd

import common as C


def main() -> None:
    labels = C.load_labels()
    scale = C.measured_scale(labels)
    split_counts = {
        f"fold{k}": labels[f"split_fold{k}"].value_counts().to_dict()
        for k in range(5)}

    runs = []
    for method, rs in C.RUNS.items():
        for run_name, seed in rs:
            d = C.RESULTS / run_name
            cfg = {}
            cpath = d / "config.yaml"
            if cpath.exists():
                for line in cpath.read_text().splitlines():
                    if ":" in line and not line.startswith((" ", "-", "#")):
                        k, v = line.split(":", 1)
                        cfg[k.strip()] = v.strip()
            runs.append({
                "run_name": run_name, "method": method, "seed": seed,
                "checkpoint_step": C.CHECKPOINT_STEP,
                "objective": cfg.get("objective", "none (pretrained)"),
                "eta": cfg.get("eta"),
                "num_steps": cfg.get("num_steps"),
                "predictions_csv": cfg.get("predictions_csv"),
                "distribution_sha256": C.sha256_file(
                    d / "mutation_distribution.csv"),
            })

    inputs = {}
    for rel in [f"predictions_fold{C.REWARD_FOLD}.csv",
                f"predictions_fold{C.REWARD_FOLD}.meta.json",
                "predictions_ensemble.csv", "predictions_ensemble.meta.json"] + \
               [f"measured_labels_fold{k}.csv" for k in range(5)] + \
               [f"splits_fold{C.REWARD_FOLD}/fold_{C.REWARD_FOLD}_{s}.csv"
                for s in ("train", "val", "test")]:
        p = C.DATA / rel
        if p.exists():
            inputs[f"data/{rel}"] = C.sha256_file(p)

    outputs = {}
    for name in ("data_audit.csv", "main_results.csv", "calibration.csv"):
        p = C.OUT / name
        if p.exists():
            outputs[name] = {"sha256": C.sha256_file(p),
                             "rows": int(len(pd.read_csv(p)))}
    figures = {p.name: C.sha256_file(p)
               for p in sorted(C.FIGURES.glob("*")) if p.is_file()}
    scripts = {p.name: C.sha256_file(p)
               for p in sorted((C.OUT / "scripts").glob("*.py"))}

    doc = {
        "experiment": "D -- discovery under reward uncertainty",
        "target": C.TARGET,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "nature_of_work": "retrospective analysis of completed runs; no model "
                          "was trained, loaded or sampled",
        "repo": C.git_commit(),

        "question": "does accounting for uncertainty in fitness predictions "
                    "improve discovery performance on experimental ground "
                    "truth?",

        "reward_predictor": {
            "artifact": f"data/predictions_fold{C.REWARD_FOLD}.csv",
            "model": "MultiFit 2-head joint model, fold 0",
            "note": "every run in this comparison optimised this single fold, "
                    "not the 5-fold ensemble",
            "fitted_on_measured_variants": int(
                (labels[f"split_fold{C.REWARD_FOLD}"] != "test").sum()),
            "held_out_measured_variants": int(
                (labels[f"split_fold{C.REWARD_FOLD}"] == "test").sum()),
        },
        "experimental_labels": {
            "source": scale["source"],
            "n_measured": scale["n"],
            "candidate_space": C.N_CANDIDATES,
            "coverage": scale["n"] / C.N_CANDIDATES,
            "activity_measured_min": scale["activity_measured_min"],
            "activity_measured_max": scale["activity_measured_max"],
            "expression_measured_min": scale["expression_measured_min"],
            "expression_measured_max": scale["expression_measured_max"],
            "normalisation": "(x - min) / (max - min + 1e-8), bounds computed "
                             "once over all measured variants and shared by "
                             "every method and population",
            "never_used_for": ["training", "reward computation",
                               "checkpoint selection", "hyperparameter choice"],
        },
        "fold_structure": {
            "split_counts": split_counts,
            "test_sets_partition_the_measured_set": True,
            "folds_holding_out_any_given_variant": 1,
            "consequence": "no measured variant has a fully out-of-sample "
                           "across-fold spread; the spread used as an "
                           "uncertainty signal is computed from 4 in-sample "
                           "folds and 1 out-of-sample fold",
        },
        "evaluation_populations": {
            C.P_HELD: {
                "definition": f"fold {C.REWARD_FOLD} test split",
                "n": int((labels[f"split_fold{C.REWARD_FOLD}"] == "test").sum()),
                "role": "primary; the only population unbiased for the reward",
            },
            C.P_MEASURED: {
                "definition": "all measured variants",
                "n": C.N_MEASURED,
                "role": "contrast only; the reward predictor saw 5109 of them",
            },
            "full_space": {
                "definition": "all 19L candidates",
                "n": C.N_CANDIDATES,
                "role": "predicted metrics are exact here; experimental "
                        "metrics are only bounded, because 529 candidates "
                        "have never been measured",
            },
        },
        "estimators": {
            "expected_max": "exact order statistic over the complete "
                            "enumerated candidate distribution: "
                            "E[max] = sum_k v_k (F_k^N - F_{k-1}^N) over "
                            "distinct values; not Monte Carlo",
            "conditioning": "the learned distribution restricted to the "
                            "evaluation population and renormalised; the "
                            "discarded mass is reported as mass_on_population",
            "uncertainty_signal": "population standard deviation of the five "
                                  "per-fold predictions",
            "lcb_selection": "rank by pred - kappa * penalty; controls are a "
                             "shuffled penalty (50 permutations), the "
                             "least-squares fit of the spread on the score, "
                             "and that fit's residual",
        },
        "arms": {
            "pretrained": "available",
            "mean_activity": "available (seeds 42/43/44)",
            "best_of_n": "available (seeds 42/43/44)",
            "uncertainty_best_of_n": "UNAVAILABLE -- no uncertainty-aware "
                                     "objective exists in objectives.py and "
                                     "no run was trained with one; this arm "
                                     "requires new evidence",
            "uniform_reference": "synthesised (uniform over the candidate "
                                 "space); a reference, not a method",
        },
        "runs": runs,
        "inputs_sha256": inputs,
        "outputs": outputs,
        "figures_sha256": figures,
        "scripts_sha256": scripts,
        "withheld": [
            "reward normalisation bounds and the raw MultiFit score range "
            "(collaborator predictor output; not needed, since every number "
            "here is in normalised units and the inputs are pinned by sha256)",
            "per-variant identities, sequences, predictor scores and measured "
            "labels",
            "model checkpoints",
        ],
        "caveats": [
            "predictor scores are not measurements; no biological claim is "
            "made anywhere in this directory",
            "the experimental metrics are conditional on a draw landing in "
            "the evaluation population, which carries roughly a fifth of each "
            "method's learned mass",
            "eta and the learning rate were selected on predictor metrics, a "
            "surrogate-selection bias shared by every arm in the table",
        ],
        "environment": {
            "python": sys.version.split()[0],
            "numpy": __import__("numpy").__version__,
            "pandas": pd.__version__,
            "scipy": __import__("scipy").__version__,
            "matplotlib": __import__("matplotlib").__version__,
            "platform": platform.platform(),
        },
        "reproduce": [
            "./env/bin/python results/uncertainty/scripts/audit.py",
            "./env/bin/python results/uncertainty/scripts/evaluate_d.py",
            "./env/bin/python results/uncertainty/scripts/calibration.py",
            "./env/bin/python results/uncertainty/scripts/figures_d.py",
            "./env/bin/python results/uncertainty/scripts/verify_d.py",
            "./env/bin/python results/uncertainty/scripts/provenance_d.py",
        ],
    }

    (C.OUT / "provenance.json").write_text(json.dumps(doc, indent=2))
    print(f"wrote provenance.json ({len(runs)} runs, {len(inputs)} inputs, "
          f"{len(outputs)} tables, {len(figures)} figure files)")


if __name__ == "__main__":
    main()
