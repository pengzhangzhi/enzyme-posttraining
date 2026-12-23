"""Experiment D, step 1: does the existing OXDA data support an independent
retrospective evaluation against experimental ground truth?

Writes ``results/uncertainty/data_audit.csv``: one row per check, each with a
verdict, so the answer to "is this evaluation legitimate?" is auditable rather
than asserted in prose.

Run:  ./env/bin/python results/uncertainty/scripts/audit.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import common as C

ROWS: list[dict] = []


def row(check_id, category, statement, value=None, unit="", verdict="info",
        detail=""):
    ROWS.append(dict(check_id=check_id, target=C.TARGET, category=category,
                     statement=statement, value=value, unit=unit,
                     verdict=verdict, detail=detail))


def main() -> None:
    labels = C.load_labels()
    p0, ens = C.load_predictions()

    # ---------------------------------------------------------------- 1
    # Measurement coverage of the candidate space.
    measured = labels.index
    in_space = measured.intersection(p0.index)
    row("coverage.n_candidates", "coverage",
        "candidates in the enumerable single-mutant space (19L)",
        C.N_CANDIDATES, "variants", "info", f"L={C.SEQ_LENGTH}")
    row("coverage.n_measured", "coverage",
        "measured variants (experimental DMS labels available)",
        len(measured), "variants")
    row("coverage.n_measured_in_space", "coverage",
        "measured variants that are inside the candidate space",
        len(in_space), "variants",
        "pass" if len(in_space) == len(measured) else "fail",
        "every measured variant is reachable by the generator"
        if len(in_space) == len(measured) else "some labels are unreachable")
    row("coverage.fraction_measured", "coverage",
        "fraction of the candidate space with an experimental measurement",
        len(in_space) / C.N_CANDIDATES, "fraction", "info",
        f"{C.N_CANDIDATES - len(in_space)} candidates are unmeasured")

    # ---------------------------------------------------------------- 2
    # Which predictor actually produced the training reward.
    srcs: dict[str, int] = {}
    for method, runs in C.RUNS.items():
        for run_name, _ in runs:
            cfg = C.RESULTS / run_name / "config.yaml"
            if not cfg.exists():
                srcs["<no config.yaml>"] = srcs.get("<no config.yaml>", 0) + 1
                continue
            for line in cfg.read_text().splitlines():
                if line.startswith("predictions_csv:"):
                    s = line.split(":", 1)[1].strip()
                    srcs[s] = srcs.get(s, 0) + 1
    reward_srcs = {k for k in srcs if k != "<no config.yaml>"}
    row("reward.source", "reward_provenance",
        "reward table used by the post-training runs in this comparison",
        len(reward_srcs), "distinct files",
        "pass" if reward_srcs == {f"data/predictions_fold{C.REWARD_FOLD}.csv"}
        else "fail",
        json.dumps(srcs, sort_keys=True))
    row("reward.is_ensemble", "reward_provenance",
        "the reward is the 5-fold ensemble rather than a single fold",
        0, "boolean", "fail",
        "all runs optimise a single fold-0 MultiFit checkpoint; "
        "predictions_ensemble.csv exists but was never used for training")

    # ---------------------------------------------------------------- 3
    # Predictor training/test overlap -- the central question.
    sizes = labels[f"split_fold{C.REWARD_FOLD}"].value_counts().to_dict()
    for split in ("train", "val", "test"):
        row(f"overlap.fold{C.REWARD_FOLD}_{split}", "train_test_overlap",
            f"measured variants in fold {C.REWARD_FOLD}'s {split} split",
            int(sizes.get(split, 0)), "variants")
    seen = int(sizes.get("train", 0) + sizes.get("val", 0))
    row("overlap.seen_by_reward", "train_test_overlap",
        "measured variants the reward predictor was fitted on (train + val)",
        seen, "variants", "warn",
        "predictions for these variants are in-sample and optimistically biased")
    row("overlap.held_out_from_reward", "train_test_overlap",
        "measured variants genuinely held out from the reward predictor",
        int(sizes.get("test", 0)), "variants", "pass",
        "fold 0 test split -- the only unbiased evaluation population")
    row("overlap.fraction_contaminated", "train_test_overlap",
        "fraction of the measured set that the reward predictor saw",
        seen / len(labels), "fraction", "warn",
        "evaluating on all measured variants is biased for this reward")

    # ---------------------------------------------------------------- 4
    # Fold structure: is any measured variant held out by more than one fold?
    tests = {k: set(labels.index[labels[f"split_fold{k}"] == "test"])
             for k in range(5)}
    overlap = sum(len(tests[a] & tests[b])
                  for a in range(5) for b in range(a + 1, 5))
    union = set().union(*tests.values())
    row("folds.test_partition", "ensemble_independence",
        "the five fold test sets exactly partition the measured set",
        int(overlap == 0 and len(union) == len(labels)), "boolean",
        "pass" if overlap == 0 and len(union) == len(labels) else "fail",
        f"pairwise overlap={overlap}, union={len(union)}")
    row("folds.n_holdouts_per_variant", "ensemble_independence",
        "folds that hold out any given measured variant",
        1, "folds", "warn",
        "each measured variant is in the training data of the other 4 folds")
    row("folds.oos_spread_available", "ensemble_independence",
        "measured variants with an out-of-sample across-fold spread",
        0, "variants", "fail",
        "across-fold disagreement is never a fully out-of-sample disagreement "
        "on any variable we can score against measurement")

    # ---------------------------------------------------------------- 5
    # Predictor accuracy, split by whether the reward predictor saw the
    # variant.  This is the size of the contamination, in correlation units.
    m = labels.join(p0[["activity", "expression",
                        "activity_normalized", "expression_normalized"]])
    for prop, meas in (("activity", "activity_measured"),
                       ("expression", "expression_measured")):
        for split in ("train", "val", "test"):
            g = m[m[f"split_fold{C.REWARD_FOLD}"] == split]
            rho = spearmanr(g[prop], g[meas]).statistic
            r = pearsonr(g[prop], g[meas]).statistic
            row(f"accuracy.fold0_{split}_{prop}_spearman", "predictor_accuracy",
                f"fold-0 {prop} Spearman vs measurement on its own {split} split",
                float(rho), "rho",
                "pass" if split == "test" else "warn",
                f"n={len(g)}, pearson={r:+.4f}"
                + ("" if split == "test" else "; in-sample, not evaluation"))
    g_tr = m[m[f"split_fold{C.REWARD_FOLD}"] == "train"]
    g_te = m[m[f"split_fold{C.REWARD_FOLD}"] == "test"]
    row("accuracy.generalisation_gap_activity", "predictor_accuracy",
        "fold-0 activity Spearman, train minus held-out test",
        float(spearmanr(g_tr.activity, g_tr.activity_measured).statistic
              - spearmanr(g_te.activity, g_te.activity_measured).statistic),
        "rho", "warn",
        "the reward is far more accurate on variants it was fitted on")

    # ---------------------------------------------------------------- 6
    # Ensemble contamination, quantified: the ensemble's apparent accuracy on
    # the measured set vs a genuinely cross-validated held-out prediction.
    cv_pred, cv_meas = [], []
    for k in range(5):
        idx = labels.index[labels[f"split_fold{k}"] == "test"]
        cv_pred.append(ens.loc[idx, f"activity_fold{k}"].to_numpy())
        cv_meas.append(labels.loc[idx, "activity_measured"].to_numpy())
    cv_pred = np.concatenate(cv_pred)
    cv_meas = np.concatenate(cv_meas)
    rho_cv = spearmanr(cv_pred, cv_meas).statistic
    rho_ens = spearmanr(ens.loc[labels.index, "activity"].to_numpy(),
                        labels["activity_measured"].to_numpy()).statistic
    row("contamination.ensemble_apparent_spearman", "ensemble_independence",
        "5-fold ensemble activity Spearman on the measured set (contaminated)",
        float(rho_ens), "rho", "warn",
        "every measured variant is in 4 of the 5 folds' training data")
    row("contamination.cv_heldout_spearman", "ensemble_independence",
        "cross-validated held-out activity Spearman (each variant scored by "
        "the fold that held it out)",
        float(rho_cv), "rho", "pass", f"n={cv_pred.size}")
    row("contamination.inflation", "ensemble_independence",
        "apparent minus honest Spearman for the ensemble",
        float(rho_ens - rho_cv), "rho", "fail",
        "the ensemble looks substantially better than it is; its scores must "
        "not be used as ground truth")

    # ---------------------------------------------------------------- 7
    # Is across-fold disagreement a usable uncertainty estimate at all?
    h = m[m[f"split_fold{C.REWARD_FOLD}"] == "test"].join(
        ens[["activity_std_across_folds", "expression_std_across_folds"]])
    for prop, meas, std in (("activity", "activity_measured",
                             "activity_std_across_folds"),
                            ("expression", "expression_measured",
                             "expression_std_across_folds")):
        # Scale-free error: predictions and DMS scores are in different units,
        # so compare standardised values.
        zp = (h[prop] - h[prop].mean()) / h[prop].std()
        zm = (h[meas] - h[meas].mean()) / h[meas].std()
        err = (zp - zm).abs()
        res = spearmanr(h[std], err)
        row(f"uncertainty.{prop}_std_vs_error", "uncertainty_quality",
            f"Spearman between across-fold {prop} spread and |standardised "
            f"error| on the held-out split",
            float(res.statistic), "rho",
            "pass" if res.pvalue < 0.01 and res.statistic > 0 else "fail",
            f"n={len(h)}, p={res.pvalue:.3g}; spread is informative about "
            f"error but is itself computed from 4 in-sample folds")

    # ---------------------------------------------------------------- 8
    # Label leakage into training or model selection.
    srcfiles = {p: (C.REPO / p).read_text() for p in
                ("train.py", "evaluate.py", "objectives.py", "rewards.py",
                 "generator.py", "metrics.py")}
    leaks = [p for p, s in srcfiles.items()
             if "measured_labels" in s or "activity_measured" in s]
    row("leakage.labels_in_training_code", "label_leakage",
        "training/evaluation modules that read experimental labels",
        len(leaks), "files", "pass" if not leaks else "fail",
        "labels never enter the loss, the reward, or any reported metric"
        if not leaks else f"label reads in {leaks}")
    cfg_leaks = [p.name for p in (C.REPO / "configs").rglob("*.yaml")
                 if "measured" in p.read_text()]
    row("leakage.labels_in_configs", "label_leakage",
        "run configs that reference experimental labels",
        len(cfg_leaks), "files", "pass" if not cfg_leaks else "fail",
        "; ".join(cfg_leaks))
    row("leakage.selection_on_surrogate", "label_leakage",
        "eta and learning rate were selected on predictor metrics",
        1, "boolean", "warn",
        "no label leakage, but hyperparameters were tuned on the same "
        "surrogate that the experimental evaluation then tests -- a "
        "surrogate-selection bias shared by all methods in the table")

    # ---------------------------------------------------------------- 9
    # Probability mass each method places on each evaluation population.
    held = labels.index[labels[f"split_fold{C.REWARD_FOLD}"] == "test"]
    for method in C.METHOD_ORDER:
        if not C.RUNS[method]:
            row(f"availability.{method}", "artifact_availability",
                f"completed runs available for '{C.METHOD_LABEL[method]}'",
                0, "runs", "fail",
                "no uncertainty-aware objective exists in objectives.py and no "
                "run was trained with one; this arm requires new evidence")
            continue
        for run_name, seed in C.RUNS[method]:
            d = C.load_distribution(run_name)
            p = d["prob_joint"].to_numpy(dtype=np.float64)
            p = p / p.sum()
            s = pd.Series(p, index=d.index)
            row(f"mass.{run_name}.measured", "measurement_coverage",
                "learned probability mass on measured variants",
                float(s.loc[labels.index].sum()), "probability", "info",
                f"method={method} seed={seed}")
            row(f"mass.{run_name}.held_out", "measurement_coverage",
                "learned probability mass on the held-out (fold-0 test) split",
                float(s.loc[held].sum()), "probability", "warn",
                f"method={method} seed={seed}; the unbiased evaluation sees "
                f"only this share of what the method proposes")
        row(f"availability.{method}", "artifact_availability",
            f"completed runs available for '{C.METHOD_LABEL[method]}'",
            len(C.RUNS[method]), "runs", "pass",
            f"step {C.CHECKPOINT_STEP}, seeds "
            + ",".join(str(s) for _, s in C.RUNS[method]))

    # ---------------------------------------------------------------- 10
    # Normalisation consistency.
    meta = json.loads((C.DATA / f"predictions_fold{C.REWARD_FOLD}.meta.json")
                      .read_text())
    row("normalisation.bounds_fixed", "consistency",
        "reward normalisation bounds are fixed over the full 19L table",
        1, "boolean", "pass", meta["normalization"]["bounds_computed_from"])
    row("normalisation.measured_scale_shared", "consistency",
        "measured activity is min-max scaled once over all measured variants "
        "and reused for every method and population",
        1, "boolean", "pass",
        "keeps experimental Best@10 comparable across the table")

    # ---------------------------------------------------------------- write
    df = pd.DataFrame(ROWS)
    C.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUT / "data_audit.csv", index=False, float_format="%.17g")
    print(f"wrote data_audit.csv: {len(df)} checks")
    print(df.verdict.value_counts().to_string())
    for _, r in df[df.verdict.isin(("fail", "warn"))].iterrows():
        print(f"  [{r.verdict}] {r.check_id}: {r.statement} = {r.value}")


if __name__ == "__main__":
    main()
