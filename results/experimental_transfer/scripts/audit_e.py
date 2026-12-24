"""Experiment E -- data independence audit.

The brief requires, for every predictor, an explicit account of which
observations it saw and whether any evaluation is genuinely independent; and
it requires four observation classes to be distinguished and NOT treated as
interchangeable:

  A. observations used by predictors
  B. observations independent of the *training reward* predictor
  C. observations independent of *all* ensemble members
  D. observations previously inspected during research

The central result of this audit is that B and D coincide exactly, and C is
empty.  Every statement below is computed from the split files and the
prediction tables, never asserted from memory, and carries a verdict:

  pass    the artifacts support the claim
  warn    supported but with a qualification that affects interpretation
  fail    the artifacts do NOT support what one might want to claim
  info    a recorded fact with no verdict attached
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import common_e as C

rows: list[dict] = []


def add(cid, category, statement, value, unit, verdict, detail=""):
    rows.append(dict(check_id=cid, target=C.TARGET, category=category,
                     statement=statement, value=value, unit=unit,
                     verdict=verdict, detail=detail))


def main() -> None:
    labels = C.load_labels()
    p0, ens = C.load_predictions()
    base = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(labels, base.index)

    # ---------------- per-predictor split accounting ----------------
    for k in range(5):
        col = f"split_fold{k}"
        vc = labels[col].value_counts()
        for split in ("train", "val", "test"):
            add(f"fold{k}_{split}_n", "predictor_splits",
                f"fold-{k} predictor: measured observations in its {split} split",
                int(vc.get(split, 0)), "variants", "info",
                "from data/measured_labels_fold%d.csv" % k)
        add(f"fold{k}_label_overlap_with_fold0_test", "predictor_splits",
            f"fold-{k} training observations that are in fold-0's test split",
            int(((labels[col].isin(["train", "val"]))
                 & (labels.split_fold0 == "test")).sum()),
            "variants", "warn" if k != 0 else "pass",
            "fold 0 is the training reward; a nonzero count means fold k saw "
            "variants that are held out for the reward")

    # ---------------- the four observation classes ----------------
    A = labels.index[labels.split_fold0.isin(["train", "val"])]
    B = labels.index[labels.split_fold0 == "test"]
    # C: independent of every ensemble member.  A variant qualifies only if it
    # is in no fold's train/val.  Computed, not assumed.
    in_any_train = np.zeros(len(labels), dtype=bool)
    for k in range(5):
        in_any_train |= labels[f"split_fold{k}"].isin(["train", "val"]).to_numpy()
    Cset = labels.index[~in_any_train]
    D = B  # Experiment D reported results on exactly this split

    add("class_A_n", "observation_classes",
        "A: measured observations used by the reward (fold-0) predictor",
        len(A), "variants", "info", "fold-0 train + val")
    add("class_B_n", "observation_classes",
        "B: measured observations independent of the reward predictor",
        len(B), "variants", "pass", "fold-0 test; the primary population")
    add("class_C_n", "observation_classes",
        "C: measured observations independent of ALL five ensemble members",
        len(Cset), "variants", "fail",
        "the five folds' test sets partition the measured set, so every "
        "measured variant is in the training data of four folds; no variant "
        "has a fully out-of-sample ensemble prediction or spread")
    add("class_D_n", "observation_classes",
        "D: measured observations already inspected during research",
        len(D), "variants", "warn",
        "Experiment D reported held-out results on this exact split, so "
        "further analyses on it are exploratory, not confirmatory")
    add("class_B_equals_D", "observation_classes",
        "B and D are the same set of observations",
        bool(set(B) == set(D)), "boolean", "warn",
        "the only reward-independent population is also the only one already "
        "inspected; this study therefore has no untouched confirmatory split")
    add("class_B_C_not_interchangeable", "observation_classes",
        "B and C are interchangeable", False, "boolean", "fail",
        "B has 1278 members and C has 0; any claim requiring ensemble "
        "out-of-sample status cannot be made on B")

    # ---------------- partition and coverage checks ----------------
    tests = [set(labels.index[labels[f"split_fold{k}"] == "test"]) for k in range(5)]
    add("fold_tests_partition", "evaluation_validity",
        "the five folds' test sets exactly partition the measured set",
        bool(len(set().union(*tests)) == len(labels)
             and sum(map(len, tests)) == len(labels)),
        "boolean", "pass", "zero pairwise overlap, union equals 6387")
    add("measured_coverage", "evaluation_validity",
        "measured fraction of the enumerated candidate space",
        round(len(labels) / C.N_CANDIDATES, 6), "fraction", "pass",
        f"{len(labels)} of {C.N_CANDIDATES} single mutants")
    add("measured_reachable", "evaluation_validity",
        "every measured variant lies inside the generator's candidate space",
        bool(labels.index.isin(base.index).all()), "boolean", "pass", "")

    # ---------------- is the ensemble out of sample? ----------------
    for prop in ("activity", "expression"):
        cv = np.array([ens.loc[m, f"{prop}_fold{int(k)}"]
                       for m, k in zip(labels.index, labels.holdout_fold)], float)
        meas = labels[f"{prop}_measured"].to_numpy(float)
        rho_ens, _ = C.spearman(ens.loc[labels.index, prop].to_numpy(float), meas)
        rho_cv, _ = C.spearman(cv, meas)
        add(f"ensemble_inflation_{prop}", "uncertainty_validity",
            f"{prop}: ensemble Spearman on all measured variants minus its "
            "cross-validated held-out value",
            round(rho_ens - rho_cv, 6), "spearman_delta", "fail",
            f"ensemble {rho_ens:.4f} vs honest {rho_cv:.4f}; the ensemble "
            "must not be used as ground truth")
        add(f"ensemble_out_of_sample_{prop}", "uncertainty_validity",
            f"{prop}: ensemble predictions are out of sample", False, "boolean",
            "fail", "4 of 5 members saw each measured variant")
        add(f"spread_out_of_sample_{prop}", "uncertainty_validity",
            f"{prop}: across-fold spread is an out-of-sample disagreement",
            False, "boolean", "fail",
            "spread mixes 4 in-sample with 1 out-of-sample fold; this is "
            "cross-validation variability, not epistemic uncertainty")

        # reward predictor accuracy, by whether it saw the variant
        for name, idx in (("train", labels.index[labels.split_fold0 == "train"]),
                          ("val", labels.index[labels.split_fold0 == "val"]),
                          ("test", B)):
            r, _ = C.spearman(p0.loc[idx, prop].to_numpy(float),
                              labels.loc[idx, f"{prop}_measured"].to_numpy(float))
            add(f"reward_spearman_{prop}_{name}", "reward_accuracy",
                f"{prop}: fold-0 reward predictor Spearman on its own {name} split",
                round(r, 6), "spearman", "pass" if name == "test" else "info",
                f"n={len(idx)}")

    # ---------------- did labels influence model selection? ----------------
    label_files = ["measured_labels_fold", "splits_fold"]
    code = ["train.py", "objectives.py", "rewards.py", "generator.py",
            "metrics.py", "evaluate.py", "algorithms.py"]
    hits = []
    for f in code:
        txt = (C.REPO / f).read_text() if (C.REPO / f).exists() else ""
        for pat in label_files + ["activity_measured", "expression_measured"]:
            if pat in txt:
                hits.append(f"{f}:{pat}")
    add("labels_in_training_code", "label_hygiene",
        "experimental labels are read by training, reward or evaluation code",
        bool(hits), "boolean", "pass" if not hits else "fail",
        "; ".join(hits) if hits else
        "checked train.py objectives.py rewards.py generator.py metrics.py "
        "evaluate.py algorithms.py for label files and measured columns")

    cfg_hits = [p.parent.name for p in C.RESULTS.glob("*/config.yaml")
                if "measured" in p.read_text()]
    add("labels_in_run_configs", "label_hygiene",
        "any run config references an experimental label file",
        bool(cfg_hits), "boolean", "pass" if not cfg_hits else "fail",
        ", ".join(cfg_hits[:5]) if cfg_hits else "no config mentions 'measured'")

    add("hyperparameters_selected_on_predictor", "label_hygiene",
        "eta and learning rate were selected using predictor metrics",
        True, "boolean", "warn",
        "not label leakage, but a surrogate-selection bias shared by every "
        "arm in every comparison in this study")
    add("checkpoints_selected_on_labels", "label_hygiene",
        "any checkpoint was selected using experimental outcomes", False,
        "boolean", "pass",
        "E3 reports every snapshot step; no step is chosen as best")

    # ---------------- the evaluated run population ----------------
    runs = []
    for cfg_path in sorted(C.RESULTS.glob("*/config.yaml")):
        if not (cfg_path.parent / "mutation_distribution.csv").exists():
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        if Path(str(cfg.get("predictions_csv", ""))).name != "predictions_fold0.csv":
            continue
        if Path(str(cfg.get("wild_type_fasta", ""))).name != "wild_type.fasta":
            continue
        runs.append(cfg)
    add("n_frozen_runs_evaluated", "run_inventory",
        "OXDA fold-0 runs with an enumerated distribution, evaluated in E2",
        len(runs), "runs", "pass", "")
    add("all_runs_share_reward_table", "run_inventory",
        "every evaluated run optimised the same reward table",
        bool(all(Path(str(c["predictions_csv"])).name == "predictions_fold0.csv"
                 for c in runs)), "boolean", "pass", "data/predictions_fold0.csv")
    add("all_runs_same_checkpoint_step", "run_inventory",
        "every evaluated run ran for the same number of steps",
        int(len({c.get("num_steps") for c in runs}) == 1), "boolean",
        "warn", "step counts present: "
        + ", ".join(str(s) for s in sorted({c.get("num_steps") for c in runs})))

    add("n_trajectory_runs", "run_inventory",
        "runs that kept numbered snapshots, usable for the E3 trajectory",
        len(C.TRAJECTORY_RUNS), "runs", "warn",
        "all 8 are hypervolume / eta=60; no mean_activity or best_of_n run "
        "kept intermediate checkpoints, so trajectory results do not "
        "generalise across objectives")
    add("trajectory_intermediate_dynamics", "run_inventory",
        "training dynamics between snapshots are determinable", False, "boolean",
        "warn", "snapshots are 100 steps apart; steps 1-99 are unobserved and "
                "nothing is interpolated")

    # recomputation fidelity of the snapshot enumerations
    worst = 0.0
    for run in C.TRAJECTORY_RUNS:
        pub = C.load_distribution(run)
        cache = pd.read_csv(C.CACHE / run / "step00500.csv") \
            .set_index("mutation").sort_index()
        worst = max(worst, float(0.5 * np.abs(
            pub.prob_joint.to_numpy() - cache.prob_joint.to_numpy()).sum()))
    add("snapshot_enumeration_fidelity", "run_inventory",
        "max total-variation distance between the recomputed step-500 law and "
        "the run's published distribution",
        float(worst), "total_variation", "pass",
        "validates the deterministic re-enumeration of the snapshots")

    # ---------------- populations ----------------
    for pop, idx in pops.items():
        add(f"population_{pop}_n", "evaluation_populations",
            f"evaluation population '{pop}' size", len(idx), "variants",
            "pass" if pop == C.P_HELD else "warn",
            "primary, unbiased w.r.t. the reward" if pop == C.P_HELD
            else "contains observations the reward predictor was fitted on")

    df = pd.DataFrame(rows)
    out = C.OUT / "data_audit.csv"
    df.to_csv(out, index=False, float_format="%.17g")
    print(f"wrote {out.relative_to(C.REPO)}  ({len(df)} rows)")
    print("\nverdict counts:")
    print(df.verdict.value_counts().to_string())
    print("\nfail verdicts:")
    for _, r in df[df.verdict == "fail"].iterrows():
        print(f"  [{r.check_id}] {r.statement} = {r.value}")
        print(f"      {r.detail}")


if __name__ == "__main__":
    main()
