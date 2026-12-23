#!/usr/bin/env python3
"""Phase 4 step 1: audit the six enzyme datasets.

Writes `results/cross_enzyme/dataset_summary.csv`.

Everything the collaborator's README asserts is re-derived from the files
rather than copied: variant counts, split sizes, missing-value counts and the
per-fold predictor accuracy.  Discrepancies are reported, not reconciled
silently.

The split is reproduced verbatim from both trainers (README "The exact data
split"):

    kfold = KFold(n_splits=5, shuffle=True, random_state=0)
    ... train/val via random_split(generator=torch.Generator().manual_seed(0))

`train_ratio = 0.8` and `k_folds = 5` come from `code/train_multi.yaml`.

Predictor accuracy is read from `training_logs/<T>/joint_fold_<f>_results.txt`
by selecting the epoch with the best MEAN validation Spearman across heads,
which is the selection rule the stage-2 trainer used, and then reporting that
epoch's TEST Spearman.  Picking the best test epoch instead would overstate
accuracy, so it is not done.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch.utils.data import random_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from targets import TARGETS  # noqa: E402

K_FOLDS = 5
TRAIN_RATIO = 0.8


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reproduce_splits(n: int) -> list[dict]:
    """The collaborator's exact 5-fold split, by index."""
    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=0)
    out = []
    for i, (train_idx, test_idx) in enumerate(kfold.split(range(n))):
        train_size = int(TRAIN_RATIO * len(train_idx))
        val_size = len(train_idx) - train_size
        tr, va = random_split(range(len(train_idx)), [train_size, val_size],
                              generator=torch.Generator().manual_seed(0))
        out.append({
            "fold": i,
            "train": sorted(train_idx[j] for j in tr.indices),
            "val": sorted(train_idx[j] for j in va.indices),
            "test": sorted(int(x) for x in test_idx),
        })
    return out


# One log line carries every head for one phase, e.g.
#   "Epoch 0: Spearman1 train: 0.99, Spearman2 train: 0.42, Spearman3 ..."
# so the epoch is matched once per line and the head/value pairs separately.
# (Requiring the "Epoch N:" prefix on each pair silently dropped every head
# after the first, which left heads B and C blank for all six targets.)
EPOCH_PREFIX_RE = re.compile(r"^Epoch (\d+):")
HEAD_RE = re.compile(r"(Spearman\d+) (train|validation|Test): ([-\d.eE+]+)")


def parse_log(path: Path) -> dict:
    """Per-epoch Spearman per head, split by phase."""
    rows: dict[int, dict[str, dict[str, float]]] = {}
    for line in path.read_text().splitlines():
        pre = EPOCH_PREFIX_RE.match(line.strip())
        if not pre:
            continue
        ep = int(pre[1])
        for head, phase, val in HEAD_RE.findall(line):
            rows.setdefault(ep, {}).setdefault(phase, {})[head] = float(val)
    return rows


def select_epoch(rows: dict) -> tuple[int, dict[str, float]]:
    """The stage-2 rule: best MEAN validation Spearman across heads."""
    best, best_ep = None, None
    for ep, phases in sorted(rows.items()):
        val = phases.get("validation")
        if not val:
            continue
        m = sum(val.values()) / len(val)
        if best is None or m > best:
            best, best_ep = m, ep
    if best_ep is None:
        return -1, {}
    return best_ep, rows[best_ep].get("Test", {})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs", nargs="+", required=True,
                    help="directories to search for <TARGET>.csv")
    ap.add_argument("--logs", default=None,
                    help="training_logs root for the five additional targets")
    ap.add_argument("--oxda-logs",
                    default="/work/zp70/multifit_extracted/"
                            "multifit_OXDA_RHOTO_for_fred/training_logs",
                    help="training_logs for the development target, which "
                         "shipped in a separate archive with a flat layout")
    ap.add_argument("--out", default="results/cross_enzyme/dataset_summary.csv")
    a = ap.parse_args()

    dirs = [Path(d) for d in a.data_dirs]
    rows, problems = [], []

    for t in TARGETS.values():
        src = next((d / t.csv for d in dirs if (d / t.csv).exists()), None)
        if src is None:
            problems.append(f"{t.name}: {t.csv} not found in any --data-dirs")
            continue
        df = pd.read_csv(src)
        n = len(df)

        missing_cols = [c for c in t.assays if c not in df.columns]
        if missing_cols:
            problems.append(f"{t.name}: assay columns absent: {missing_cols}")
            continue
        extra = [c for c in df.columns
                 if c.startswith("DMS_score_") and c not in t.assays]
        if extra:
            problems.append(f"{t.name}: UNREGISTERED assay columns {extra}")
        # head order must match column order, or the activity index is wrong
        order = [c for c in df.columns if c.startswith("DMS_score_")]
        if order != list(t.assays):
            problems.append(
                f"{t.name}: column order {order} != registry head order "
                f"{list(t.assays)} -- activity_index would be wrong")

        if n != t.n_variants:
            problems.append(
                f"{t.name}: README says {t.n_variants} variants, file has {n}")

        dup_all = int(df.duplicated().sum())
        dup_mut = int(df["mutant"].duplicated().sum())
        if dup_mut:
            problems.append(f"{t.name}: {dup_mut} duplicated mutant ids")

        # residues, from the wildtype length implied by mutated_sequence
        seq_lens = df["mutated_sequence"].str.len().unique()
        if len(seq_lens) != 1:
            problems.append(f"{t.name}: mutated_sequence lengths vary {seq_lens}")
        res = int(seq_lens[0])
        if res != t.residues:
            problems.append(
                f"{t.name}: README says {t.residues} residues, sequences are {res}")

        n_multi = int(df["mutant"].str.contains(":").sum())

        # Measurement coverage of the GENERATION space.  The generator may
        # emit any of the 19L single substitutions, but the DMS assay covers
        # only some of them, and at only some positions.  Rewards outside the
        # measured region are predictor extrapolation, which matters most for
        # SRC (246 of 536 positions measured).
        pos_measured = {int(m[1:-1]) for m in df["mutant"]
                        if re.fullmatch(r"[A-Z]\d+[A-Z]", str(m))}
        space_19L = 19 * res
        pct_positions = round(100.0 * len(pos_measured) / res, 2)
        pct_space = round(100.0 * n / space_19L, 2)

        splits = reproduce_splits(n)
        f0 = splits[0]
        # integrity: folds partition the data, no leakage within a fold
        all_test = sorted(i for s in splits for i in s["test"])
        if all_test != list(range(n)):
            problems.append(f"{t.name}: 5 test folds do not partition the data")
        for s in splits:
            if set(s["train"]) & set(s["test"]):
                problems.append(f"{t.name} fold {s['fold']}: train/test overlap")
            if set(s["train"]) & set(s["val"]):
                problems.append(f"{t.name} fold {s['fold']}: train/val overlap")
            if set(s["val"]) & set(s["test"]):
                problems.append(f"{t.name} fold {s['fold']}: val/test overlap")

        # predictor accuracy per head, per fold
        acc = {}
        # The development target was delivered as its own archive, with the
        # logs directly under training_logs/ rather than under a per-protein
        # folder.  Without this its accuracy column would read n/a and the
        # one target we can check hardest would be the one left unchecked.
        logdir = None
        if t.development and a.oxda_logs:
            logdir = Path(a.oxda_logs)
        elif a.logs:
            logdir = Path(a.logs) / t.name
        if logdir and logdir.exists():
            for f in range(K_FOLDS):
                lp = logdir / f"joint_fold_{f}_results.txt"
                if not lp.exists():
                    continue
                ep, test = select_epoch(parse_log(lp))
                acc[f] = {"selected_epoch": ep, "test": test}

        for k, assay in enumerate(t.assays):
            col = df[assay]
            nmiss = int(col.isna().sum())
            per_fold = {f: v["test"].get(f"Spearman{k+1}")
                        for f, v in acc.items()}
            vals = [v for v in per_fold.values() if v is not None]
            rows.append({
                "target": t.name,
                "enzyme": t.enzyme,
                "development_dataset": int(t.development),
                "n_assays": t.n_assays,
                "head": chr(65 + k),
                "head_index": k,
                "property": t.labels[k],
                "is_activity": int(k == t.activity_index),
                "assay_column": assay,
                "source": t.source,
                "score_direction": "higher is better",
                "score_units": "log-ratio vs wildtype; rank-meaningful within "
                               "this column of this protein only",
                "n_variants": n,
                "n_multi_mutants": n_multi,
                "n_missing": nmiss,
                "pct_missing": round(100.0 * nmiss / n, 4),
                "duplicate_rows": dup_all,
                "duplicate_mutants": dup_mut,
                "residues": res,
                "mutation_space_19L": space_19L,
                "positions_measured": len(pos_measured),
                "pct_positions_measured": pct_positions,
                "pct_mutation_space_measured": pct_space,
                "fold0_train": len(f0["train"]),
                "fold0_val": len(f0["val"]),
                "fold0_test": len(f0["test"]),
                "spearman_fold0": per_fold.get(0),
                "spearman_mean_folds": round(sum(vals) / len(vals), 4) if vals else None,
                "spearman_n_folds": len(vals),
                "selected_epoch_fold0": acc.get(0, {}).get("selected_epoch"),
                "data_sha256": sha256(src),
                "data_path": str(src),
                "notes": t.notes,
            })

    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for r in rows:
        sp = f"{r['spearman_fold0']:.4f}" if r["spearman_fold0"] is not None else "   n/a"
        print(f"{r['target']:12s} head {r['head']} {r['property']:18s} "
              f"n={r['n_variants']:5d} missing={r['n_missing']:4d} "
              f"fold0 rho={sp}"
              f"{'  <-- ACTIVITY' if r['is_activity'] else ''}")

    print(f"\nwrote {a.out}  ({len(rows)} rows)")
    print("\nDISCREPANCIES AND DATA-QUALITY FLAGS:" if problems
          else "\nNo discrepancies: every README claim re-derived from the files.")
    for p in problems:
        print(f"  ! {p}")
    (out.parent / "audit_problems.json").write_text(json.dumps(problems, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
