#!/usr/bin/env python
"""Precompute the single-mutant reward landscape with the frozen MultiFit predictor.

Generation is restricted to single substitutions, so the whole search space is
only 19L sequences.  We score them once here and the post-training loop just
reads a lookup table -- the predictor never runs during ESM2 training.

The predictor is invoked as a **subprocess** running the collaborator's own
`code/predict.py` in its own pinned environment (``transformers==4.42.4``;
`code/model.py` subclasses transformers' internal ESM classes, so the pin is
load-bearing).  Nothing in this repository imports MultiFit.

Outputs
-------
``data/predictions_fold<F>.csv``
    ``mutation,position,wt_aa,mut_aa,sequence,activity,expression,
    activity_normalized,expression_normalized``
``data/predictions_fold<F>.meta.json``
    Wild-type checksum, checkpoint, fold, score directions, fixed
    normalization bounds, counts, environment and preprocessing provenance.
``data/raw_predictor_output_fold<F>.csv``
    The predictor's own output, kept unmodified.
``data/measured_labels_fold<F>.csv``
    Held-out experimental labels and that fold's train/val/test membership,
    for predictor-generalization analysis.  **Not used during post-training.**

Example
-------
    python scripts/prepare_rewards.py \
        --predictor-dir /work/zp70/multifit_extracted/multifit_OXDA_RHOTO_for_fred \
        --fold 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rewards import CANONICAL_AA, RewardTable, load_wild_type, sha256_file, sha256_text  # noqa: E402


def enumerate_single_mutants(wild_type: str) -> pd.DataFrame:
    """All 19L single substitutions, as ProteinGym 1-based mutation strings."""
    rows = []
    for i, wt_aa in enumerate(wild_type):
        for mut_aa in CANONICAL_AA:
            if mut_aa == wt_aa:
                continue
            rows.append(
                {
                    "mutant": f"{wt_aa}{i + 1}{mut_aa}",
                    "position": i + 1,
                    "wt_aa": wt_aa,
                    "mut_aa": mut_aa,
                }
            )
    df = pd.DataFrame(rows)
    assert len(df) == 19 * len(wild_type), (len(df), 19 * len(wild_type))
    return df


def run(cmd: list[str], cwd: Path) -> str:
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    p = subprocess.run(
        [str(c) for c in cmd], cwd=str(cwd), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    print(p.stdout)
    if p.returncode != 0:
        raise SystemExit(f"command failed with exit code {p.returncode}")
    return p.stdout


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--predictor-dir", required=True,
                    help="unpacked multifit_OXDA_RHOTO_for_fred/ directory")
    ap.add_argument("--fold", type=int, default=0, choices=range(5),
                    help="predictor cross-validation fold to use as the reward")
    ap.add_argument("--predictor-python",
                    default=str(REPO / "env_multifit" / "bin" / "python"),
                    help="interpreter of the pinned MultiFit environment")
    ap.add_argument("--wild-type-fasta", default=str(REPO / "data" / "wild_type.fasta"))
    ap.add_argument("--out-dir", default=str(REPO / "data"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip-predict", action="store_true",
                    help="reuse an existing raw predictor output instead of re-scoring")
    args = ap.parse_args()

    pdir = Path(args.predictor_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fold = args.fold

    # ---------------------------------------------------------- wild type
    header, wild_type = load_wild_type(args.wild_type_fasta)
    L = len(wild_type)
    print(f"wild type: {L} residues, sha256={sha256_text(wild_type)}")

    # Cross-check against the predictor's own wild-type recovery.
    dms_csv = pdir / "data" / "OXDA_RHOTO.csv"
    dms = pd.read_csv(dms_csv)
    singles = dms[dms["mutant"].str.match(r"^[A-Z]\d+[A-Z]$")]
    row = singles.iloc[0]
    pos = int(row["mutant"][1:-1]) - 1
    recovered = list(row["mutated_sequence"])
    assert recovered[pos] == row["mutant"][-1]
    recovered[pos] = row["mutant"][0]
    recovered = "".join(recovered)
    if recovered != wild_type:
        raise SystemExit(
            "wild type in the FASTA disagrees with the one recovered from "
            f"{dms_csv}; refusing to guess the residue indexing."
        )
    print("wild type agrees with the predictor dataset's own recovery.")

    # ------------------------------------------------- enumerate + score
    mutants = enumerate_single_mutants(wild_type)
    mut_csv = out_dir / "all_single_mutants.csv"
    mutants[["mutant"]].to_csv(mut_csv, index=False)
    print(f"enumerated {len(mutants)} single mutants -> {mut_csv}")

    raw_csv = out_dir / f"raw_predictor_output_fold{fold}.csv"
    ckpt = pdir / "checkpoints" / f"fold_{fold}" / "seed_42" / "best_model.pth"
    if not ckpt.exists():
        raise SystemExit(f"missing checkpoint: {ckpt}")

    if not (args.skip_predict and raw_csv.exists()):
        run(
            [args.predictor_python, "code/predict.py",
             "--variants", mut_csv, "--fold", fold,
             "--device", args.device, "--batch-size", args.batch_size,
             "-o", raw_csv],
            cwd=pdir,
        )
    else:
        print(f"reusing existing {raw_csv}")

    raw = pd.read_csv(raw_csv)
    if not {"mutant", "activity", "expression"} <= set(raw.columns):
        raise SystemExit(f"unexpected predictor output columns: {list(raw.columns)}")

    # ------------------------------------------------------ build table
    df = mutants.merge(raw[["mutant", "activity", "expression"]], on="mutant", how="left")
    missing = df["activity"].isna() | df["expression"].isna()
    if missing.any():
        raise SystemExit(
            f"{int(missing.sum())} of {len(df)} mutations have no prediction, e.g. "
            f"{df.loc[missing, 'mutant'].head().tolist()}.  Resolve these rather "
            "than defaulting them to zero reward."
        )

    df["sequence"] = [
        wild_type[: r.position - 1] + r.mut_aa + wild_type[r.position :]
        for r in df.itertuples()
    ]
    # Every sequence must be exactly one substitution from wild type.
    for r in df.itertuples():
        if len(r.sequence) != L:
            raise SystemExit(f"{r.mutation if hasattr(r, 'mutation') else r.mutant}: length changed")
        diffs = [i for i in range(L) if r.sequence[i] != wild_type[i]]
        if diffs != [r.position - 1] or r.sequence[r.position - 1] != r.mut_aa:
            raise SystemExit(f"{r.mutant}: not exactly one substitution at the annotated position")

    df = df.rename(columns={"mutant": "mutation"})

    bounds = {
        "activity": (float(df["activity"].min()), float(df["activity"].max())),
        "expression": (float(df["expression"].min()), float(df["expression"].max())),
    }
    eps = 1e-8
    for col in ("activity", "expression"):
        lo, hi = bounds[col]
        df[f"{col}_normalized"] = (df[col] - lo) / (hi - lo + eps)

    cols = ["mutation", "position", "wt_aa", "mut_aa", "sequence",
            "activity", "expression", "activity_normalized", "expression_normalized"]
    pred_csv = out_dir / f"predictions_fold{fold}.csv"
    df[cols].to_csv(pred_csv, index=False)
    print(f"wrote {pred_csv} ({len(df)} rows)")

    # -------------------------------------------------------- validate
    # Re-load through the real RewardTable: this runs every coverage,
    # indexing, duplicate and finiteness check the training loop relies on.
    table = RewardTable(pred_csv, wild_type)
    print(f"RewardTable validated: {int(table.valid.sum())} / {19 * L} mutations, "
          f"bounds {table.bounds.to_dict()}")

    # ------------------------------------- held-out labels & fold splits
    split_dir = out_dir / f"splits_fold{fold}"
    run([args.predictor_python, "code/reproduce_split.py", "--dump", split_dir], cwd=pdir)
    membership = {}
    for name in ("train", "val", "test"):
        s = pd.read_csv(split_dir / f"fold_{fold}_{name}.csv")
        for m in s["mutant"]:
            membership[m] = name
    act_col = "DMS_score_OXDA_RHOTO_Vanella_2023_activity.csv"
    exp_col = "DMS_score_OXDA_RHOTO_Vanella_2023_expression.csv"
    measured = pd.DataFrame({
        "mutation": dms["mutant"],
        "activity_measured": dms[act_col],
        "expression_measured": dms[exp_col],
        f"fold{fold}_split": [membership.get(m, "unknown") for m in dms["mutant"]],
    })
    measured_csv = out_dir / f"measured_labels_fold{fold}.csv"
    measured.to_csv(measured_csv, index=False)
    n_in_space = int(measured["mutation"].isin(df["mutation"]).sum())
    print(f"wrote {measured_csv}: {len(measured)} measured variants, "
          f"{n_in_space} of them inside the 19L single-mutant space")

    # -------------------------------------------------------- metadata
    env_versions = subprocess.run(
        [args.predictor_python, "-c",
         "import sys,torch,transformers,numpy,pandas,scipy,sklearn;"
         "print(sys.version.split()[0],torch.__version__,transformers.__version__,"
         "numpy.__version__,pandas.__version__,scipy.__version__,sklearn.__version__)"],
        text=True, capture_output=True,
    ).stdout.split()
    keys = ["python", "torch", "transformers", "numpy", "pandas", "scipy", "scikit-learn"]
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target": "OXDA_RHOTO",
        "wild_type": wild_type,
        "wild_type_sha256": sha256_text(wild_type),
        "wild_type_length": L,
        "wild_type_fasta_header": header,
        "predictor": {
            "repository": "https://github.com/luo-group/MultiFit",
            "archive": "multifit_OXDA_RHOTO_for_fred.zip",
            "model": "MultiFit 2-head joint model (shared esm2_t33_650M_UR50D encoder, "
                     "frozen LM heads; head A = activity, head B = expression)",
            "backbone": "facebook/esm2_t33_650M_UR50D",
            "fold": fold,
            "checkpoint": str(ckpt),
            "checkpoint_sha256": sha256_file(ckpt),
            "entrypoint": "code/predict.py --variants <csv> --fold %d" % fold,
            "scoring": "masked-marginal log-ratio log P(mt | masked) - log P(wt | masked), "
                       "summed over mutated positions; relative score, no physical unit",
            "environment": dict(zip(keys, env_versions)),
            "device": args.device,
            "batch_size": args.batch_size,
            "split_recipe": "KFold(n_splits=5, shuffle=True, random_state=0) over the "
                            "6387 filtered variants, then random_split 0.8/0.2 with "
                            "torch.Generator().manual_seed(0); see code/reproduce_split.py",
        },
        "score_directions": {"activity": "maximize", "expression": "maximize"},
        "normalization": {
            "formula": "(score - score_min) / (score_max - score_min + 1e-8)",
            "eps": eps,
            "bounds_computed_from": "the full 19L prediction table (fixed; never per batch)",
            "activity_min": bounds["activity"][0], "activity_max": bounds["activity"][1],
            "expression_min": bounds["expression"][0], "expression_max": bounds["expression"][1],
        },
        "counts": {
            "n_scored": int(len(df)),
            "expected_19L": 19 * L,
            "n_missing_or_invalid": 0,
            "n_measured_variants": int(len(measured)),
            "n_measured_inside_mutation_space": n_in_space,
            "fold_split_sizes": {
                name: int((measured[f"fold{fold}_split"] == name).sum())
                for name in ("train", "val", "test", "unknown")
            },
        },
        "files": {
            "predictions_csv": str(pred_csv),
            "predictions_sha256": sha256_file(pred_csv),
            "raw_predictor_output": str(raw_csv),
            "raw_predictor_output_sha256": sha256_file(raw_csv),
            "measured_labels": str(measured_csv),
        },
        "host": {"node": platform.node(), "platform": platform.platform()},
    }
    meta_path = out_dir / f"predictions_fold{fold}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {meta_path}")

    # --------------------------------------------------- quick summary
    print("\nreward distribution (raw predictor scores over all 19L mutants)")
    print(df[["activity", "expression"]].describe().to_string())
    print("\nSpearman(activity, expression) over the mutation space: "
          f"{df[['activity', 'expression']].corr(method='spearman').iloc[0, 1]:.4f}")


if __name__ == "__main__":
    main()
