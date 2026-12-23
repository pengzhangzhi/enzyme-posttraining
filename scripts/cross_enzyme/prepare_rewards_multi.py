#!/usr/bin/env python
"""Build a single-mutant reward table for any cross-enzyme target.

The multi-target counterpart of `scripts/prepare_rewards.py`, which is
hardcoded to OXDA_RHOTO (its DMS filename, its two assay columns, its archive
name).  The scoring contract is identical, so the output schema matches and
`rewards.RewardTable` loads either without special-casing:

    mutation,position,wt_aa,mut_aa,sequence,<prop1>,...,<propK>,
    <prop1>_normalized,...,<propK>_normalized

Differences forced by the additional targets:

* **K is 2 or 3**, not always 2 (SRC_HUMAN has three assays).
* **Head order varies.**  The property order here is the DMS_score_* column
  order, which is what the predictor's own `assay_columns()` uses, so column
  k of this table is head k of the model.  Which of them is *activity* comes
  from `targets.py`, never from position.
* **There is no wild-type FASTA.**  The wild type is recovered from the DMS
  file by un-applying each single mutation, and every single-mutant row must
  agree on the result or the script refuses to continue.

The predictor runs as a subprocess in the collaborator's pinned environment
(`transformers==4.42.4` is load-bearing: `code/model.py` subclasses internal
ESM classes).  Nothing here imports MultiFit.

Normalization uses fixed min-max bounds computed once over the complete 19L
table, never per batch -- the same convention as OXDA, so the two are
comparable in method even though scores are not comparable in value.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rewards import CANONICAL_AA, sha256_file, sha256_text  # noqa: E402
from targets import TARGETS  # noqa: E402

SINGLE_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def recover_wild_type(dms: pd.DataFrame, csv_name: str) -> str:
    """Un-apply every single mutation; all rows must agree.

    The collaborator's loader does this from one row.  Using every row costs
    nothing and turns a silent indexing error into a loud one.
    """
    wt: dict[int, str] = {}
    length = None
    for _, row in dms.iterrows():
        m = SINGLE_RE.match(str(row["mutant"]))
        if not m:
            continue
        seq = str(row["mutated_sequence"])
        if length is None:
            length = len(seq)
        elif len(seq) != length:
            raise SystemExit(
                f"{csv_name}: mutated_sequence lengths differ ({length} vs {len(seq)})")
        pos = int(m[2]) - 1
        if not 0 <= pos < len(seq):
            raise SystemExit(f"{csv_name}: mutation {row['mutant']} outside sequence")
        if seq[pos] != m[3]:
            raise SystemExit(
                f"{csv_name}: {row['mutant']} does not match the sequence at "
                f"position {m[2]} (found {seq[pos]}); refusing to guess indexing")
        prev = wt.get(pos)
        if prev is not None and prev != m[1]:
            raise SystemExit(
                f"{csv_name}: position {m[2]} has conflicting wildtype residues "
                f"{prev} and {m[1]}")
        wt[pos] = m[1]

    if length is None:
        raise SystemExit(f"{csv_name}: no single substitutions found")

    # positions never mutated are read off any mutated sequence
    any_seq = str(dms["mutated_sequence"].iloc[0])
    any_mut = SINGLE_RE.match(str(dms["mutant"].iloc[0]))
    seq = list(any_seq)
    if any_mut:
        seq[int(any_mut[2]) - 1] = any_mut[1]
    for pos, aa in wt.items():
        seq[pos] = aa
    out = "".join(seq)
    bad = sorted(set(out) - set(CANONICAL_AA))
    if bad:
        raise SystemExit(f"{csv_name}: non-canonical residues in wild type: {bad}")
    return out


def enumerate_single_mutants(wild_type: str) -> pd.DataFrame:
    rows = []
    for i, wt_aa in enumerate(wild_type):
        for mut_aa in CANONICAL_AA:
            if mut_aa == wt_aa:
                continue
            seq = wild_type[:i] + mut_aa + wild_type[i + 1:]
            rows.append({"mutant": f"{wt_aa}{i+1}{mut_aa}", "position": i + 1,
                         "wt_aa": wt_aa, "mut_aa": mut_aa, "sequence": seq})
    return pd.DataFrame(rows)


def run(cmd: list, cwd: Path) -> None:
    cmd = [str(c) for c in cmd]
    print("+ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=cwd, text=True)
    if p.returncode != 0:
        raise SystemExit(f"predictor failed with exit code {p.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=sorted(TARGETS))
    ap.add_argument("--predictor-dir", required=True,
                    help="directory holding code/, data/ and checkpoints/")
    ap.add_argument("--fold", type=int, default=0, choices=range(5))
    ap.add_argument("--predictor-python",
                    default=str(REPO / "env_multifit" / "bin" / "python"))
    ap.add_argument("--out-dir", default=str(REPO / "results" / "cross_enzyme" / "rewards"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip-predict", action="store_true",
                    help="reuse an existing raw predictor output")
    a = ap.parse_args()

    t = TARGETS[a.target]
    pdir = Path(a.predictor_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dms_csv = pdir / "data" / t.csv
    if not dms_csv.exists():
        raise SystemExit(f"missing DMS file: {dms_csv}")
    dms = pd.read_csv(dms_csv)

    cols = [c for c in dms.columns if c.startswith("DMS_score_")]
    if cols != list(t.assays):
        raise SystemExit(
            f"{a.target}: DMS column order {cols} does not match the registry "
            f"head order {list(t.assays)}; the activity head index would be wrong")

    wild_type = recover_wild_type(dms, t.csv)
    L = len(wild_type)
    print(f"{a.target}: wild type {L} residues sha256={sha256_text(wild_type)[:16]}")
    if L != t.residues:
        raise SystemExit(f"recovered {L} residues, registry says {t.residues}")

    mutants = enumerate_single_mutants(wild_type)
    expected = 19 * L
    if len(mutants) != expected:
        raise SystemExit(f"enumerated {len(mutants)} mutants, expected {expected}")
    mut_csv = out_dir / f"{a.target}_all_single_mutants.csv"
    mutants[["mutant"]].to_csv(mut_csv, index=False)
    print(f"enumerated {len(mutants)} single mutants -> {mut_csv.name}")

    ckpt = pdir / "checkpoints" / a.target / f"fold_{a.fold}" / "seed_42" / "best_model.pth"
    if not ckpt.exists():
        raise SystemExit(f"missing checkpoint: {ckpt}")

    raw_csv = out_dir / f"{a.target}_raw_predictor_output_fold{a.fold}.csv"
    if not (a.skip_predict and raw_csv.exists()):
        run([a.predictor_python, "code/predict.py",
             "--protein", a.target, "--variants", mut_csv, "--fold", a.fold,
             "--device", a.device, "--batch-size", a.batch_size, "-o", raw_csv],
            cwd=pdir)

    raw = pd.read_csv(raw_csv)
    # The predictor emits one score column per head, IN HEAD ORDER, named by
    # its own abbreviation of the assay column (it strips both the
    # "DMS_score_" prefix, the ".csv" suffix AND the protein prefix, e.g.
    # DMS_score_VKOR1_HUMAN_Chiasson_2020_activity.csv -> Chiasson_2020_activity).
    # Matching on a reconstructed name is brittle, so the columns are taken by
    # ORDER and the names are only cross-checked: each must be a substring of
    # the assay column it is claimed to correspond to.  That catches a
    # reordering without depending on the exact abbreviation rule.
    score_cols = [c for c in raw.columns if c != "mutant"]
    if len(score_cols) != t.n_assays:
        raise SystemExit(
            f"predictor returned columns {list(raw.columns)}; expected "
            f"{t.n_assays} score columns for {a.target}")
    for col, assay in zip(score_cols, t.assays):
        if col not in assay:
            raise SystemExit(
                f"{a.target}: predictor column {col!r} is not part of the "
                f"registry assay {assay!r}; head order may have changed")

    table = mutants.merge(raw[["mutant"] + score_cols], on="mutant", how="left")
    # a missing prediction is an error, never a zero reward
    nmiss = int(table[score_cols].isna().any(axis=1).sum())
    if nmiss:
        raise SystemExit(
            f"{nmiss} mutants have no prediction; refusing to treat a missing "
            "prediction as a zero reward. Re-run the predictor for them.")

    rename = {sc: lab for sc, lab in zip(score_cols, t.labels)}
    table = table.rename(columns=rename)
    bounds = {}
    for lab in t.labels:
        lo, hi = float(table[lab].min()), float(table[lab].max())
        bounds[f"{lab}_min"], bounds[f"{lab}_max"] = lo, hi
        table[f"{lab}_normalized"] = (table[lab] - lo) / (hi - lo + 1e-8)

    table = table.rename(columns={"mutant": "mutation"})
    ordered = (["mutation", "position", "wt_aa", "mut_aa", "sequence"]
               + list(t.labels) + [f"{l}_normalized" for l in t.labels])
    table = table[ordered]
    pred_csv = out_dir / f"{a.target}_predictions_fold{a.fold}.csv"
    table.to_csv(pred_csv, index=False)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target": a.target,
        "enzyme": t.enzyme,
        "wild_type_sha256": sha256_text(wild_type),
        "wild_type_length": L,
        "properties": list(t.labels),
        "assay_columns_in_head_order": list(t.assays),
        "activity_property": t.labels[t.activity_index],
        "activity_head": chr(65 + t.activity_index),
        "secondary_property": (t.labels[t.secondary_index]
                               if t.secondary_index is not None else None),
        "score_directions": {l: "maximize" for l in t.labels},
        "normalization": {
            "formula": "(score - score_min) / (score_max - score_min + 1e-8)",
            "eps": 1e-08,
            "bounds_computed_from": "the full 19L prediction table (fixed; never per batch)",
            **bounds,
        },
        "predictor": {
            "repository": "https://github.com/luo-group/MultiFit",
            "model": f"MultiFit {t.n_assays}-head joint model "
                     "(shared esm2_t33_650M_UR50D encoder, frozen LM heads)",
            "backbone": "facebook/esm2_t33_650M_UR50D",
            "fold": a.fold,
            "checkpoint": str(ckpt),
            "checkpoint_sha256": sha256_file(ckpt),
            "entrypoint": f"code/predict.py --protein {a.target} --variants <csv> --fold {a.fold}",
            "scoring": "masked-marginal log-ratio log P(mt | masked) - log P(wt | masked), "
                       "summed over mutated positions; relative score, no physical unit",
            "device": a.device,
            "batch_size": a.batch_size,
        },
        "counts": {
            "n_scored": int(len(table)),
            "expected_19L": expected,
            "n_missing_or_invalid": nmiss,
            "n_measured_variants": int(len(dms)),
        },
        "files": {
            "predictions_csv": str(pred_csv),
            "predictions_sha256": sha256_file(pred_csv),
            "raw_predictor_output": str(raw_csv),
            "raw_predictor_output_sha256": sha256_file(raw_csv),
            "dms_csv": str(dms_csv),
            "dms_sha256": sha256_file(dms_csv),
        },
        "host": {"node": platform.node(), "platform": platform.platform()},
    }
    meta_path = out_dir / f"{a.target}_predictions_fold{a.fold}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"wrote {pred_csv.name} ({len(table)} rows) and {meta_path.name}")
    for lab in t.labels:
        print(f"  {lab:20s} range [{bounds[f'{lab}_min']:.4f}, {bounds[f'{lab}_max']:.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
