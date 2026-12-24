#!/usr/bin/env python3
"""Phase 6 provenance: a sha256 and byte size for every reported artifact.

Also records the protocol constants a reader needs in order to tell whether
two numbers are comparable, and the caveats that bound every number in the
benchmark.  Run last.

    ./env/bin/python scripts/benchmark/provenance.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "benchmark"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(REPO), *args],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def main() -> None:
    files = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "provenance.json":
            files[str(p.relative_to(OUT))] = {
                "sha256": sha256(p), "bytes": p.stat().st_size}

    rec = {
        "phase": 6,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "code_version": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "protocol": {
            "enzyme": {
                "targets": ["OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
                            "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN"],
                "development_target": "OXDA_RHOTO",
                "evaluation_seeds": [42, 43, 44],
                "tuning_seeds": [900, 901],
                "steps": 500,
                "batch_size": 256,
                "reward_evaluations_per_run": 500 * 256,
                "screening_budget_N": 10,
                "metrics": "closed form from the enumerated 19L single-mutant law",
                "replicate_unit": "the enzyme; seeds within a target are not "
                                  "independent replicates",
                "predictor_fold": 0,
            },
            "algorithms": {
                "affine_rwr": "w = 1 + eta * minmax_norm(g), weights detached",
                "rejection": "plain CE on the top top_q fraction by g",
                "reinforce": "(g - mean g) * nll, optionally std-normalised",
                "grpo": "std-normalised advantage, clipped ratio, n_inner "
                        "gradient steps per rollout (n_inner > 1 is what makes "
                        "the clip active at all)",
                "dpo": "DPO-style: random disjoint pairing of the on-policy "
                       "batch, winner = higher g, frozen pretrained reference. "
                       "NOT a reproduction of ProteinDPO -- see "
                       "proteindpo_comparison.md",
            },
        },
        "caveats": [
            "Every enzyme number is in predictor units.  A higher predictor "
            "reward does not establish higher true biological fitness.",
            "The GRPO (matched gradient steps) row is not a sixth algorithm.  "
            "At n_inner = 1 the importance ratio is exactly 1 and the clipped "
            "objective reduces to std-normalised-advantage REINFORCE; the "
            "measured clip fraction is exactly 0.0 in all 72 such runs.  It is "
            "a compute-budget control on GRPO and is excluded from the "
            "objective-by-algorithm factorial for that reason.",
            "Under mean activity and under scalarization the independent "
            "tunings of REINFORCE and GRPO (n_inner = 1) selected the same "
            "loss at the same learning rate, so those two table rows are "
            "duplicate configurations differing only in RNG stream.  Their "
            "measured difference is reported in consistency_check.csv as a "
            "bound on run-to-run noise and must not be read as evidence from "
            "two methods.",
            "DPO's implicit reward ranks a pair correctly 55.4% of the time.  "
            "The objective consumes only the sign of each reward gap, so on a "
            "landscape of near-ties it discards most of the signal the other "
            "arms use.  Its row is a statement about that objective under this "
            "benchmark, not about the published ProteinDPO model, whose "
            "checkpoint we do not run.",
            "The synthetic controlled benchmark of brief section 5 was dropped "
            "at the user's direction, so the objective-versus-algorithm "
            "question is answered only on six enzymes with predictor-derived "
            "rewards and not under a landscape with known ground truth.",
            "Hyperparameters for every arm were selected on OXDA_RHOTO, the "
            "development target.  Aggregates are reported with and without it.",
            "affine_rwr's eta was additionally selected in Phase 2 over a "
            "six-point grid, so its total historical tuning budget is the "
            "largest of any arm.",
            "The reward budget is matched exactly across arms; the gradient "
            "budget is not and cannot be.  See computational_cost.csv.",
            "Wall clock mixes A100-80GB and H200 nodes and a per-target "
            "micro-batch, so it is comparable only within a target.",
            "DPO sees only the sign of a within-pair reward difference, never "
            "its magnitude.  That is a difference in supervision, not only in "
            "optimiser.",
            "A non-significant difference is reported as inconclusive, never "
            "as equivalence.",
            "Cells with no completed run print `--`.  Nothing is imputed; the "
            "reason is in missing_experiments.csv.",
        ],
        "files": files,
    }
    (OUT / "provenance.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"wrote {OUT/'provenance.json'} ({len(files)} files)")


if __name__ == "__main__":
    main()
