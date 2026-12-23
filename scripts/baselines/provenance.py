#!/usr/bin/env python3
"""Phase 5 section 10: provenance for every Phase 5 artifact.

Records the git commit, the environment, the input files each table was built
from with their sha256, and the protocol constants, so any number in
BASELINES.md can be traced to the bytes it came from.

    ./env/bin/python scripts/baselines/provenance.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "baselines" / "provenance.json"


def sh(*args: str) -> str:
    try:
        return subprocess.run(args, cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception as exc:                       # pragma: no cover
        return f"<unavailable: {exc}>"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    base = REPO / "results" / "baselines"
    artifacts = {}
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.name != "provenance.json":
            artifacts[str(p.relative_to(REPO))] = {
                "sha256": sha256(p), "bytes": p.stat().st_size}

    import torch
    prov = {
        "phase": "5 -- comprehensive baseline comparisons",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": sh("git", "rev-parse", "HEAD"),
        "git_describe": sh("git", "describe", "--always", "--dirty"),
        "git_status_clean": sh("git", "status", "--porcelain") == "",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "scripts": {
            "audit": "scripts/baselines/audit_baselines.py",
            "literature": "scripts/baselines/literature_comparison.py",
            "equivalences": "scripts/baselines/verify_equivalences.py",
            "retrospective_eval": "scripts/baselines/retro_cross_enzyme.py",
            "cross_enzyme_tables": "scripts/baselines/cross_enzyme_tables.py",
            "benchmark": "scripts/baselines/categorical_benchmark.py",
            "optimizers": "scripts/baselines/optimizers.py",
            "tuning": "scripts/baselines/tune_arms.py",
            "grid": "scripts/baselines/run_benchmark.py",
            "analysis": "scripts/baselines/analyze_benchmark.py",
            "figures": "scripts/baselines/plot_baselines.py",
            "tests": "tests/test_baselines.py",
        },
        "controlled_benchmark_protocol": {
            "policy": "tabular softmax over K outcomes",
            "K": 256, "steps": 400, "optimizer": "Adam", "lr": 0.01,
            "batch_size": 256,
            "landscapes": ["dense", "sparse", "heavy_tail", "correlated",
                           "conflicting", "multimodal"],
            "landscape_seeds_reported": [0, 1, 2],
            "landscape_seeds_tuning": [900, 901],
            "training_seeds": [0, 1, 2],
            "replicates_per_cell": 9,
            "pairing": "arms paired by (landscape_seed, training_seed)",
            "N": 10, "M": 32, "n_alpha": 16,
            "exactness": ("objective value, its gradient, KL and entropy are "
                          "closed-form; no Monte Carlo enters any reported "
                          "benchmark number"),
        },
        "retrospective_protocol": {
            "evaluator": "scripts/cross_enzyme/crosseval.py (unchanged from Phase 4)",
            "screening_budget_N": 10,
            "metrics": ["expected_max_activity_N10 (exact)",
                        "expected_hypervolume_N10 (exact)"],
            "training_budget": "500 steps, batch 256, for every trained arm",
            "excluded": ("results/bon_eta100 and results/hv_eta60 (seed 42) "
                         "were resumed to 2,000 steps; their exported "
                         "distributions are not budget-matched and are "
                         "excluded -- see retro_excluded.json"),
            "uniform_reference": "analytic, p_i = 1/|M| over the 19L space",
            "no_new_training": ("section 7 evaluates saved distributions only; "
                                "no biological generator was retrained"),
        },
        "caveats": [
            "All enzyme numbers are in predictor units. A predictor gain is "
            "not a demonstrated biological gain.",
            "Held-out experimental measurements were not used for training or "
            "for any model selection in Phase 5.",
            "eta for the five evaluation targets was transferred from the "
            "development target and never retuned, so cross-enzyme margins "
            "are lower bounds.",
            "The preference-averaged objective was only ever trained on the "
            "development target; its cross-target cells are empty, not "
            "imputed.",
            "Controlled-benchmark results are about optimizers on a tabular "
            "categorical policy and do not transfer automatically to a "
            "365-position protein generator.",
        ],
        "artifacts": artifacts,
    }
    OUT.write_text(json.dumps(prov, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(REPO)}  ({len(artifacts)} artifacts)")


if __name__ == "__main__":
    main()
