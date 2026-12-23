"""Write `results/distribution_analysis/provenance.json`.

Records exactly which artifacts every number came from, so the tables can be
audited without the run directories.

Deliberately **excluded**, because they are the collaborator's unpublished
predictor output and are not needed to reconstruct any figure (the whole
analysis is in normalised units): the raw min-max normalisation bounds, the
raw per-property score thresholds, and anything per-variant.  The reward
table's sha256 is recorded instead, which pins the table without disclosing it.

Usage:  ./env/bin/python results/distribution_analysis/scripts/provenance.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import runs as R  # noqa: E402

OUT = Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(R.REPO), *args],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception as exc:                       # pragma: no cover
        return f"<unavailable: {exc}>"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    flags = json.loads((OUT / "_flags.json").read_text())

    runs_block = []
    for target, method, seed, run_name, step in R.iter_runs(include_extra_seeds=True):
        rd = R.RESULTS / run_name
        meta = json.loads((rd / "run_metadata.json").read_text()) \
            if (rd / "run_metadata.json").exists() else {}
        cfg = meta.get("config", {})
        rt = meta.get("reward_table", {})
        env = meta.get("environment", {})
        runs_block.append({
            "target": target,
            "method": method,
            "seed": seed,
            "run_name": run_name,
            "checkpoint_step": step,
            "matched_set": seed in R.MATCHED_SEEDS,
            "objective": cfg.get("objective"),
            "eta": cfg.get("eta"),
            "num_steps": cfg.get("num_steps"),
            "batch_size": cfg.get("batch_size"),
            "micro_batch_size": cfg.get("micro_batch_size"),
            "learning_rate": cfg.get("learning_rate"),
            "N": cfg.get("N"),
            "M": cfg.get("M"),
            "model_name": cfg.get("model_name"),
            "properties": cfg.get("properties"),
            "predictor_fold": cfg.get("predictor_fold"),
            "reward_table_sha256": rt.get("table_sha256"),
            "wild_type_sha256": rt.get("wild_type_sha256"),
            "wild_type_length": rt.get("wild_type_length"),
            "n_mutations": rt.get("n_mutations"),
            "training_code_version": env.get("code_version"),
            "training_gpu": env.get("gpu"),
            "source_artifact": f"results/{run_name}/mutation_distribution.csv",
            "source_artifact_sha256": sha256(rd / "mutation_distribution.csv"),
        })

    tables = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
              for p in sorted((OUT / "tables").glob("*.csv"))}
    figures = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
               for p in sorted((OUT / "figures").glob("*"))}
    scripts = {p.name: {"sha256": sha256(p)}
               for p in sorted((OUT / "scripts").glob("*.py"))}

    import numpy
    import pandas
    import torch

    doc = {
        "analysis": "distribution_analysis",
        "question": "How do discovery objectives shape the learned distribution?",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {
            "remote": git("remote", "get-url", "origin"),
            "commit": git("rev-parse", "HEAD"),
            "commit_subject": git("log", "-1", "--pretty=%s"),
            "dirty": bool(git("status", "--porcelain")),
        },
        "nature_of_analysis": {
            "retrospective": True,
            "new_training_runs": 0,
            "checkpoints_loaded": 0,
            "models_sampled": 0,
            "input_artifact_per_run": "mutation_distribution.csv "
                                      "(the exact enumerated learned distribution)",
        },
        "estimators": {
            "expected_max": "exact -- order-statistic sum over the complete "
                            "candidate space (metrics.exact_expected_max)",
            "expected_hypervolume": "exact -- 2-D survival grid "
                                    "(compute.exact_hv_curve, bit-identical to "
                                    "metrics.exact_expected_hypervolume; asserted in verify.py)",
            "moments_quantiles_ccdf_histograms": "exact, probability-weighted, float64",
            "monte_carlo_used_anywhere": False,
            "note": "The only Monte Carlo numbers in the repository are the "
                    "pre-existing expected_hypervolume_N* keys in each run's "
                    "final_metrics.json. They are not used here; the exact "
                    "values were cross-checked against them instead.",
        },
        "protocol": {
            "checkpoint_step": 500,
            "pretrained_checkpoint_step": 0,
            "matched_seeds": list(R.MATCHED_SEEDS),
            "eta_by_method": R.ETA,
            "eta_note": "eta was transferred from the development target, not "
                        "re-tuned per enzyme (CROSS_ENZYME.md section 3). It is "
                        "100 for mean reward / best-of-N / scalarized and 60 for "
                        "hypervolume, which is a confound for research question 2 "
                        "and is addressed in findings.md.",
            "normalization": "fixed per-target min-max over that target's own "
                             "complete 19L reward table; identical for every "
                             "method within a target; never shared across targets",
            "position_prior": "uniform over L positions and frozen during "
                              "training (generator.sample), so post-training can "
                              "only reshape p(aa | position)",
        },
        "targets": {
            t: {"sequence_length": R.SEQ_LENGTH[t],
                "property_1": "activity",
                "property_2": R.PROPERTY_2[t],
                "activity_predictor_head": R.ACTIVITY_HEAD[t],
                "n_candidates": 19 * R.SEQ_LENGTH[t]}
            for t in R.TARGET_ORDER
        },
        "runs": runs_block,
        "candidate_space_fingerprints": flags["candidate_fingerprints"],
        "consistency_flags": flags["flags"],
        "outputs": {"tables": tables, "figures": figures, "scripts": scripts},
        "environment": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "excluded_from_this_directory": [
            "per-variant mutation identities and sequences",
            "per-variant predictor scores (raw or normalised)",
            "raw min-max normalisation bounds and raw score thresholds",
            "model checkpoints",
            "the collaborator's DMS data and predictor checkpoints",
        ],
        "reproduce": [
            "./env/bin/python results/distribution_analysis/scripts/compute.py",
            "./env/bin/python results/distribution_analysis/scripts/figures.py",
            "./env/bin/python results/distribution_analysis/scripts/verify.py",
            "./env/bin/python results/distribution_analysis/scripts/provenance.py",
        ],
    }
    (OUT / "provenance.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote provenance.json ({len(runs_block)} runs, "
          f"{len(tables)} tables, {len(figures)} figures)")


if __name__ == "__main__":
    main()
