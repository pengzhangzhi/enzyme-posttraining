"""Experiment F provenance record.

Writes results/experimental_mean_analysis/provenance.json: what was read, what
was written, with which code, and -- as importantly -- what the study does NOT
claim.

Inputs are recorded by repository-relative path and SHA-256.  Several of them
are gitignored because they carry per-variant collaborator predictor output;
the hash pins the artifact without disclosing it, which is the same convention
Experiments D and E use.  No absolute path outside the repository appears
anywhere in this file.

The 322 frozen runs are listed by name only.  Their per-file hashes are already
recorded in results/experimental_transfer/provenance.json, written against the
identical run set by the identical discovery filter; duplicating 322 hashes
here would add minutes of hashing and no information.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

import common_f as C
from f0_run_profiles import discover_runs
from figures_f import SOURCES

INPUTS = [
    "data/predictions_fold0.csv",
    "data/predictions_ensemble.csv",
    "data/wild_type.fasta",
] + [f"data/measured_labels_fold{k}.csv" for k in range(5)] + [
    "results/full_base_esm2/mutation_distribution.csv",
]


def main() -> None:
    runs = discover_runs()
    sm = C.read_table("run_summary.csv")
    scale = C.measured_scale(C.load_labels())

    inputs = []
    for rel in INPUTS:
        p = C.REPO / rel
        if not p.exists():
            inputs.append(dict(path=rel, present=False))
            continue
        inputs.append(dict(path=rel, present=True, sha256=C.sha256_file(p),
                           bytes=p.stat().st_size,
                           committed=not rel.startswith("data/predictions_")
                           and not rel.startswith("data/measured_labels_")))

    tables = []
    for p in sorted(C.TABLES.glob("*.csv")):
        df = pd.read_csv(p)
        tables.append(dict(path=f"tables/{p.name}", rows=len(df),
                           columns=list(df.columns), sha256=C.sha256_file(p)))

    figures = []
    for name, srcs in SOURCES.items():
        entry = dict(name=name, source_tables=srcs)
        for ext in ("pdf", "png"):
            f = C.FIGURES / f"{name}.{ext}"
            if f.exists():
                entry[ext] = dict(path=f"figures/{f.name}",
                                  sha256=C.sha256_file(f))
        f = C.FIGURES / f"{name}_source.csv"
        if f.exists():
            entry["aggregate_source_csv"] = dict(
                path=f"figures/{f.name}", rows=len(pd.read_csv(f)),
                sha256=C.sha256_file(f))
        figures.append(entry)

    scripts = [dict(path=f"scripts/{p.name}", sha256=C.sha256_file(p))
               for p in sorted((C.OUT / "scripts").glob("*.py"))]
    vp = C.OUT / "verify.py"
    if vp.exists():
        scripts.append(dict(path="verify.py", sha256=C.sha256_file(vp)))

    prov = dict(
        experiment="F -- mechanisms of experimental mean reward transfer",
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git=C.git_commit(),
        reference_commit="1e29f19 (Experiment E)",
        target=C.TARGET,
        design=dict(
            retrospective=True,
            new_training_runs=0,
            new_checkpoints=0,
            new_candidates_generated=0,
            gpu_jobs_launched=0,
            candidate_space="all 19L = 6916 single mutants; every distribution "
                            "is a complete categorical, so all distributional "
                            "quantities are exact rather than sampled",
            measured_variants=int(C.N_MEASURED),
            evaluation_populations={
                C.P_HELD: dict(n=1278, independence="class B (independent of the "
                               "fold-0 reward predictor) AND class D (already "
                               "inspected in Experiment D) -- these coincide, so "
                               "every analysis here is exploratory"),
                C.P_MEASURED: dict(n=int(C.N_MEASURED),
                                   independence="contaminated for the reward "
                                   "predictor; reported as contrast only"),
            },
            measured_scale=scale,
            region_definition="quintiles of the evaluation population, interior "
                              "edges fixed once and shared by every method; "
                              "values on an edge go to the region above it",
            decomposition_convention="F1.2, centred on the reference mean: "
                                     "Delta mean = sum_r [ d_r (vbar_r - vbar) + W_r ]",
            uncertainty=dict(
                across_runs="cluster bootstrap over configuration families "
                            "(every config field but the seed); 322 runs are "
                            "not 322 independent replicates",
                across_observations="paired bootstrap over measured variants; "
                                    "the 6916 enumerated candidates are never "
                                    "resampled",
                null_reference="Gaussian copula matched to the observed "
                               "Spearman via rho_p = 2 sin(pi rho_s / 6), "
                               "rank-mapped onto the empirical measured margin",
            ),
        ),
        methods={m: dict(runs=(C.METHODS[m] if m != "uniform"
                               else [C.UNIFORM_RUN]),
                         label=C.METHOD_LABEL[m],
                         matched_setting="eta=100, 500 steps, lr=1e-5, affine RWR"
                         if m not in ("uniform", "pretrained") else "n/a")
                 for m in C.METHOD_ORDER},
        frozen_runs=dict(
            n=len(runs),
            discovery_filter="results/*/config.yaml with mutation_distribution.csv, "
                             "predictions_csv = data/predictions_fold0.csv and "
                             "wild_type_fasta = data/wild_type.fasta",
            per_file_hashes="results/experimental_transfer/provenance.json "
                            "(identical run set, identical filter)",
            by_objective=runs.objective.value_counts().to_dict(),
            by_algorithm=runs.algorithm.value_counts().to_dict(),
            names=sorted(runs.run.tolist()),
            n_configuration_families=int(
                C.read_table("mean_transfer.csv")
                .query("population == @C.P_HELD").n_config_families.iloc[0]),
        ),
        inputs=inputs,
        tables=tables,
        figures=figures,
        scripts=scripts,
        limitations=[
            "Class B and class D coincide: the only population independent of "
            "the reward predictor is the one Experiment D already reported on. "
            "Nothing here is a confirmatory test on untouched data.",
            "One target (OXDA_RHOTO), one reward predictor, one fold. No "
            "cross-target generalisation is supported.",
            "Measured labels are the same 1278 numbers for every run, so the "
            "across-run intervals do not cover measurement uncertainty, and the "
            "two sources cannot be combined from anything reported here.",
            "Measurement coverage is 15-24% of the proposal mass on the held-out "
            "split: every experimental number is conditional on a draw landing "
            "in the measured set.",
            "Quintile and decile boundaries are a choice. Finer partitions were "
            "not scanned, so 'the bottom two quintiles' is a description of this "
            "partition, not an estimated changepoint.",
            "The Gaussian-copula null is a reference distribution, not a model "
            "of the data; it matches global Spearman and the measured margin "
            "only.",
            "Every reward is a frozen predictor score. No biological improvement "
            "is claimed anywhere in this study.",
        ],
        claims_not_made=[
            "That post-training improves enzyme activity in the laboratory.",
            "That the decomposition is causal: it is an exact identity about "
            "where probability mass moved, not evidence about why it moved.",
            "That a reward model is generally better at identifying failures "
            "than exceptional outcomes -- this is one predictor on one target.",
            "That the saturation observed at the top of the predicted range is "
            "an intrinsic property of the predictor rather than of this "
            "particular fold and sample size.",
            "That any objective or algorithm is superior; the by-group "
            "differences reported are descriptive and their intervals overlap.",
        ],
    )

    path = C.OUT / "provenance.json"
    path.write_text(json.dumps(prov, indent=2, sort_keys=False) + "\n")
    print(f"wrote {path.relative_to(C.REPO)}  "
          f"({len(inputs)} inputs, {len(tables)} tables, {len(figures)} figures, "
          f"{len(scripts)} scripts, {len(runs)} runs)")


if __name__ == "__main__":
    main()
