#!/usr/bin/env bash
# Reproduce every Phase 6 artifact from the saved run directories.
#
# This script does NOT train.  Training is two Slurm sweeps:
#
#   ./env/bin/python scripts/benchmark/plan_runs.py tune > .tasks/tune.tsv
#   N=8 bash scripts/benchmark/submit_sweep.sh .tasks/tune.tsv tune
#   ./env/bin/python scripts/benchmark/select_hparams.py
#   ./env/bin/python scripts/benchmark/plan_runs.py main > .tasks/main.tsv
#   N=8 bash scripts/benchmark/submit_sweep.sh .tasks/main.tsv main
#
# Everything below runs on CPU from the artifacts those sweeps leave behind.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-./env/bin/python}
export OMP_NUM_THREADS=1

$PY scripts/benchmark/inventory.py          # baseline_inventory.csv
$PY scripts/benchmark/select_hparams.py     # tuned_hyperparameters.json, tuning_*.csv
$PY scripts/benchmark/enzyme_eval.py        # enzyme_per_run.csv, missing_experiments.csv
$PY scripts/benchmark/enzyme_tables.py      # enzyme_best_of_n.csv, enzyme_hypervolume.csv, main_tables.tex
$PY scripts/benchmark/cost.py               # computational_cost.csv
$PY scripts/benchmark/appendix_tables.py    # weighting_ablation.csv, appendix_tables.tex
$PY scripts/benchmark/effects.py            # objective/algorithm/interaction_effects.csv
$PY scripts/benchmark/plot_benchmark.py     # figures/
$PY scripts/benchmark/provenance.py         # provenance.json  (last: hashes everything above)
echo "=== Phase 6 artifacts rebuilt in results/benchmark/ ==="
