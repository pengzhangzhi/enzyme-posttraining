#!/usr/bin/env bash
# Run the comparable post-training pilots for every objective.
#
#   bash scripts/run_pilots.sh                 # 100-step pilots, seed 42
#   STEPS=1000 SEED=43 bash scripts/run_pilots.sh
#
# All runs share the same pretrained checkpoint, training budget, optimizer
# settings, batch size and eta -- only the objective changes.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-./env/bin/python}
STEPS=${STEPS:-100}
SEED=${SEED:-42}
TAG=${TAG:-pilot}

for cfg in mean_activity best_of_n scalarized hypervolume mean_expression; do
    name="${TAG}_${cfg}"
    [ "$SEED" != "42" ] && name="${name}_seed${SEED}"
    echo "=== $name ==="
    $PY train.py --config "configs/${cfg}.yaml" \
        --run-name "$name" --num-steps "$STEPS" --seed "$SEED"
done

# The pretrained model is the shared no-post-training baseline.
echo "=== base ESM2 ==="
mkdir -p "results/${TAG}_base_esm2"
$PY evaluate.py --base --exact-hv \
    --out "results/${TAG}_base_esm2/final_metrics.json" \
    --export-distribution "results/${TAG}_base_esm2/mutation_distribution.csv"

echo "all pilots done"
