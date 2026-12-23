#!/usr/bin/env bash
# Experiment 3's gradient decomposition across the checkpoints that matter.
#
# Submit with, e.g.:
#   PART=scavenger-h200 ACCT=azhanglab_h200_s GRES=gpu:h200:1 \
#       bash scripts/submit_job.sh graddiag bash scripts/run_gradient_diagnostics.sh
#
# Must live in the repo, not a session scratch directory: compute nodes do not
# see the submitting shell's /tmp, so a scratch path fails instantly with
# "No such file or directory".
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/graddiag
rc=0

run_one () {
    tag=$1; shift
    echo "=== $(date +%H:%M:%S) gradient diagnostics: $tag ==="
    if ! ./env/bin/python scripts/gradient_diagnostics.py "$@" \
         --batches "${BATCHES:-16}" --seed "${SEED:-9191}" \
         --micro-batch "${MICRO:-32}" --max-forward-batch "${FWD:-64}" \
         --out "results/graddiag/${tag}.json"; then
        echo "!!! FAILED: $tag" >&2
        rc=1
    fi
}

# Base model and the two headline arms, then the sparse/dense contrast and the
# eta = 0 null that the noise-floor argument rests on.
run_one base           --base --config configs/sweep/bon_eta20.yaml
run_one bon_eta20      --run results/bon_eta20
run_one hv_eta60       --run results/hv_eta60
run_one bon_N1_eta20   --run results/bon_N1_eta20
run_one bon_N50_eta20  --run results/bon_N50_eta20
run_one full_eta0_null --run results/full_eta0_null

echo "=== done (rc=$rc) ==="
exit $rc
