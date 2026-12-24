"""Reproduce Experiment D's published aggregate numbers from scratch.

The brief requires this before any new analysis.  Nothing here reads
Experiment D's exported CSVs: the numbers are recomputed from the raw
artifacts (labels, fold-0 predictions, enumerated distributions) and then
compared against the values published in EXPERIMENT_D.md, which are hard-coded
below as the reference.

If this does not pass, nothing downstream is trustworthy and the run aborts.
"""
from __future__ import annotations

import numpy as np

import common_e as C

# Published in EXPERIMENT_D.md section 2 (held-out split, n=1278) and the
# Best@N table.  Hard-coded as the reference to compare against.
PUBLISHED_HELD = {
    # method: (predicted Best@10, experimental Best@10)
    "pretrained": (0.7215, 0.4365),
    "mean_activity": (0.7334, 0.4179),
    "best_of_n": (0.7524, 0.4378),
}
PUBLISHED_BESTN_EXP = {
    # method: {N: experimental Best@N} on the held-out split
    "uniform": {1: 0.2080, 10: 0.4321, 100: 0.6319, 1000: 0.7482},
    "pretrained": {1: 0.2286, 10: 0.4365, 100: 0.6233, 1000: 0.7527},
    "mean_activity": {1: 0.2482, 10: 0.4179, 100: 0.5895, 1000: 0.7014},
    "best_of_n": {1: 0.2366, 10: 0.4378, 100: 0.6187, 1000: 0.6894},
}
RUNS = {
    "pretrained": ["full_base_esm2"],
    "mean_activity": ["meanact_eta100", "meanact_eta100_seed43", "meanact_eta100_seed44"],
    "best_of_n": ["bon_eta100_seed42", "bon_eta100_seed43", "bon_eta100_seed44"],
}
TOL = 5e-4  # published to 4 decimals


def main() -> int:
    labels = C.load_labels()
    p0, _ = C.load_predictions()
    scale = C.measured_scale(labels)

    base = C.load_distribution("full_base_esm2")
    pops = C.populations(labels, base.index)
    held = pops[C.P_HELD]

    a_meas = C.minmax(labels.loc[held, "activity_measured"].to_numpy(float),
                      scale["activity_measured_min"], scale["activity_measured_max"])

    failures = []

    def check(name, got, want, tol=TOL):
        ok = abs(got - want) <= tol
        print(f"  {'PASS' if ok else 'FAIL'}  {name:52s} got={got:.4f} want={want:.4f}"
              f"  d={got-want:+.2e}")
        if not ok:
            failures.append(name)

    print("Experiment D reproduction -- held-out split (fold0_test, n=1278)")
    print(f"  population size {len(held)} (expect 1278)")
    assert len(held) == 1278

    # Uniform reference: equal mass on every enumerated candidate.
    print("\n[uniform reference]")
    p_uni = np.full(len(held), 1.0 / len(held))
    for N, want in PUBLISHED_BESTN_EXP["uniform"].items():
        check(f"uniform experimental Best@{N}", C.exact_expected_max(p_uni, a_meas, N), want)

    for method, runs in RUNS.items():
        print(f"\n[{method}]  n_runs={len(runs)}")
        pred10, exp10, expN = [], [], {N: [] for N in PUBLISHED_BESTN_EXP[method]}
        for run in runs:
            d = C.load_distribution(run)
            p, cov = C.restrict(d, held)
            a_pred = d.loc[held, "activity_normalized"].to_numpy(float)
            pred10.append(C.exact_expected_max(p, a_pred, 10))
            exp10.append(C.exact_expected_max(p, a_meas, 10))
            for N in expN:
                expN[N].append(C.exact_expected_max(p, a_meas, N))
        wp, we = PUBLISHED_HELD[method]
        check(f"{method} predicted Best@10", float(np.mean(pred10)), wp)
        check(f"{method} experimental Best@10", float(np.mean(exp10)), we)
        for N, want in PUBLISHED_BESTN_EXP[method].items():
            check(f"{method} experimental Best@{N}", float(np.mean(expN[N])), want)

    # The contamination figure that motivates the whole study.
    print("\n[contamination]")
    meas = labels.index
    ens_cv = []
    for k in range(5):
        pass
    tr = labels.index[labels.split_fold0 == "train"]
    rho_tr, _ = C.spearman(p0.loc[tr, "activity"].to_numpy(float),
                           labels.loc[tr, "activity_measured"].to_numpy(float))
    rho_te, _ = C.spearman(p0.loc[held, "activity"].to_numpy(float),
                           labels.loc[held, "activity_measured"].to_numpy(float))
    check("fold-0 Spearman on its train split", rho_tr, 0.865, tol=2e-3)
    check("fold-0 Spearman on its test split", rho_te, 0.551, tol=2e-3)

    print("\n" + "=" * 70)
    if failures:
        print(f"REPRODUCTION FAILED: {len(failures)} check(s)")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("REPRODUCTION OK -- all Experiment D numbers reproduce from raw artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
