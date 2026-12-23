"""Confound control for research question 2: is the hypervolume advantage an
artifact of the eta mismatch?

The transferred protocol uses eta = 100 for mean reward / best-of-N /
scalarized but eta = 60 for hypervolume (`CROSS_ENZYME.md` section 3), so the
headline RQ2 comparison is not eta-matched.  The development target also has
eight hypervolume runs at eta = 100 (`hv500_eta100_seed42-49`), which makes the
matched comparison possible on OXDA.

Writes `tables/confound_eta.csv`.  OXDA only -- no other target has an
eta-matched hypervolume arm, and none was trained for this analysis.

Usage:  ./env/bin/python results/distribution_analysis/scripts/confound_eta.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import compute as C  # noqa: E402
import runs as R  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
TARGET = "OXDA_RHOTO"

ARMS = {
    ("pretrained", None): [("full_base_esm2", 42)],
    ("mean_activity", 100.0): [("meanact_eta100", 42), ("meanact_eta100_seed43", 43),
                               ("meanact_eta100_seed44", 44)],
    ("best_of_n", 100.0): [(f"bon_eta100_seed{s}", s) for s in (42, 43, 44)],
    ("scalarized", 100.0): [("scal_eta100", 42), ("scal_eta100_seed43", 43),
                            ("scal_eta100_seed44", 44)],
    ("hypervolume", 60.0): [(f"hv_eta60_seed{s}", s) for s in range(42, 50)],
    ("hypervolume", 100.0): [(f"hv500_eta100_seed{s}", s) for s in range(42, 50)],
}


def main() -> None:
    base_df = R.load_run("full_base_esm2")
    _, base_r = R.probs_and_rewards(base_df)
    front = C.pareto_mask(base_r)
    eps_front = C.pareto_mask(base_r, eps=C.EPS_FRONT)
    rank = np.zeros(base_r.shape[0])
    cand_thresholds = {q: (float(np.quantile(base_r[:, 0], q)),
                           float(np.quantile(base_r[:, 1], q)))
                       for q in (0.90, 0.99)}
    base_p, _ = R.probs_and_rewards(base_df)

    rows = []
    for (method, eta), runs in ARMS.items():
        for run_name, seed in runs:
            df = R.load_run(run_name)
            fp = R.candidate_fingerprint(df)
            assert fp == R.candidate_fingerprint(base_df), \
                f"{run_name} was trained against a different reward table"
            p, r = R.probs_and_rewards(df)
            hv = C.exact_hv_curve(p, r, C.N_GRID)
            cov = C.coverage_stats(p, r, front, rank, eps_front, rank,
                                   cand_thresholds)
            row = dict(target=TARGET, method=method, eta=eta, seed=seed,
                       run_name=run_name,
                       checkpoint_step=0 if method == "pretrained" else 500,
                       activity_mean=float((p * r[:, 0]).sum()),
                       property2_mean=float((p * r[:, 1]).sum()),
                       entropy_nats=C.shannon_entropy(p),
                       tv_distance_from_pretrained=C.total_variation(p, base_p))
            for N in C.N_GRID:
                row[f"exact_expected_hypervolume_N{N}"] = hv[N]
                row[f"exact_expected_max_activity_N{N}"] = \
                    C.metrics.exact_expected_max(C.t(p), C.t(r[:, 0]), N)
            for k in ("joint_effective_cells", "sum_axis_sd", "diff_axis_sd",
                      "mass_both_above_q0.9", "mass_both_above_q0.99"):
                row[k] = cov[k]
            cov_ab = float((p * (r[:, 0] - row["activity_mean"])
                            * (r[:, 1] - row["property2_mean"])).sum())
            sd_a = float(np.sqrt((p * (r[:, 0] - row["activity_mean"]) ** 2).sum()))
            sd_b = float(np.sqrt((p * (r[:, 1] - row["property2_mean"]) ** 2).sum()))
            row["covariance"] = cov_ab
            row["correlation"] = cov_ab / (sd_a * sd_b)
            rows.append(row)
            print(f"  {method:<14} eta={str(eta):<6} seed={seed}  "
                  f"E[HV@10]={hv[10]:.5f}  "
                  f"E[max@10]={row['exact_expected_max_activity_N10']:.5f}",
                  flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "confound_eta.csv", index=False,
              float_format="%.17g")
    print(f"\nwrote tables/confound_eta.csv: {len(df)} rows\n")

    # ---- the comparison this script exists for
    print("=" * 78)
    print("RQ2 with eta matched at 100 (OXDA), matched seeds 42-44 "
          "and the full seed sets")
    print("=" * 78)
    for seeds, tag in (((42, 43, 44), "seeds 42-44"), (tuple(range(42, 50)), "all seeds")):
        print(f"\n--- {tag}")
        print(f"{'arm':<26}{'n':>3}{'E[HV@10]':>11}{'sd':>9}{'E[max@10]':>11}"
              f"{'eff.cells':>11}{'both>q0.9':>11}")
        for (method, eta) in [("pretrained", None), ("scalarized", 100.0),
                              ("hypervolume", 60.0), ("hypervolume", 100.0),
                              ("best_of_n", 100.0), ("mean_activity", 100.0)]:
            g = df[(df.method == method) & (df.eta.isna() if eta is None
                                            else df.eta == eta)
                   & df.seed.isin(seeds)]
            if g.empty:
                continue
            print(f"{method + ' eta=' + str(eta):<26}{len(g):>3}"
                  f"{g.exact_expected_hypervolume_N10.mean():>11.5f}"
                  f"{(g.exact_expected_hypervolume_N10.std(ddof=1) if len(g) > 1 else 0):>9.5f}"
                  f"{g.exact_expected_max_activity_N10.mean():>11.5f}"
                  f"{g.joint_effective_cells.mean():>11.2f}"
                  f"{g['mass_both_above_q0.9'].mean():>11.5f}")

    s100 = df[(df.method == "scalarized") & (df.eta == 100.0)]
    for eta in (60.0, 100.0):
        h = df[(df.method == "hypervolume") & (df.eta == eta)]
        hm = h[h.seed.isin((42, 43, 44))]
        print(f"\nhypervolume(eta={eta:g}) - scalarized(eta=100), E[HV@10]: "
              f"matched seeds {hm.exact_expected_hypervolume_N10.mean() - s100.exact_expected_hypervolume_N10.mean():+.5f}"
              f" | all {len(h)} seeds "
              f"{h.exact_expected_hypervolume_N10.mean() - s100.exact_expected_hypervolume_N10.mean():+.5f}")
    b = df[(df.method == "best_of_n") & (df.eta == 100.0)]
    print(f"\nbest-of-N(eta=100) - scalarized(eta=100), E[HV@10]: "
          f"{b.exact_expected_hypervolume_N10.mean() - s100.exact_expected_hypervolume_N10.mean():+.5f}"
          "   <- single-objective control for RQ2")


if __name__ == "__main__":
    main()
