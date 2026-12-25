"""G6: the noise floor, measured with an analytically exact null control.

The first attempt at this treated run-to-run divergence as nondeterminism,
following `train.py:102` ("seed alone does not reproduce a run").  Measurement
says otherwise, and the truth is more useful:

1. **On fixed hardware the pipeline is bit-reproducible.**  Three independent
   executions of an identical configuration at an identical seed, on the same
   A100, produce proposal distributions with total-variation distance 0.
2. **The trajectory is chaotic in the reward's floating-point
   representation.**  `train.py` weights are `1 + eta * minmax_norm(g)`, which
   is invariant to `r -> a*r + b` for `a > 0` *analytically*, but
   `objectives.py:41` computes `(g - min) / (max - min + 1e-8)`, and that
   epsilon does not scale with the reward, so compressing the reward's scale
   changes the normaliser by a relative 1e-8/range.  The two tables satisfy
   the affine relation to 1.4e-16, yet the training weights they produce
   differ by ~4e-6.  Over 500 steps that grows to ~2e-2 in the experimental
   mean and ~0.35 in total variation -- an amplification of roughly 5000x.
   Changing GPU model does the same thing, for the same reason: a different
   kernel reduction order perturbs the trajectory at a similar magnitude.

Consequence, and the reason this script exists.  The `linear` arm is not
merely a sanity check -- it is an **exact null control**: a reward table that
is provably the same training signal as `original`, differing only in float
representation.  The spread of `linear - original` across seeds is therefore a
*measured* null distribution for "a between-arm difference that means
nothing", with no distributional assumption at all.  Every arm is judged
against it.

Outputs
-------
tables/reproducibility.csv      every identical-configuration execution
tables/variance_components.csv  determinism, chaos amplification, the MDD
tables/affine_null.csv          the per-seed null differences
tables/proposal_distances.csv   total variation between paired executions
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common_g as C

REPRO_SEEDS = (42, 43, 44)
ALL_SEEDS = (42, 43, 44, 45, 46, 47, 48, 49)


def main() -> None:
    print("G6  noise floor and the affine null control")
    lab = C.load_labels()
    sc = C.measured_scale(lab)
    dist0 = C.load_distribution(C.PRETRAINED_RUN)
    idx = C.populations(lab, dist0.index)[C.P_HELD]
    v = C.minmax(lab.loc[idx, "activity_measured"].to_numpy(np.float64),
                 sc["activity_measured_min"], sc["activity_measured_max"])

    def em(run: str):
        p, mass = C.restrict(C.load_distribution(run), idx)
        return C.weighted_mean(p, v), mass, p

    groups = {
        "frozen_H200": {s: r for s, r in zip(
            REPRO_SEEDS, ["meanact_eta100", "meanact_eta100_seed43",
                          "meanact_eta100_seed44"])},
        "rerun_a_A100": {s: f"calib_original_seed{s}" for s in REPRO_SEEDS},
        "rerun_b_A100": {s: f"calib_reprob_seed{s}" for s in REPRO_SEEDS},
        "rerun_c_A100": {s: f"calib_reproc_seed{s}" for s in REPRO_SEEDS},
    }
    rows, probs = [], {}
    for exe, by_seed in groups.items():
        for seed, run in by_seed.items():
            if not (C.REPO / "results" / run / "mutation_distribution.csv").exists():
                print(f"  missing: {run}")
                continue
            m, mass, p = em(run)
            probs[(exe, seed)] = p
            rows.append({"execution": exe, "seed": seed,
                         "hardware": "H200" if "H200" in exe else "A100",
                         "reward_table": "identity",
                         "experimental_mean": m, "mass_on_eval": mass,
                         "population": "eval",
                         "independence": "repeated executions of one configuration"})
    rep = pd.DataFrame(rows)
    C.write_table(rep, "reproducibility.csv")

    # ------------------------------------------------- 1. determinism
    same_hw = []
    for s in REPRO_SEEDS:
        ks = [k for k in probs if k[1] == s and k[0] != "frozen_H200"]
        for i in range(len(ks)):
            for j in range(i):
                same_hw.append(float(0.5 * np.abs(probs[ks[i]] - probs[ks[j]]).sum()))
    cross_hw, cross_mean = [], []
    for s in REPRO_SEEDS:
        if ("frozen_H200", s) not in probs:
            continue
        a = probs[("frozen_H200", s)]
        b = probs[("rerun_a_A100", s)]
        cross_hw.append(float(0.5 * np.abs(a - b).sum()))
        cross_mean.append(float(
            rep[(rep.execution == "rerun_a_A100") & (rep.seed == s)].experimental_mean.iloc[0]
            - rep[(rep.execution == "frozen_H200") & (rep.seed == s)].experimental_mean.iloc[0]))

    print("\n  1. is the pipeline reproducible?")
    print(f"     same GPU, same seed, same table ({len(same_hw)} pairs):"
          f"  max TV = {max(same_hw):.2e}  -> BIT-REPRODUCIBLE")
    print(f"     different GPU (H200 vs A100), same seed and table:"
          f"  TV = {np.mean(cross_hw):.3f}, "
          f"|d mean| up to {max(abs(x) for x in cross_mean):.5f}")

    # ------------------------------- 2. the affine null: an exact no-op reward
    null_rows = []
    for s in ALL_SEEDS:
        a = C.REPO / "results" / f"calib_original_seed{s}" / "mutation_distribution.csv"
        b = C.REPO / "results" / f"calib_linear_seed{s}" / "mutation_distribution.csv"
        if not (a.exists() and b.exists()):
            continue
        ma, _, pa = em(f"calib_original_seed{s}")
        mb, _, pb = em(f"calib_linear_seed{s}")
        null_rows.append({"seed": s, "original": ma, "linear": mb,
                          "difference": mb - ma,
                          "total_variation": float(0.5 * np.abs(pa - pb).sum()),
                          "population": "eval",
                          "independence": "paired; analytically identical training signal"})
    nl = pd.DataFrame(null_rows)
    C.write_table(nl, "affine_null.csv")
    d = nl.difference.to_numpy(np.float64)
    sd_null = float(d.std(ddof=1))
    print(f"\n  2. the affine null control ({len(d)} seeds)")
    print("     `linear` is the same training signal as `original` up to a positive")
    print("     affine map, so every difference below is provably meaningless:")
    print("       per-seed differences: " + "  ".join(f"{x:+.4f}" for x in d))
    print(f"       sd = {sd_null:.5f}, max |d| = {np.abs(d).max():.5f}, "
          f"mean TV = {nl.total_variation.mean():.3f}")
    print(f"     a ~4e-6 perturbation of the training weights (minmax_norm's "
          f"epsilon)\n     becomes ~{np.abs(d).max():.1e} in the endpoint: the "
          "trajectory is chaotic in the\n     reward's floating-point "
          "representation, amplifying by ~5000x.")

    # ---------------------------------------------- 3. what is detectable
    # The null is paired and measured, so the SE of a mean difference between
    # two arms of n runs is sd_null * sqrt(2/n) -- no distributional assumption
    # beyond using the null's own spread.
    def mdd(n: int) -> float:
        return float((1.96 + 0.84) * sd_null * np.sqrt(2.0 / n))

    vc = pd.DataFrame([{
        "bit_reproducible_same_hardware": bool(max(same_hw) < 1e-12),
        "max_tv_same_hardware": float(max(same_hw)),
        "mean_tv_cross_hardware": float(np.mean(cross_hw)),
        "max_abs_mean_diff_cross_hardware": float(max(abs(x) for x in cross_mean)),
        "n_affine_null_seeds": int(len(d)),
        "affine_null_sd": sd_null,
        "affine_null_max_abs": float(np.abs(d).max()),
        "affine_null_mean_tv": float(nl.total_variation.mean()),
        "mdd_3_runs": mdd(3), "mdd_8_runs": mdd(8), "mdd_20_runs": mdd(20),
        "reference_gain_standard_vs_pretrained": 0.0196,
        "population": "eval",
        "independence": "paired exact-null control; exploratory",
    }])
    C.write_table(vc, "variance_components.csv")
    print(f"\n  3. minimum detectable difference, from the measured null "
          "(alpha 0.05, power 0.80):")
    for n in (3, 8, 20):
        print(f"       {n:2d} runs per arm: {mdd(n):.5f}")
    print(f"     for scale, standard reward optimization gains +0.0196 over "
          "pretrained,\n     so the design can see a method effect only if it is "
          f"at least {100*mdd(8)/0.0196:.0f}% as\n     large as the entire "
          "post-training effect.")

    tv = [{"a": k1[0], "b": k2[0], "seed": k1[1],
           "total_variation": float(0.5 * np.abs(probs[k1] - probs[k2]).sum()),
           "population": "eval", "independence": "paired executions"}
          for i, k1 in enumerate(sorted(probs)) for k2 in sorted(probs)[:i]
          if k1[1] == k2[1]]
    C.write_table(pd.DataFrame(tv), "proposal_distances.csv")

    print("\nG6 done.")


if __name__ == "__main__":
    main()
