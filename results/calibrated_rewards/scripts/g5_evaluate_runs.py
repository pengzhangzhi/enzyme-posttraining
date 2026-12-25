"""G5: evaluate the calibrated-reward post-training runs.  Single pass.

PROTOCOL.md §6: each run's exact enumerated proposal over the 6916 candidates
is restricted to EVAL, renormalised, and scored against measured labels --
identical machinery to Experiments D/E/F.  The `Standard reward optimization`
row reuses the frozen `meanact_eta100` triple rather than retraining it, so the
primary comparison is matched on every configuration field except the reward
table.

Two built-in controls:
  * `linear` must match `original` to float noise -- the training weights are
    invariant to a positive affine map of the reward (PROTOCOL.md §3.1).
  * the newly trained `original` arm must reproduce the frozen
    `meanact_eta100` triple, since its reward table is the identity map.

Power.  Three seeds per arm was chosen for exact matching with the existing
arms, not for power: a two-sided permutation test over 3 vs 3 seeds has 20
arrangements, so p < 0.1 is unreachable.  Seed spread is therefore reported as
the primary uncertainty and no significance is claimed from it.

Outputs
-------
tables/primary_results.csv     the brief's §7 table
tables/appendix_results.csv    every representation, per-seed detail
tables/arm_quintiles.csv       Experiment-F quintile decomposition per arm
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import yaml

import common_g as C

STANDARD_RUNS = ["meanact_eta100", "meanact_eta100_seed43", "meanact_eta100_seed44"]

#: The three seeds PROTOCOL.md §6 fixed, matching the frozen standard arm.
SEEDS_PREREG = (42, 43, 44)
#: Five further seeds, added to *every* arm after G6 measured the run-to-run
#: floor and found 3 seeds could not resolve any between-arm difference.
#: Added uniformly, never to a winning arm alone (PROTOCOL.md §7).
SEEDS_EXTRA = (45, 46, 47, 48, 49)
SEEDS = SEEDS_PREREG + SEEDS_EXTRA


def discover_g_runs() -> pd.DataFrame:
    rows = []
    for name in C.METHODS_POST:
        for seed in SEEDS:
            run = f"calib_{name}_seed{seed}"
            d = C.REPO / "results" / run
            if not (d / "mutation_distribution.csv").exists():
                continue
            cfg = yaml.safe_load((d / "config.yaml").read_text())
            assert cfg["objective"] == "mean_activity" and cfg["eta"] == 100.0
            assert cfg["num_steps"] == 500 and cfg["seed"] == seed
            assert cfg["predictions_csv"].endswith(f"predictions_calibrated_{name}.csv")
            rows.append({"method": name, "seed": seed, "run": run})
    return pd.DataFrame(rows)


def main() -> None:
    print("G5  evaluating calibrated-reward runs on EVAL (single pass)")
    g = discover_g_runs()
    missing = [(m, s) for m in C.METHODS_POST for s in SEEDS
               if not ((g.method == m) & (g.seed == s)).any()]
    if missing:
        print(f"  WARNING: {len(missing)} run(s) not yet present: {missing}")
    print(f"  {len(g)} calibrated runs found")

    lab = C.load_labels()
    sc = C.measured_scale(lab)
    dist0 = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(lab, dist0.index)
    idx = pops[C.P_HELD]
    assert len(idx) == C.N_EVAL
    v = C.minmax(lab.loc[idx, "activity_measured"].to_numpy(np.float64),
                 sc["activity_measured_min"], sc["activity_measured_max"])
    # Predicted mean is reported on the *original* fold-0 score scale for every
    # arm, so the column means the same thing across rows; each arm's own
    # calibrated reward is not comparable between arms.
    s_eval = C.eval_fold_scores()["score"].reindex(idx).to_numpy(np.float64)
    edges = C.region_edges(v, 5)
    q = C.region_of(v, edges)

    def profile(run: str) -> dict:
        p, mass = C.restrict(C.load_distribution(run), idx)
        return {"experimental_mean": C.weighted_mean(p, v),
                "predicted_mean_score": C.weighted_mean(p, s_eval),
                "mass_on_eval": mass,
                "experimental_sd": C.weighted_sd(p, v),
                **{f"mass_q{j+1}": float(p[q == j].sum()) for j in range(5)}}

    # ---------------------------------------------------------- references
    pre = profile(C.PRETRAINED_RUN)
    p_uni = np.full(len(idx), 1.0 / len(idx))
    uni = {"experimental_mean": C.weighted_mean(p_uni, v),
           "predicted_mean_score": C.weighted_mean(p_uni, s_eval),
           "mass_on_eval": len(idx) / C.N_CANDIDATES,
           "experimental_sd": C.weighted_sd(p_uni, v),
           **{f"mass_q{j+1}": float(p_uni[q == j].sum()) for j in range(5)}}
    std = [profile(r) for r in STANDARD_RUNS]
    std_mean = float(np.mean([x["experimental_mean"] for x in std]))

    # ------------------------------------------------------------- arms
    per_seed = []
    for _, r in g.iterrows():
        pr = profile(r["run"])
        pr.update({"method": r["method"], "seed": int(r["seed"]), "arm": r["method"]})
        per_seed.append(pr)
    for r, x in zip(STANDARD_RUNS, std):
        x = dict(x)
        x.update({"method": "standard", "seed": int(r.split("seed")[-1]) if "seed" in r else 42,
                  "arm": "standard"})
        per_seed.append(x)
    ps = pd.DataFrame(per_seed)
    ps["delta_vs_pretrained"] = ps.experimental_mean - pre["experimental_mean"]
    ps["delta_vs_standard"] = ps.experimental_mean - std_mean
    ps["population"] = "eval"
    ps["independence"] = "seeds within arm; exploratory (EVAL inspected in D/E/F)"
    C.write_table(ps, "appendix_results.csv")

    # ------------------------------------------------------ aggregated arms
    def agg(sub: pd.DataFrame, label: str, method: str) -> dict:
        e = sub.experimental_mean.to_numpy(np.float64)
        return {
            "method": method, "label": label, "n_seeds": len(e),
            "experimental_mean": float(e.mean()),
            "experimental_sd_across_seeds": float(e.std(ddof=1)) if len(e) > 1 else np.nan,
            "experimental_min": float(e.min()), "experimental_max": float(e.max()),
            "predicted_mean_score": float(sub.predicted_mean_score.mean()),
            "mass_on_eval": float(sub.mass_on_eval.mean()),
            "delta_vs_pretrained": float(e.mean() - pre["experimental_mean"]),
            "delta_vs_standard": float(e.mean() - std_mean),
            **{f"mass_q{j+1}": float(sub[f"mass_q{j+1}"].mean()) for j in range(5)},
            "population": "eval",
            "independence": "seeds within arm; exploratory",
        }

    rows = [
        {"method": "uniform", "label": "Uniform", "n_seeds": 0,
         "experimental_mean": uni["experimental_mean"],
         "experimental_sd_across_seeds": np.nan,
         "experimental_min": uni["experimental_mean"],
         "experimental_max": uni["experimental_mean"],
         "predicted_mean_score": uni["predicted_mean_score"],
         "mass_on_eval": uni["mass_on_eval"],
         "delta_vs_pretrained": uni["experimental_mean"] - pre["experimental_mean"],
         "delta_vs_standard": uni["experimental_mean"] - std_mean,
         **{f"mass_q{j+1}": uni[f"mass_q{j+1}"] for j in range(5)},
         "population": "eval", "independence": "deterministic reference"},
        {"method": "pretrained", "label": "Pretrained", "n_seeds": 1,
         "experimental_mean": pre["experimental_mean"],
         "experimental_sd_across_seeds": np.nan,
         "experimental_min": pre["experimental_mean"],
         "experimental_max": pre["experimental_mean"],
         "predicted_mean_score": pre["predicted_mean_score"],
         "mass_on_eval": pre["mass_on_eval"],
         "delta_vs_pretrained": 0.0,
         "delta_vs_standard": pre["experimental_mean"] - std_mean,
         **{f"mass_q{j+1}": pre[f"mass_q{j+1}"] for j in range(5)},
         "population": "eval", "independence": "single frozen checkpoint"},
        agg(ps[ps.arm == "standard"], "Standard reward optimization", "standard"),
    ]
    for name in C.METHODS_POST:
        sub = ps[ps.arm == name]
        if len(sub):
            rows.append(agg(sub, C.METHOD_LABELS[name], name))
    for r in rows:
        r["seed_set"] = "all available"
    for name in C.METHODS_POST:
        sub = ps[(ps.arm == name) & (ps.seed.isin(SEEDS_PREREG))]
        if len(sub):
            rows.append({**agg(sub, C.METHOD_LABELS[name], name),
                         "seed_set": "preregistered_3_seeds"})
    res = pd.DataFrame(rows)
    C.write_table(res, "primary_results.csv")

    print("\n  method                              exp.mean   sd(seed)   d vs pre   d vs std   mass")
    for _, r in res.iterrows():
        sd = "    -   " if not np.isfinite(r.experimental_sd_across_seeds) \
            else f"{r.experimental_sd_across_seeds:.5f}"
        print(f"    {r.label:33s} {r.experimental_mean:.4f}   {sd}  "
              f"{r.delta_vs_pretrained:+.4f}   {r.delta_vs_standard:+.4f}   {r.mass_on_eval:.4f}")

    # ----------------------------------------------------------- controls
    # `linear` is an analytically exact no-op: the training weights are
    # invariant to a positive affine map of the reward.  Any difference from
    # `original` is therefore pure chaos amplification of a last-ulp float
    # perturbation, and is the calibrated null for every other arm (see G6).
    print("\n  the affine null control (`linear` vs `original`, same seed):")
    if {"original", "linear"} <= set(ps.arm):
        dd = []
        for seed in SEEDS:
            a = ps[(ps.arm == "original") & (ps.seed == seed)]
            b = ps[(ps.arm == "linear") & (ps.seed == seed)]
            if len(a) and len(b):
                dd.append(float(b.experimental_mean.iloc[0] - a.experimental_mean.iloc[0]))
        print("    per-seed differences: " + "  ".join(f"{x:+.4f}" for x in dd))
        print(f"    sd = {np.std(dd, ddof=1):.5f}, max |d| = {np.abs(dd).max():.5f}"
              "  -- this is the floor every arm must clear")
    if "original" in set(ps.arm):
        o = ps[(ps.arm == "original") & (ps.seed.isin(SEEDS_PREREG))] \
            .sort_values("seed").experimental_mean.to_numpy()
        f = np.array([x["experimental_mean"] for x in std])
        print(f"    newly trained `original` (A100) vs the frozen standard arm "
              f"(H200): max |diff| = {np.abs(np.sort(o) - np.sort(f)).max():.3e}"
              "\n    -- same config, same seed, different GPU; see G6")

    # --------------------------------------------- seed-level resolvability
    print("\n  arm vs the identity-calibrated `original` arm, all seeds, "
          "exact permutation:")
    sel = None
    try:
        import json
        sel = json.loads((C.TABLES / "selected_method.json").read_text())["selected_method"]
    except Exception:
        pass
    comp = []
    # Two references.  `standard` is the pre-registered comparator -- the frozen
    # meanact_eta100 triple -- but it has only 3 runs and was executed months
    # earlier.  `original` is the identity-calibrated arm: the same reward, run
    # through the same pipeline at the same time with the same seed count, so
    # it is the better-powered and better-controlled comparator.
    REFS = {"standard": ps[ps.arm == "standard"].experimental_mean.to_numpy(np.float64)}
    for seed_set, tag in ((SEEDS_PREREG, "preregistered_3_seeds"),
                          (SEEDS, "extended_all_seeds")):
      REFS["original"] = ps[(ps.arm == "original") & (ps.seed.isin(seed_set))] \
          .experimental_mean.to_numpy(np.float64)
      for ref_name, b in REFS.items():
        for name in C.METHODS_POST:
            if name == ref_name or (ref_name == "original" and name == "original"):
                continue
            a = ps[(ps.arm == name) & (ps.seed.isin(seed_set))] \
                .experimental_mean.to_numpy(np.float64)
            if len(a) < 3:
                continue
            obs = a.mean() - b.mean()
            pool = np.concatenate([a, b])
            na, n = len(a), len(a) + len(b)
            diffs = [pool[list(c)].mean()
                     - pool[[i for i in range(n) if i not in c]].mean()
                     for c in itertools.combinations(range(n), na)]
            p_two = float(np.mean(np.abs(diffs) >= abs(obs) - 1e-15))
            comp.append({"seed_set": tag, "reference": ref_name, "method": name,
                         "label": C.METHOD_LABELS[name],
                         "n_seeds_arm": int(na), "n_seeds_reference": int(len(b)),
                         "delta_vs_reference": float(obs),
                         "seed_sd_arm": float(a.std(ddof=1)),
                         "seed_sd_reference": float(b.std(ddof=1)),
                         "permutation_p_two_sided": p_two,
                         "n_permutations": len(diffs),
                         "preregistered_headline": bool(name == sel),
                         "population": "eval",
                         "independence": f"{na} vs {len(b)} runs, exploratory"})
            if tag == "extended_all_seeds" and ref_name == "original":
                print(f"    {C.METHOD_LABELS[name]:33s} delta={obs:+.5f}  "
                      f"sd_arm={a.std(ddof=1):.5f}  p={p_two:.3f}  (n={na})"
                      + ("   <- pre-registered headline" if name == sel else ""))
    if comp:
        C.write_table(pd.DataFrame(comp), "arm_comparison.csv")

    # ------------------------------------------------- manipulation check
    # A null result is only interesting if the manipulation actually changed
    # training.  It did: the flatter a map is at the top, the more of the batch
    # sits near the maximum weight, so the mean training weight rises
    # monotonically with coarseness.  If these were equal across arms, the
    # arms would be identical by construction and the comparison vacuous.
    dyn = []
    for _, r in g.iterrows():
        mt = pd.read_csv(C.REPO / "results" / r["run"] / "metrics.csv")
        mt = mt[mt.weight_max.notna()]
        late = mt[mt.step > 400]
        dyn.append({
            "method": r["method"], "label": C.METHOD_LABELS[r["method"]],
            "seed": int(r["seed"]),
            "weight_mean_late": float(late.weight_mean.mean()),
            "weight_max_late": float(late.weight_max.mean()),
            "frac_zero_reward_late": float(late.frac_zero_reward.mean()),
            "n_degenerate_steps": int((mt.weight_max <= 1.001).sum()),
            "unique_sampled_late": float(late.n_unique_sampled.mean()),
            "independence": "runs within arm",
        })
    dy = pd.DataFrame(dyn)
    C.write_table(dy, "training_dynamics.csv")
    agg_dy = dy.groupby("method").weight_mean_late.mean().reindex(
        [m for m in C.METHODS_POST if m in set(dy.method)])
    print("\n  manipulation check -- mean training weight over the last 100 steps")
    print("  (weights live in [1, 101]; a flatter map puts more of the batch near "
          "the top):")
    for m, x in agg_dy.items():
        print(f"    {C.METHOD_LABELS[m]:33s} {x:6.2f}")
    print(f"    degenerate steps (no weight spread) across all runs: "
          f"{int(dy.n_degenerate_steps.sum())}")

    # --------------------------------------------- Experiment-F decomposition
    qrows = []
    for _, r in res.iterrows():
        for j in range(5):
            qrows.append({"method": r.method, "label": r.label, "quintile": j + 1,
                          "mass": float(r[f"mass_q{j+1}"]),
                          "mass_minus_pretrained": float(r[f"mass_q{j+1}"]
                                                         - pre[f"mass_q{j+1}"]),
                          "population": "eval", "independence": "exploratory"})
    C.write_table(pd.DataFrame(qrows), "arm_quintiles.csv")

    print("\nG5 done.")


if __name__ == "__main__":
    main()
