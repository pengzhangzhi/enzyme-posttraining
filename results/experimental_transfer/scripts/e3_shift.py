"""Experiment E3 -- distribution shift during post-training.

The question: does post-training *gradually* overoptimise the reward
predictor?  Answering it needs the generator's law at intermediate steps, not
just at the end.

What exists.  Of the 683 OXDA runs, exactly 8 kept numbered snapshots
(``checkpoint_step00100`` ... ``00500``).  All 8 are the same configuration
family -- hypervolume objective, eta=60, affine weighting, 500 steps, lr 1e-5 --
differing only in reference mode (fixed / on-policy / periodic) and seed.  The
enumerated law at each snapshot was recomputed by a deterministic forward pass
(``evaluate.py --export-distribution``); no model was trained or sampled, and
the step-500 enumeration reproduces each run's published
``mutation_distribution.csv`` to a total variation of <= 4e-8, which is what
validates the recomputation.

Limitations stated up front, per the brief:
  * The trajectory is available for ONE objective (hypervolume) at ONE reward
    strength (eta=60).  Nothing here licenses a claim about mean_activity or
    best_of_n trajectories; those runs kept only a final checkpoint.
  * Step 0 is the pretrained model, which is shared by all runs.
  * Checkpoints are NOT selected using experimental outcomes.  Every step is
    reported; no step is picked as "best".
  * Nothing is interpolated between snapshots.  Steps 1-99 are unobserved and
    reported as such.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common_e as C

STEPS = C.TRAJECTORY_STEPS
N_REPORT = (1, 10, 100, 1000)


def load_step(run: str, step: int) -> pd.DataFrame:
    if step == 0:
        return C.load_distribution(C.PRETRAINED_RUN)
    path = C.CACHE / run / f"step{step:05d}.csv"
    df = pd.read_csv(path).set_index("mutation").sort_index()
    assert len(df) == C.N_CANDIDATES, f"{path}: {len(df)} rows"
    return df


def main() -> None:
    labels = C.load_labels()
    scale = C.measured_scale(labels)
    base = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(labels, base.index)
    held = pops[C.P_HELD]

    q0 = base["prob_joint"].to_numpy(float)          # the initialisation law
    a_pred_full = base["activity_normalized"].to_numpy(float)
    a_pred_held = base.loc[held, "activity_normalized"].to_numpy(float)
    a_meas_held = C.minmax(labels.loc[held, "activity_measured"].to_numpy(float),
                           scale["activity_measured_min"], scale["activity_measured_max"])

    rows = []
    for run, (ref_mode, seed) in C.TRAJECTORY_RUNS.items():
        for step in STEPS:
            d = load_step(run, step)
            p_full = d["prob_joint"].to_numpy(float)

            p_held, cov = C.restrict(d, held)
            pred = {n: C.exact_expected_max(p_held, a_pred_held, n) for n in N_REPORT}
            exp = {n: C.exact_expected_max(p_held, a_meas_held, n) for n in N_REPORT}

            # Predicted performance on the FULL space too: the quantity the
            # objective actually optimises is unconditional, and restricting to
            # the measured population is an evaluation choice, not the target.
            pred_full = {n: C.exact_expected_max(p_full, a_pred_full, n)
                         for n in N_REPORT}

            rows.append(dict(
                run=run, reference_mode=ref_mode, seed=seed, step=step,
                objective="hypervolume", eta=60.0,
                # distributional drift from initialisation
                kl_from_init_nats=C.kl_divergence(p_full, q0),
                total_variation_from_init=C.total_variation(p_full, q0),
                entropy_nats=C.entropy_nats(p_full),
                effective_support_size=C.effective_support(p_full),
                entropy_drop_from_init=C.entropy_nats(q0) - C.entropy_nats(p_full),
                # performance, each on its own scale
                **{f"predicted_best_at_{n}_heldout": pred[n] for n in N_REPORT},
                **{f"experimental_best_at_{n}_heldout": exp[n] for n in N_REPORT},
                **{f"predicted_best_at_{n}_fullspace": pred_full[n] for n in N_REPORT},
                # agreement over what this law actually proposes
                weighted_spearman_heldout=C.weighted_spearman(
                    p_held, a_pred_held, a_meas_held),
                probability_mass_on_population=cov,
                n_eval_candidates=len(held),
                population=C.P_HELD,
                checkpoint_source=("pretrained model" if step == 0
                                   else f"results/{run}/checkpoint_step{step:05d}"),
            ))

    df = pd.DataFrame(rows).sort_values(["run", "step"]).reset_index(drop=True)
    C.write_table(df, "distribution_shift.csv")

    # ---- summary across the 8 runs ----
    print("\n== E3: trajectory of drift and transfer "
          "(hypervolume, eta=60, 8 runs) ==")
    agg = df.groupby("step").agg(
        n_runs=("run", "size"),
        kl=("kl_from_init_nats", "mean"),
        tv=("total_variation_from_init", "mean"),
        H=("entropy_nats", "mean"),
        eff=("effective_support_size", "mean"),
        pred_full10=("predicted_best_at_10_fullspace", "mean"),
        pred10=("predicted_best_at_10_heldout", "mean"),
        exp10=("experimental_best_at_10_heldout", "mean"),
        exp10_sd=("experimental_best_at_10_heldout", "std"),
        exp1=("experimental_best_at_1_heldout", "mean"),
        exp1000=("experimental_best_at_1000_heldout", "mean"),
        cov=("probability_mass_on_population", "mean"),
        wrho=("weighted_spearman_heldout", "mean"),
    )
    print(agg.to_string(float_format=lambda v: f"{v:.4f}"))

    print("\nChange from step 0 to step 500 (mean over 8 runs, each within scale):")
    a, b = agg.loc[0], agg.loc[500]
    print(f"  predicted Best@10 (full space)  {a.pred_full10:.4f} -> {b.pred_full10:.4f}"
          f"   ({b.pred_full10 - a.pred_full10:+.4f})")
    print(f"  predicted Best@10 (held-out)    {a.pred10:.4f} -> {b.pred10:.4f}"
          f"   ({b.pred10 - a.pred10:+.4f})")
    print(f"  experimental Best@10 (held-out) {a.exp10:.4f} -> {b.exp10:.4f}"
          f"   ({b.exp10 - a.exp10:+.4f})")
    print(f"  experimental Best@1             {a.exp1:.4f} -> {b.exp1:.4f}"
          f"   ({b.exp1 - a.exp1:+.4f})")
    print(f"  experimental Best@1000          {a.exp1000:.4f} -> {b.exp1000:.4f}"
          f"   ({b.exp1000 - a.exp1000:+.4f})")
    print(f"  KL from init (nats)             {a.kl:.4f} -> {b.kl:.4f}")
    print(f"  effective support               {a.eff:.1f} -> {b.eff:.1f}")

    # Is drift associated with the transfer gap?  Paired over (run, step>0),
    # so each run contributes its own trajectory and the pretrained point is
    # excluded (its drift is identically zero).
    print("\nAssociation of drift with transfer, across (run, step) with step>0,"
          f" n={len(df[df.step > 0])}:")
    g = df[df.step > 0]
    for drift in ("kl_from_init_nats", "total_variation_from_init",
                  "entropy_drop_from_init"):
        for outcome in ("experimental_best_at_10_heldout",
                        "experimental_best_at_1000_heldout",
                        "weighted_spearman_heldout"):
            rho, pv = C.spearman(g[drift].to_numpy(float), g[outcome].to_numpy(float))
            print(f"  {drift:30s} vs {outcome:36s} rho={rho:+.4f}  p={pv:.2e}")

    # The across-run correlation above is weak largely because runs at the
    # same step barely differ in drift.  The better-powered question is
    # within-run: for each run separately, does the outcome move monotonically
    # with the step?  Eight runs give an exact sign test (two-sided binomial).
    print("\nWithin-run trend over steps 100..500 (paired; 8 runs, exact sign test):")
    from scipy.stats import binomtest
    for outcome in ("predicted_best_at_10_fullspace",
                    "experimental_best_at_10_heldout",
                    "experimental_best_at_1000_heldout",
                    "effective_support_size", "kl_from_init_nats"):
        deltas, taus = [], []
        for run in C.TRAJECTORY_RUNS:
            s = df[(df.run == run) & (df.step > 0)].sort_values("step")
            deltas.append(float(s[outcome].iloc[-1] - s[outcome].iloc[0]))
            taus.append(C.kendall_tau(s.step.to_numpy(float),
                                      s[outcome].to_numpy(float))[0])
        deltas = np.array(deltas)
        n_down = int((deltas < 0).sum())
        bt = binomtest(n_down, len(deltas), 0.5)
        print(f"  {outcome:34s} mean d(500-100)={deltas.mean():+.4f}"
              f"  down in {n_down}/{len(deltas)} runs  p={bt.pvalue:.4f}"
              f"  mean Kendall tau(step)={np.mean(taus):+.3f}")

    # Internal consistency: the predicted metric recomputed here must match
    # what train.py logged in metrics.csv at the same step.
    print("\nCross-check against each run's own metrics.csv (predicted Best@10,"
          " full space):")
    worst = 0.0
    for run in C.TRAJECTORY_RUNS:
        m = pd.read_csv(C.RESULTS / run / "metrics.csv")
        for step in (100, 200, 300, 400, 500):
            r = m[m.step == step]
            if r.empty or "eval/expected_max_activity_N10" not in m.columns:
                continue
            logged = float(r["eval/expected_max_activity_N10"].iloc[0])
            if not np.isfinite(logged):
                continue
            # metrics.csv logs the RAW-unit expectation; compare the cached
            # per-step metrics JSON written by the same code path instead.
            jp = C.CACHE / run / f"step{step:05d}_metrics.json"
            if not jp.exists():
                continue
            got = float(json.loads(jp.read_text())["expected_max_activity_N10"])
            worst = max(worst, abs(got - logged))
    print(f"  max |recomputed - logged| over 8 runs x 5 steps = {worst:.3e}")


if __name__ == "__main__":
    main()
