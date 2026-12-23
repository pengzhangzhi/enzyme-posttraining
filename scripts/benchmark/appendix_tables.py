#!/usr/bin/env python3
"""Phase 6 appendix tables.

Four tables that support the main comparison without belonging in it:

* **C1 weighting ablation.**  The Phase 6 brief removes exponential
  reward-weighted regression from the primary comparison and keeps the
  existing exponential-weighting runs here.  These are OXDA-only, seed 42,
  and were trained in Phase 3 before the shared protocol existed, so they are
  a weighting ablation and not a baseline arm.  Every value is recomputed
  exactly from the exported `mutation_distribution.csv` through the same
  `crosseval.evaluate` path as the main tables, so no Monte-Carlo training
  metric enters a table.
* **C2 tuning grid.**  What each arm selected on the development target and
  how much the criterion moved across its grid.
* **C3 drift.**  KL from the pretrained generator and joint entropy per arm.
* **C4 cost.**  Reward evaluations, gradient evaluations and wall clock.

    ./env/bin/python scripts/benchmark/appendix_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "cross_enzyme"))
import crosseval  # noqa: E402

OUT = REPO / "results" / "benchmark"
RESULTS = REPO / "results"
REWARDS = REPO / "results" / "cross_enzyme" / "rewards"
N_VALUES = (1, 10)
TARGETS = ("OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
           "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN")

# (run directory, weighting scheme, eta as configured, objective, metric key)
# `wexp`/`wpure` carry their own eta because Phase 3 tuned each scheme
# separately; the schemes are not comparable at a shared eta, since
# exp(eta * minmax_norm(g)) overflows at the eta the affine scheme selects.
WEIGHTING = [
    # The headline eta-100/eta-60 runs exist twice: a 2000-step run under the
    # bare name and a 500-step run under the _seed42 name.  The 500-step one
    # is used here so that every row of the table shares one step budget;
    # mixing 500- and 2000-step runs in one table is the defect the Phase 5
    # audit flagged.
    ("bon_eta100_seed42", "affine", 100.0, "best_of_n"),
    ("bon_eta40",   "affine",       40.0, "best_of_n"),
    ("bon_eta10",   "affine",       10.0, "best_of_n"),
    ("bon_eta5",    "affine",        5.0, "best_of_n"),
    ("bon_wexp",    "exponential",   3.561, "best_of_n"),
    ("bon_wpure",   "pure",         20.0, "best_of_n"),
    ("hv_eta60_seed42",   "affine",  60.0, "hypervolume"),
    ("hv_eta40",    "affine",       40.0, "hypervolume"),
    ("hv_eta10",    "affine",       10.0, "hypervolume"),
    ("hv_eta5",     "affine",        5.0, "hypervolume"),
    ("hv_wexp",     "exponential",   4.382, "hypervolume"),
    ("hv_wpure",    "pure",         60.0, "hypervolume"),
]
METRIC = {"best_of_n": "expected_max_activity_N10",
          "hypervolume": "expected_hypervolume_N10"}
SCHEME_LABEL = {"affine": r"affine $1+\eta\tilde g$",
                "exponential": r"exponential $e^{\eta\tilde g}$",
                "pure": r"pure $\tilde g$"}


def weighting_table() -> pd.DataFrame:
    land = crosseval.load_landscape("OXDA_RHOTO", REWARDS)
    rows = []
    for run, scheme, eta, obj in WEIGHTING:
        d = RESULTS / run
        if not (d / "mutation_distribution.csv").exists():
            rows.append({"run": run, "scheme": scheme, "eta": eta,
                         "objective": obj, "value": None,
                         "status": "missing artifact"})
            continue
        # reached_step is not in run_metadata.json; it is the last step
        # actually logged, so read it from metrics.csv the way enzyme_eval does.
        mc = pd.read_csv(d / "metrics.csv")
        reached = int(mc["step"].max())
        p = crosseval.load_distribution(d, land)
        ev = crosseval.evaluate(p, land, n_values=N_VALUES)
        rows.append({"run": run, "scheme": scheme, "eta": eta,
                     "objective": obj, "reached_step": reached,
                     "value": ev[METRIC[obj]],
                     "entropy_nats": ev.get("joint_entropy_nats"),
                     "status": "exact"})
    return pd.DataFrame(rows)


def weighting_latex(df: pd.DataFrame) -> str:
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"Objective & Weighting & $\eta$ & Exact metric & Entropy (nats) \\",
             r"\midrule"]
    for obj in ("best_of_n", "hypervolume"):
        sub = df[df.objective == obj]
        for i, (_, r) in enumerate(sub.iterrows()):
            name = {"best_of_n": r"$\mathbb{E}[\max_{10}]$ activity",
                    "hypervolume": r"HV@10"}[obj]
            v = "--" if pd.isna(r.value) else f"{r.value:.3f}"
            e = "--" if pd.isna(r.get("entropy_nats")) else f"{r.entropy_nats:.3f}"
            lines.append(f"{name if i == 0 else ''} & {SCHEME_LABEL[r.scheme]} "
                         f"& {r.eta:g} & {v} & {e} " + r"\\")
        if obj == "best_of_n":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Reward-weighting ablation on the development target "
              r"(OXDA, seed 42, 500 steps throughout).  $\tilde g$ is the min--max "
              r"normalised marginal reward.  Each scheme carries its own "
              r"$\eta$ because Phase~3 tuned them separately: the exponential "
              r"scheme overflows at the $\eta$ the affine scheme selects, so "
              r"a shared $\eta$ would compare a working arm with a broken one. "
              r"These runs predate the Phase~6 protocol (one seed, no "
              r"independent tuning seeds) and are reported as a weighting "
              r"ablation, not as a baseline arm.  Values are recomputed "
              r"exactly from the enumerated $19L$ law, not read from training "
              r"logs.}",
              r"\label{tab:weighting}", r"\end{table}", ""]
    return "\n".join(lines)


def tuning_latex() -> str:
    f = OUT / "tuning_selection.csv"
    if not f.exists():
        return ""
    df = pd.read_csv(f)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{llllrr}", r"\toprule",
             r"Objective & Algorithm & Selected & Criterion & Best & Worst in grid \\",
             r"\midrule"]
    for obj, sub in df.groupby("objective", sort=False):
        for i, (_, r) in enumerate(sub.iterrows()):
            hp = str(r.get("selected", r.get("hp", ""))).replace("_", r"\_")
            lines.append(
                f"{obj.replace('_', ' ') if i == 0 else ''} & {r.algorithm} "
                f"& \\texttt{{\\scriptsize {hp}}} & "
                f"\\texttt{{\\scriptsize {str(r.get('criterion','')).replace('_', chr(92)+'_')}}} & "
                f"{r.get('value', float('nan')):.5f} & "
                f"{r.get('worst_in_grid', float('nan')):.5f} " + r"\\")
        lines.append(r"\midrule")
    lines = lines[:-1]
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Hyperparameter selection.  Every arm was tuned on the "
              r"development target OXDA over tuning seeds 900/901, disjoint "
              r"from the evaluation seeds 42/43/44, each arm on a four-point "
              r"grid at a matched reward budget, and selected on the objective "
              r"it was trained for.  No held-out experimental label entered "
              r"selection.  Affine RWR reselected its Phase~4 configuration "
              r"exactly for all four objectives, so its cells reuse those "
              r"runs.}",
              r"\label{tab:tuning}", r"\end{table}", ""]
    return "\n".join(lines)


def drift_latex() -> str:
    f = OUT / "enzyme_per_run.csv"
    if not f.exists():
        return ""
    df = pd.read_csv(f)
    df = df[(df.variant == "primary") & (df.algorithm.notna())]
    g = (df[df.algorithm.isin(["rejection", "dpo", "reinforce", "grpo",
                               "grpo_n1", "affine_rwr", "pretrained"])]
         .groupby(["objective", "algorithm"])
         .agg(kl=("kl_from_pretrained", "mean"),
              kl_sd=("kl_from_pretrained", "std"),
              ent=("joint_entropy_nats", "mean"),
              ent_sd=("joint_entropy_nats", "std"),
              n=("run", "size")).reset_index())
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"Objective & Algorithm & KL from pretrained (nats) & "
             r"Joint entropy (nats) & $n$ \\", r"\midrule"]
    for _, r in g.iterrows():
        kl = "--" if pd.isna(r.kl) else (
            f"{r.kl:.3f}" + (rf"\,\tiny{{$\pm${r.kl_sd:.3f}}}"
                             if pd.notna(r.kl_sd) else ""))
        en = "--" if pd.isna(r.ent) else (
            f"{r.ent:.3f}" + (rf"\,\tiny{{$\pm${r.ent_sd:.3f}}}"
                              if pd.notna(r.ent_sd) else ""))
        lines.append(f"{str(r.objective).replace('_', ' ')} & {r.algorithm.replace('_', chr(92)+'_')} "
                     f"& {kl} & {en} & {int(r.n)} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Distributional drift, pooled over the six targets and "
              r"the three evaluation seeds.  Both quantities are exact: the "
              r"KL is computed over the enumerated $19L$ support against the "
              r"pretrained generator, with no clamping, and the entropy is the "
              r"joint entropy of the same law.  Pooling across targets is "
              r"legitimate here because nats are comparable across targets "
              r"while the assay log-ratios are not.}",
              r"\label{tab:drift}", r"\end{table}", ""]
    return "\n".join(lines)


def cost_latex() -> str:
    f = OUT / "computational_cost.csv"
    if not f.exists():
        return ""
    df = pd.read_csv(f)
    cols = [c for c in ("objective", "algorithm", "reward_evals",
                        "sampled_forwards", "sampled_backwards",
                        "reference_forwards", "wall_clock_s")
            if c in df.columns]
    g = df.groupby(["objective", "algorithm"])[
        [c for c in cols if c not in ("objective", "algorithm")]
    ].mean().reset_index()
    head = " & ".join(c.replace("_", r"\_") for c in g.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize",
             r"\begin{tabular}{ll" + "r" * (len(g.columns) - 2) + "}",
             r"\toprule", head + r" \\", r"\midrule"]
    for _, r in g.iterrows():
        cells = [str(r.objective).replace("_", " "),
                 str(r.algorithm).replace("_", r"\_")]
        for c in g.columns[2:]:
            cells.append("--" if pd.isna(r[c]) else f"{r[c]:.0f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Measured budget per run, averaged over targets and "
              r"seeds.  The reward budget is matched by construction (one "
              r"rollout of 256 candidates per step for 500 steps); the "
              r"gradient budget is not, and GRPO at $n_{\mathrm{inner}}=2$ "
              r"spends twice the backward passes of the other arms at the same "
              r"reward budget, which is why a matched-gradient-step GRPO row "
              r"is reported separately.  Wall clock mixes A100-80GB and H200 "
              r"nodes and a per-target micro-batch, so it is indicative only; "
              r"the per-run GPU model is carried in "
              r"\texttt{computational\_cost.csv}.}",
              r"\label{tab:cost}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    w = weighting_table()
    w.to_csv(OUT / "weighting_ablation.csv", index=False)
    print(w.to_string(index=False))
    tex = [weighting_latex(w), tuning_latex(), drift_latex(), cost_latex()]
    (OUT / "appendix_tables.tex").write_text("\n".join(t for t in tex if t))
    print(f"\nwrote {OUT/'appendix_tables.tex'}")
    print(f"wrote {OUT/'weighting_ablation.csv'}")


if __name__ == "__main__":
    main()
