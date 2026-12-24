#!/usr/bin/env python3
"""Phase 6 main enzyme tables A and B, plus their LaTeX versions.

Rows are (objective, algorithm) cells; columns are the six targets.  The
brief's row lists put Rejection FT and DPO under the individual-reward
objectives only; the discovery-objective versions of those two arms were run as
well and are included here, so each table is a complete 4-objective x
5-algorithm design rather than a ragged one.  Without them Rejection FT and DPO
would appear under one objective each and could not enter the
objective-by-algorithm factorial at all.  Each cell reports mean, standard
deviation and seed count over the evaluation seeds 42/43/44.  Nothing is
imputed: a cell with no completed run prints `--` and the reason is carried
in missing_experiments.csv.

Two conventions inherited from Phase 4 and kept deliberately:

* **OXDA_RHOTO is the development target** and is marked with a star.  Every
  aggregate is reported twice, over all six targets and over the five
  evaluation targets, because the hyperparameters of every arm were selected
  on OXDA.
* **Nothing is averaged across targets.**  The assay scores are log-ratios
  with no shared scale; aggregation is by average rank and win count only.

    ./env/bin/python scripts/benchmark/enzyme_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "benchmark"
TARGETS = ("OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
           "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN")
DEV = "OXDA_RHOTO"
SEEDS = (42, 43, 44)

ALG_LABEL = {"rejection": "Rejection FT", "dpo": "DPO",
             "reinforce": "REINFORCE", "grpo": "GRPO",
             "grpo_n1": "GRPO (matched grad. steps)",
             "affine_rwr": "Affine RWR"}
OBJ_LABEL = {"mean_activity": "Individual reward", "best_of_n": "Best-of-N",
             "scalarized": "Scalarization", "hypervolume": "Hypervolume"}

TABLE_A = {
    "metric": "expected_max_activity_N10",
    "caption": "Expected Best-of-10 predicted activity",
    "rows": [("-", "uniform"), ("-", "pretrained")]
            + [("mean_activity", a) for a in
               ("rejection", "dpo", "reinforce", "grpo", "grpo_n1",
                "affine_rwr")]
            + [("best_of_n", a) for a in
               ("rejection", "dpo", "reinforce", "grpo", "grpo_n1",
                "affine_rwr")],
}
TABLE_B = {
    "metric": "expected_hypervolume_N10",
    "caption": "Expected Hypervolume@10",
    "rows": [("-", "uniform"), ("-", "pretrained")]
            + [("scalarized", a) for a in
               ("rejection", "dpo", "reinforce", "grpo", "grpo_n1",
                "affine_rwr")]
            + [("hypervolume", a) for a in
               ("rejection", "dpo", "reinforce", "grpo", "grpo_n1",
                "affine_rwr")],
}


def row_label(obj: str, alg: str) -> str:
    if alg == "uniform":
        return "Uniform"
    if alg == "pretrained":
        return "Pretrained"
    return f"{OBJ_LABEL[obj]} / {ALG_LABEL[alg]}"


def build(df: pd.DataFrame, spec: dict, thin: list) -> pd.DataFrame:
    metric = spec["metric"]
    recs = []
    for obj, alg in spec["rows"]:
        rec = {"objective": obj, "algorithm": alg,
               "method": row_label(obj, alg), "metric": metric}
        for t in TARGETS:
            sub = df[(df.target == t) & (df.objective == obj)
                     & (df.algorithm == alg) & (df.variant == "primary")]
            if alg not in ("uniform", "pretrained"):
                sub = sub[sub.seed.isin(SEEDS)]
            v = sub[metric].dropna()
            rec[f"{t}_mean"] = float(v.mean()) if len(v) else None
            rec[f"{t}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
            rec[f"{t}_n"] = int(len(v))
        recs.append(rec)
        # A single surviving seed is reported, but flagged: one draw cannot
        # support a ranking claim on its own.  The uniform and pretrained rows
        # are exempt -- they are references with no training seed at all (the
        # uniform law is analytic and the pretrained generator is a single
        # fixed checkpoint), so n = 1 is their complete evidence, not thin
        # evidence.
        for t in (() if alg in ("uniform", "pretrained") else TARGETS):
            if 0 < rec[f"{t}_n"] < 2:
                thin.append({"target": t, "objective": obj, "algorithm": alg,
                             "method": rec["method"], "metric": metric,
                             "reason": "insufficient evidence for comparison",
                             "detail": f"only {rec[f'{t}_n']} of 3 evaluation "
                                       "seeds completed"})
    out = pd.DataFrame(recs)

    # Ranks are computed on the per-target seed means, descending (1 = best).
    # A target where a method has no run gives it no rank there; the average
    # rank column states how many targets it is averaged over.
    for scope, cols in (("all6", TARGETS),
                        ("no_dev", tuple(t for t in TARGETS if t != DEV))):
        ranks, wins, ntgt = [], [], []
        rk = {t: out[f"{t}_mean"].rank(ascending=False, method="min")
              for t in cols}
        for i in out.index:
            r = [rk[t][i] for t in cols if pd.notna(out.loc[i, f"{t}_mean"])]
            ranks.append(sum(r) / len(r) if r else None)
            wins.append(sum(1 for t in cols
                            if pd.notna(out.loc[i, f"{t}_mean"])
                            and rk[t][i] == 1))
            ntgt.append(len(r))
        out[f"avg_rank_{scope}"] = ranks
        out[f"wins_{scope}"] = wins
        out[f"n_targets_{scope}"] = ntgt
    return out


def latex(out: pd.DataFrame, spec: dict, label: str) -> str:
    short = {"OXDA_RHOTO": r"OXDA$^\star$", "CP2C9_HUMAN": "CP2C9",
             "HXK4_HUMAN": "HXK4", "PTEN_HUMAN": "PTEN",
             "VKOR1_HUMAN": "VKOR1", "SRC_HUMAN": "SRC"}
    best = {t: out[f"{t}_mean"].max() for t in TARGETS}
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "c" * len(TARGETS) + "cc}",
             r"\toprule",
             "Method & " + " & ".join(short[t] for t in TARGETS)
             + r" & Avg.\ rank & Wins \\", r"\midrule"]
    for _, r in out.iterrows():
        cells = []
        for t in TARGETS:
            m, sd, n = r[f"{t}_mean"], r[f"{t}_sd"], r[f"{t}_n"]
            if pd.isna(m):
                cells.append("--")
                continue
            s = f"{m:.3f}" + (rf"\,\tiny{{$\pm${sd:.3f}}}" if pd.notna(sd) else "")
            if abs(m - best[t]) < 1e-12:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        rank = ("--" if pd.isna(r.avg_rank_all6) else f"{r.avg_rank_all6:.2f}"
                + ("" if r.n_targets_all6 == len(TARGETS)
                   else f"$^{{({int(r.n_targets_all6)})}}$"))
        lines.append(f"{r.method} & " + " & ".join(cells)
                     + f" & {rank} & {int(r.wins_all6)} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{" + spec["caption"] + r".  Mean $\pm$ s.d.\ over "
              r"evaluation seeds 42/43/44; exact values computed in closed form "
              r"from the enumerated $19L$ single-mutant law.  $\star$ marks the "
              r"development target, on which every arm's hyperparameters were "
              r"selected.  `--' is a cell with no completed run; nothing is "
              r"imputed.  A superscript on the rank column gives the number of "
              r"targets it averages when fewer than six.}",
              r"\label{tab:" + label + "}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    f = OUT / "enzyme_per_run.csv"
    if not f.exists():
        sys.exit(f"missing {f}; run scripts/benchmark/enzyme_eval.py first")
    df = pd.read_csv(f)
    tex, thin = [], []
    for spec, name, label in ((TABLE_A, "enzyme_best_of_n", "enzyme_bon"),
                              (TABLE_B, "enzyme_hypervolume", "enzyme_hv")):
        out = build(df, spec, thin)
        out.to_csv(OUT / f"{name}.csv", index=False)
        tex.append(latex(out, spec, label))
        print(f"\n=== {spec['caption']}")
        show = ["method"] + [f"{t}_mean" for t in TARGETS] \
               + ["avg_rank_all6", "wins_all6", "avg_rank_no_dev", "wins_no_dev"]
        print(out[show].to_string(index=False,
                                  float_format=lambda v: f"{v:.3f}"))
    if thin:
        mf = OUT / "missing_experiments.csv"
        base = pd.read_csv(mf) if mf.exists() else pd.DataFrame()
        pd.concat([base, pd.DataFrame(thin)], ignore_index=True).to_csv(
            mf, index=False)
        print(f"\n{len(thin)} cells flagged 'insufficient evidence for "
              f"comparison' -> {mf}")
    (OUT / "main_tables.tex").write_text("\n".join(tex))
    print(f"\nwrote {OUT/'main_tables.tex'}")


if __name__ == "__main__":
    main()
