#!/usr/bin/env python3
"""Phase 5 section 7: main tables A and B from the retrospective evaluation.

Reads `retro_per_run.csv` and emits, for each of the two headline metrics,
one row per method and one column per target, plus average rank and win
count.  Ranks are computed on *seed means* within a target, because a method
with more seeds would otherwise occupy more rank slots.

Aggregation across targets is by rank and wins only.  Raw and normalised
activity are per-target affine rescalings with no shared unit, so an average
of a reward across proteins would not mean anything; `CROSS_ENZYME.md` makes
the same argument and this script holds to it.

Every aggregate is reported twice: over all six targets, and over the five
evaluation targets with the development target OXDA_RHOTO removed.

    ./env/bin/python scripts/baselines/cross_enzyme_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "baselines"

TARGET_ORDER = ["OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
                "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN"]
DEV_TARGET = "OXDA_RHOTO"

METHOD_ORDER = [
    "Uniform random sampling",
    "Pretrained generator",
    "Expected reward maximization",
    "Equal-weight scalarization",
    "Max@k / Best-of-N optimization",
    "Hypervolume fine-tuning",
    "Ours (preference-averaged best-of-N)",
]

METRICS = {
    "best_of_n": ("expected_max_activity_N10", "Expected Best-of-10 activity"),
    "hypervolume": ("expected_hypervolume_N10", "Expected Hypervolume@10"),
}


def build(df: pd.DataFrame, col: str) -> tuple[pd.DataFrame, dict]:
    """Seed-mean table (methods x targets) plus rank/win aggregates."""
    g = (df.groupby(["method", "target"])[col]
           .agg(["mean", "std", "count"]).reset_index())

    rows = []
    for m in METHOD_ORDER:
        row: dict = {"method": m}
        for t in TARGET_ORDER:
            sel = g[(g.method == m) & (g.target == t)]
            if sel.empty or pd.isna(sel["mean"].iloc[0]):
                row[t] = np.nan
                row[f"{t}_sd"] = np.nan
                row[f"{t}_n"] = 0
            else:
                row[t] = float(sel["mean"].iloc[0])
                sd = sel["std"].iloc[0]
                row[f"{t}_sd"] = float(sd) if pd.notna(sd) else 0.0
                row[f"{t}_n"] = int(sel["count"].iloc[0])
        rows.append(row)
    table = pd.DataFrame(rows).set_index("method")

    # --- ranks on seed means, per target (1 = best) --------------------
    ranks = table[TARGET_ORDER].rank(ascending=False, method="min")

    def agg(cols: list[str], label: str) -> dict:
        sub_r = ranks[cols]
        sub_v = table[cols]
        n_present = sub_v.notna().sum(axis=1)
        wins = (sub_r == 1).sum(axis=1)
        return {
            f"avg_rank_{label}": sub_r.mean(axis=1),
            f"wins_{label}": wins,
            f"n_targets_{label}": n_present,
        }

    for k, v in agg(TARGET_ORDER, "all6").items():
        table[k] = v
    for k, v in agg([t for t in TARGET_ORDER if t != DEV_TARGET],
                    "no_oxda").items():
        table[k] = v

    meta = {
        "metric_column": col,
        "n_methods": int(table[TARGET_ORDER].notna().any(axis=1).sum()),
        "targets": TARGET_ORDER,
        "development_target": DEV_TARGET,
        "ranking": "computed on per-target seed means; 1 = best",
    }
    return table, meta


def latex(table: pd.DataFrame, caption: str, label: str, col: str) -> str:
    """LaTeX booktabs version of a main table."""
    short = {"OXDA_RHOTO": "OXDA", "CP2C9_HUMAN": "CP2C9",
             "HXK4_HUMAN": "HXK4", "PTEN_HUMAN": "PTEN",
             "VKOR1_HUMAN": "VKOR1", "SRC_HUMAN": "SRC"}
    best = table[TARGET_ORDER].max()
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\begin{tabular}{l" + "c" * len(TARGET_ORDER) + r"cc}",
        r"\toprule",
        "Method & " + " & ".join(short[t] for t in TARGET_ORDER)
        + r" & Avg.\ rank & Wins \\",
        r"\midrule",
    ]
    for m in METHOD_ORDER:
        if m not in table.index:
            continue
        cells = []
        for t in TARGET_ORDER:
            v, sd, n = table.loc[m, t], table.loc[m, f"{t}_sd"], table.loc[m, f"{t}_n"]
            if pd.isna(v):
                cells.append(r"--")
            elif n > 1:
                s = f"{v:.4f}\\,$\\pm$\\,{sd:.4f}"
                cells.append(r"\textbf{" + s + "}" if np.isclose(v, best[t]) else s)
            else:
                s = f"{v:.4f}"
                cells.append(r"\textbf{" + s + "}" if np.isclose(v, best[t]) else s)
        name = m.replace("Ours (preference-averaged best-of-N)",
                         r"\textbf{Ours} (pref.-avg.\ best-of-$N$)")
        lines.append(f"{name} & " + " & ".join(cells)
                     + f" & {table.loc[m, 'avg_rank_all6']:.2f}"
                     + f" & {int(table.loc[m, 'wins_all6'])}/"
                       f"{int(table.loc[m, 'n_targets_all6'])} " + r"\\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    df = pd.read_csv(OUT / "retro_per_run.csv")
    tex_all = []
    for key, (col, title) in METRICS.items():
        sub = df[df[col].notna()].copy()
        table, meta = build(sub, col)
        path = OUT / f"cross_enzyme_{key}.csv"
        table.to_csv(path)
        print(f"\n=== {title} (predictor units; N=10) ===")
        show = table[TARGET_ORDER + ["avg_rank_all6", "wins_all6",
                                     "avg_rank_no_oxda", "wins_no_oxda"]]
        print(show.to_string(float_format=lambda v: f"{v:.4f}"))
        print(f"wrote {path.relative_to(REPO)}")

        cap = (f"{title} on the six-enzyme benchmark, in predictor units "
               r"($N=10$ screening budget, exact evaluation). "
               r"Mean\,$\pm$\,s.d.\ over training seeds; "
               r"a predictor gain is not a demonstrated biological gain. "
               r"`--' marks a method never trained on that target.")
        tex_all.append(latex(table, cap, f"tab:phase5-{key}", col))

    (OUT / "main_tables.tex").write_text("\n".join(tex_all))
    print(f"\nwrote {(OUT / 'main_tables.tex').relative_to(REPO)}")


if __name__ == "__main__":
    main()
