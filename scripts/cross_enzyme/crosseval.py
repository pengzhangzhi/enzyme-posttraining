#!/usr/bin/env python3
"""Target-agnostic evaluation for the cross-enzyme benchmark.

Generic code only.  Everything target-specific lives in `targets.py`; the
metric implementations themselves are reused unchanged from the repository's
`metrics.py`, so a number computed here and a number from Phase 1-3 come from
exactly the same estimator.

Invariants held constant across targets, as the brief requires:

* **Screening budget** `N = 10` by default, identical for every method and
  every target.
* **Metric definitions** exact wherever the full categorical law is
  available: `exact_expected_max` for best-of-N, `exact_expected_hypervolume`
  for the 2-D case.  A Monte Carlo value is never silently substituted for an
  exact one -- `hypervolume_is_exact` records which was used, and the exact
  routine returning `None` (grid too large) is reported, not filled in.
* **Property normalization** fixed min-max bounds taken from the target's own
  complete 19L reward table and stored in its meta.json, never recomputed per
  batch and never shared across targets.
* **Checkpoint comparison protocol** one fixed checkpoint per (target,
  method), compared at a common step.

What must NOT be done with these numbers, and why the loader refuses to help:
scores are log-ratios with no physical unit, comparable by rank only within
one column of one protein.  Normalized values are on [0, 1] per target but
that is a per-target affine rescaling, not a shared scale, so averaging a raw
or normalized activity across targets is meaningless.  Aggregation is by rank
and by win/loss counts only (`aggregate.py`).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402
from targets import TARGETS, Target  # noqa: E402

DEFAULT_N = 10
DEFAULT_N_VALUES = (1, 5, 10, 20, 50)


@dataclass
class RewardLandscape:
    """A target's complete single-mutant reward table."""
    target: Target
    table: pd.DataFrame
    meta: dict
    path: Path

    @property
    def n_mutations(self) -> int:
        return len(self.table)

    def normalized(self, props: list[str] | None = None) -> torch.Tensor:
        props = props or list(self.target.labels)
        cols = [f"{p}_normalized" for p in props]
        missing = [c for c in cols if c not in self.table.columns]
        if missing:
            raise KeyError(f"{self.target.name}: missing columns {missing}")
        return torch.tensor(self.table[cols].to_numpy().copy(), dtype=torch.float64)

    def activity(self) -> torch.Tensor:
        return self.normalized([self.target.labels[self.target.activity_index]])[:, 0]

    def activity_raw(self) -> torch.Tensor:
        """Activity in the predictor's own log-ratio units.

        Normalization is a per-target affine map, so raw and normalized give
        identical rankings, wins and losses; both are reported only so the
        OXDA rows stay comparable with the Phase 1-3 tables, which are in raw
        units. Raw values are NEVER comparable across targets.
        """
        col = self.target.labels[self.target.activity_index]
        return torch.tensor(self.table[col].to_numpy(), dtype=torch.float64)

    def pair(self) -> torch.Tensor:
        """(activity, secondary) in that order, for the 2-D hypervolume."""
        t = self.target
        if t.secondary_index is None:
            raise ValueError(f"{t.name} has no paired secondary property")
        return self.normalized([t.labels[t.activity_index],
                                t.labels[t.secondary_index]])


def load_landscape(target: str, rewards_dir: Path, fold: int = 0) -> RewardLandscape:
    """Load a target's reward table and its provenance metadata.

    OXDA keeps its table in `data/` from Phase 1; the additional targets are
    written to `results/cross_enzyme/rewards/`.  Both are accepted so that the
    development target is evaluated by exactly this code path too.
    """
    t = TARGETS[target]
    candidates = [
        (rewards_dir / f"{target}_predictions_fold{fold}.csv",
         rewards_dir / f"{target}_predictions_fold{fold}.meta.json"),
        (REPO / "data" / f"predictions_fold{fold}.csv",
         REPO / "data" / f"predictions_fold{fold}.meta.json"),
    ]
    for csv, meta_p in candidates:
        if csv.exists() and meta_p.exists():
            meta = json.loads(meta_p.read_text())
            if meta.get("target") != target:
                continue
            table = pd.read_csv(csv)
            for lab in t.labels:
                if f"{lab}_normalized" not in table.columns:
                    raise KeyError(
                        f"{csv} lacks {lab}_normalized; the reward table does "
                        f"not match the registry for {target}")
            return RewardLandscape(t, table, meta, csv)
    raise FileNotFoundError(
        f"no reward table for {target}; looked for "
        + " and ".join(str(c[0]) for c in candidates))


def load_distribution(run_dir: Path, landscape: RewardLandscape) -> torch.Tensor:
    """The generator's categorical law over the mutation space.

    Aligned to the reward table by mutation id, so a run exported in a
    different row order cannot silently mismatch its rewards.
    """
    f = run_dir / "mutation_distribution.csv"
    if not f.exists():
        raise FileNotFoundError(f"{run_dir.name}: no mutation_distribution.csv")
    d = pd.read_csv(f)
    for c in ("mutation", "prob_joint"):
        if c not in d.columns:
            raise KeyError(f"{f}: missing column {c}")
    if d["prob_joint"].isna().any():
        raise ValueError(f"{f}: missing probabilities; refusing to treat as zero")
    merged = landscape.table[["mutation"]].merge(
        d[["mutation", "prob_joint"]], on="mutation", how="left")
    if merged["prob_joint"].isna().any():
        n = int(merged["prob_joint"].isna().sum())
        raise ValueError(
            f"{run_dir.name}: {n} of {len(merged)} reward-table mutations have "
            "no probability in the exported distribution; refusing to pad with "
            "zeros.")
    p = torch.tensor(merged["prob_joint"].to_numpy(), dtype=torch.float64)
    total = float(p.sum())
    if not (0.99 < total < 1.01):
        raise ValueError(f"{run_dir.name}: probabilities sum to {total:.6f}")
    return p / total


def evaluate(probs: torch.Tensor, landscape: RewardLandscape,
             n_values=DEFAULT_N_VALUES, reference_point=(0.0, 0.0)) -> dict:
    """Every cross-target metric for one generator on one target."""
    t = landscape.target
    act = landscape.activity()
    out: dict = {
        "target": t.name,
        "n_mutations": landscape.n_mutations,
        "activity_property": t.labels[t.activity_index],
        "mean_activity": metrics.expected_reward(probs, act),
    }
    act_raw = landscape.activity_raw()
    out["mean_activity_raw"] = metrics.expected_reward(probs, act_raw)
    for n in n_values:
        out[f"expected_max_activity_N{n}"] = metrics.exact_expected_max(probs, act, n)
        out[f"expected_max_activity_raw_N{n}"] = metrics.exact_expected_max(
            probs, act_raw, n)
    out["best_of_n_is_exact"] = True

    if t.secondary_index is not None:
        pair = landscape.pair()
        hv = metrics.exact_expected_hypervolume_multi(
            probs, pair, list(n_values), reference_point=reference_point)
        if hv is None:
            # The exact grid was refused as too large.  Report that rather
            # than quietly substituting a Monte Carlo estimate.
            out["hypervolume_is_exact"] = False
            for n in n_values:
                out[f"expected_hypervolume_N{n}"] = None
        else:
            out["hypervolume_is_exact"] = True
            for n in n_values:
                out[f"expected_hypervolume_N{n}"] = hv[n]
        out["secondary_property"] = t.labels[t.secondary_index]
        out["mean_secondary"] = metrics.expected_reward(
            probs, pair[:, 1])
    else:
        out["hypervolume_is_exact"] = None

    ent = metrics.entropy_metrics(probs.reshape(1, -1))
    out["joint_entropy_nats"] = ent.get("joint_entropy_nats")
    return out
