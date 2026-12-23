"""Shared loaders for Experiment D (OXDA_RHOTO only).

Experiment D asks whether accounting for predictor uncertainty improves
discovery measured against *experimental* ground truth.  Everything here is a
retrospective read of existing artifacts: no model is loaded and nothing is
sampled.

Three facts set up the whole analysis and are asserted, not assumed:

1.  Every OXDA post-training run used ``data/predictions_fold0.csv`` as its
    reward -- a single MultiFit fold-0 checkpoint, NOT the 5-fold ensemble.
2.  That fold-0 predictor was fitted on 4087 train + 1022 val measured
    variants.  Only fold 0's 1278 *test* variants are held out with respect to
    the reward the generators actually optimised.
3.  The 5 folds' test sets exactly partition the 6387 measured variants, so
    each measured variant is held out by exactly one fold and is in the
    training data of the other four.  There is therefore NO measured variant
    for which the across-fold spread is an out-of-sample disagreement.

Consequences, which the rest of the code is built around:

*   The only unbiased experimental evaluation population is fold 0's test set
    (``P_HELD``).  Everything computed on all measured variants
    (``P_MEASURED``) is optimistically biased for the reward predictor and is
    reported as a contrast, never as the headline.
*   Experimental metrics are conditional on a candidate being measured.  The
    conditional distribution is the learned distribution restricted to the
    evaluation population and renormalised; the mass that renormalisation
    discards is reported alongside every number as measurement coverage.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
RESULTS = REPO / "results"
OUT = Path(__file__).resolve().parents[1]
FIGURES = OUT / "figures"

TARGET = "OXDA_RHOTO"
SEQ_LENGTH = 364
N_CANDIDATES = 19 * SEQ_LENGTH  # 6916
N_MEASURED = 6387
REWARD_FOLD = 0
CHECKPOINT_STEP = 500
MATCHED_SEEDS = (42, 43, 44)
PRIMARY_N = 10
N_GRID = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000)

# Experiment D's comparison of interest.  `uncertainty_best_of_n` has no
# entry: no such objective exists in objectives.py and no run was ever trained
# with one.  Its absence is a finding, so it is declared here explicitly
# rather than silently omitted.
RUNS: dict[str, list[tuple[str, int]]] = {
    "uniform_reference": [],  # synthesised, not a trained run
    "pretrained": [("full_base_esm2", 42)],
    "mean_activity": [("meanact_eta100", 42),
                      ("meanact_eta100_seed43", 43),
                      ("meanact_eta100_seed44", 44)],
    "best_of_n": [("bon_eta100_seed42", 42),
                  ("bon_eta100_seed43", 43),
                  ("bon_eta100_seed44", 44)],
    "uncertainty_best_of_n": [],
}
METHOD_ORDER = ("uniform_reference", "pretrained", "mean_activity", "best_of_n",
                "uncertainty_best_of_n")
METHOD_LABEL = {
    "uniform_reference": "Uniform draw (reference)",
    "pretrained": "Pretrained",
    "mean_activity": "Expected reward",
    "best_of_n": "Standard Best-of-N",
    "uncertainty_best_of_n": "Bayesian Best-of-N",
}

# Evaluation populations.
P_HELD = "fold0_test"       # unbiased w.r.t. the reward predictor
P_MEASURED = "all_measured"  # contaminated: 5109/6387 seen by the reward
POPULATIONS = (P_HELD, P_MEASURED)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# data


def load_labels() -> pd.DataFrame:
    """Measured labels plus every fold's split assignment, one row per variant.

    Asserts that the five per-fold label files agree on both the variant set
    and the label values, and that the five test sets partition the measured
    set.  If either fails the premise of the experiment is broken and we stop.
    """
    frames = {}
    for k in range(5):
        df = pd.read_csv(DATA / f"measured_labels_fold{k}.csv")
        df = df.rename(columns={f"fold{k}_split": f"split_fold{k}"})
        frames[k] = df.set_index("mutation").sort_index()

    base = frames[0]
    for k in range(1, 5):
        assert frames[k].index.equals(base.index), f"fold{k} variant set differs"
        for col in ("activity_measured", "expression_measured"):
            assert np.allclose(frames[k][col].to_numpy(), base[col].to_numpy()), \
                f"fold{k} {col} differs"

    out = base[["activity_measured", "expression_measured"]].copy()
    for k in range(5):
        out[f"split_fold{k}"] = frames[k][f"split_fold{k}"]

    tests = [set(out.index[out[f"split_fold{k}"] == "test"]) for k in range(5)]
    union = set().union(*tests)
    assert len(union) == len(out), "fold test sets do not cover the measured set"
    assert sum(len(t) for t in tests) == len(union), "fold test sets overlap"
    assert len(out) == N_MEASURED, f"expected {N_MEASURED} measured variants"

    # The fold that held each variant out -- used for the cross-validated
    # held-out prediction vector in the calibration analysis.
    holdout = pd.Series(index=out.index, dtype="int64")
    for k in range(5):
        holdout[out[f"split_fold{k}"] == "test"] = k
    out["holdout_fold"] = holdout
    assert out.holdout_fold.notna().all()
    return out


def load_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(fold-0 reward table, 5-fold ensemble table), both indexed by mutation."""
    p0 = pd.read_csv(DATA / f"predictions_fold{REWARD_FOLD}.csv")
    ens = pd.read_csv(DATA / "predictions_ensemble.csv")
    assert len(p0) == len(ens) == N_CANDIDATES
    p0 = p0.set_index("mutation").sort_index()
    ens = ens.set_index("mutation").sort_index()
    assert p0.index.equals(ens.index)
    # The fold-0 columns of the ensemble table must be the fold-0 table, else
    # the two artifacts disagree about what fold 0 predicted.
    for prop in ("activity", "expression"):
        assert np.allclose(ens[f"{prop}_fold{REWARD_FOLD}"].to_numpy(),
                           p0[prop].to_numpy()), f"{prop} fold0 mismatch"
    return p0, ens


def load_distribution(run_name: str) -> pd.DataFrame:
    """A run's exact enumerated distribution over the 19L candidate space."""
    path = RESULTS / run_name / "mutation_distribution.csv"
    df = pd.read_csv(path).set_index("mutation").sort_index()
    assert len(df) == N_CANDIDATES, f"{run_name}: {len(df)} rows"
    return df


def measured_scale(labels: pd.DataFrame) -> dict:
    """Fixed min-max bounds for the measured activity, shared by all methods.

    Computed once over all 6387 measured variants and reused for every method
    and every evaluation population, so normalised experimental numbers are
    comparable across the table.  Reported in provenance because these are
    published ProteinGym DMS values, not collaborator predictor output.
    """
    a = labels["activity_measured"].to_numpy(dtype=np.float64)
    e = labels["expression_measured"].to_numpy(dtype=np.float64)
    return {"activity_measured_min": float(a.min()),
            "activity_measured_max": float(a.max()),
            "expression_measured_min": float(e.min()),
            "expression_measured_max": float(e.max()),
            "n": int(a.size),
            "source": "ProteinGym, Vanella et al. 2023 (published DMS)"}


def minmax(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (x - lo) / (hi - lo + 1e-8)


# --------------------------------------------------------------------------
# exact estimators over a finite candidate space
#
# Every run's distribution is a complete categorical over the 19L candidates,
# so these are exact, not Monte Carlo.


def exact_expected_max(p: np.ndarray, v: np.ndarray, n: int) -> float:
    """E[max of v over n i.i.d. draws from p], exactly.

    Order-statistic form: sort the distinct values ascending, let F_k be the
    CDF P(V <= v_k), then since the n draws are independent
        P(max <= v_k) = F_k^n   and   E[max] = sum_k v_k * (F_k^n - F_{k-1}^n)
    with F_0 = 0.  Ties are handled by grouping equal values, which matters
    here because measured DMS scores repeat.

    Checked against metrics.exact_expected_max and against Monte Carlo in
    verify_d.py; an earlier version of this function used the survival
    function in place of the CDF and was wrong.
    """
    p = np.asarray(p, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    assert p.shape == v.shape
    tot = p.sum()
    assert tot > 0
    p = p / tot
    order = np.argsort(v, kind="mergesort")
    v_s, p_s = v[order], p[order]
    # group ties
    starts = np.flatnonzero(np.r_[True, v_s[1:] != v_s[:-1]])
    vals = v_s[starts]
    mass = np.add.reduceat(p_s, starts)
    cdf = np.clip(np.cumsum(mass), 0.0, 1.0)
    cdf[-1] = 1.0
    prev = np.r_[0.0, cdf[:-1]]
    return float((vals * (cdf ** n - prev ** n)).sum())


def weighted_mean(p: np.ndarray, v: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    return float((p / p.sum() * np.asarray(v, dtype=np.float64)).sum())


def weighted_sd(p: np.ndarray, v: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum()
    v = np.asarray(v, dtype=np.float64)
    m = float((p * v).sum())
    return float(np.sqrt(max((p * (v - m) ** 2).sum(), 0.0)))


def weighted_spearman(p: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Probability-weighted rank correlation.

    Ranks come from the unweighted candidate population (so the ranking is a
    property of the evaluation population, not of the method); the correlation
    between those ranks is then weighted by the learned probabilities.  This
    answers "over the variants this method actually proposes, do predictions
    and measurements agree in order?".
    """
    from scipy.stats import rankdata
    rx = rankdata(x)
    ry = rankdata(y)
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum()
    mx, my = (p * rx).sum(), (p * ry).sum()
    cov = (p * (rx - mx) * (ry - my)).sum()
    sx = np.sqrt((p * (rx - mx) ** 2).sum())
    sy = np.sqrt((p * (ry - my) ** 2).sum())
    if sx <= 0 or sy <= 0:
        return float("nan")
    return float(cov / (sx * sy))


def git_commit() -> dict:
    import subprocess
    def run(*args):
        return subprocess.run(args, cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"),
            "remote": run("git", "remote", "get-url", "origin"),
            "dirty": bool(run("git", "status", "--porcelain"))}
