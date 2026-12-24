"""Shared loaders and estimators for Experiment E (OXDA_RHOTO only).

Experiment E asks where the gap between *predicted* and *experimental*
discovery performance comes from.  It is entirely retrospective: every number
is computed from artifacts that already existed before this experiment, plus
enumerated distributions recomputed from frozen checkpoints by a deterministic
forward pass (no sampling, no optimisation, no training).

This module deliberately reuses Experiment D's verified primitives rather than
reimplementing them -- in particular ``exact_expected_max``, whose CDF form was
validated against ``metrics.exact_expected_max`` and against Monte Carlo in
``verify_d.py``.  Reimplementing it here would discard that validation.

Observation classes
-------------------
The brief requires four classes to be distinguished and NOT treated as
interchangeable:

A. used by the reward predictor      -- fold-0 train + val (n = 5109)
B. independent of the reward         -- fold-0 test      (n = 1278)
C. independent of ALL ensemble members -- empty (n = 0); the five folds'
   test sets partition the measured set, so every measured variant is in the
   training data of four of the five folds
D. previously inspected in research  -- fold-0 test, via Experiment D

B and D coincide exactly.  That is the central methodological limitation of
this study and it is carried through every table as a column, not a footnote:
analyses on fold-0 test are *exploratory* in the strict sense, because
Experiment D already reported results on this split.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
RESULTS = REPO / "results"
OUT = Path(__file__).resolve().parents[1]
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

# Enumerated distributions recomputed from frozen snapshots live OFF-REPO.
# They carry per-variant predictor scores, which are the collaborator's
# unpublished output and must never be committed.
CACHE = Path("/work/zp70/enzyme_e_cache")

# Reuse Experiment D's validated primitives.
sys.path.insert(0, str(RESULTS / "uncertainty" / "scripts"))
import common as D  # noqa: E402

exact_expected_max = D.exact_expected_max
weighted_mean = D.weighted_mean
weighted_sd = D.weighted_sd
weighted_spearman = D.weighted_spearman
load_labels = D.load_labels
load_predictions = D.load_predictions
load_distribution = D.load_distribution
measured_scale = D.measured_scale
minmax = D.minmax
sha256_file = D.sha256_file

TARGET = D.TARGET
SEQ_LENGTH = D.SEQ_LENGTH
N_CANDIDATES = D.N_CANDIDATES
N_MEASURED = D.N_MEASURED
REWARD_FOLD = D.REWARD_FOLD

P_HELD = "fold0_test"
P_MEASURED = "all_measured"
P_SEEN = "fold0_train_val"   # class A, for explicit contamination contrast

# Screening-budget grid.  Identical to Experiment D's so the two studies'
# numbers are directly comparable.
N_GRID = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000)
PRIMARY_N = 10

# The trajectory runs: the only OXDA runs that kept numbered snapshots.
# All are hypervolume / eta=60 / 500 steps, so trajectory conclusions are
# conditional on that objective and that reward strength.
TRAJECTORY_RUNS = {
    "hv_ref_fixed": ("fixed", 42),
    "hv_ref_fixed_seed43": ("fixed", 43),
    "hv_ref_fixed_seed44": ("fixed", 44),
    "hv_ref_onpolicy": ("onpolicy", 42),
    "hv_ref_onpolicy_seed43": ("onpolicy", 43),
    "hv_ref_onpolicy_seed44": ("onpolicy", 44),
    "hv_ref_periodic100": ("periodic100", 42),
    "hv_ref_periodic25": ("periodic25", 42),
}
TRAJECTORY_STEPS = (0, 100, 200, 300, 400, 500)

PRETRAINED_RUN = "full_base_esm2"


# --------------------------------------------------------------------------
# populations


def populations(labels: pd.DataFrame, dist_index: pd.Index) -> dict:
    """Evaluation populations as boolean masks over the candidate index.

    Every population is defined once, from the labels and split files, and
    reused for every method and every checkpoint.  The brief requires
    identical evaluation populations across methods; building them here once
    and asserting the index alignment is how that is enforced.
    """
    measured = labels.index
    assert measured.isin(dist_index).all(), "a measured variant is unreachable"
    held = labels.index[labels.split_fold0 == "test"]
    seen = labels.index[labels.split_fold0.isin(["train", "val"])]
    assert len(held) == 1278, len(held)
    assert len(seen) == 5109, len(seen)
    assert len(set(held) & set(seen)) == 0
    return {
        P_HELD: held,
        P_MEASURED: measured,
        P_SEEN: seen,
    }


def restrict(dist: pd.DataFrame, idx: pd.Index) -> tuple[np.ndarray, float]:
    """Probability vector restricted to `idx` and renormalised, plus coverage.

    Coverage is the mass the restriction discards' complement -- i.e. the
    probability that a single draw from the learned distribution lands in the
    evaluation population at all.  Experimental metrics are conditional on
    that event, so coverage travels with every experimental number.
    """
    p = dist.loc[idx, "prob_joint"].to_numpy(dtype=np.float64)
    cov = float(p.sum())
    assert cov > 0
    return p / cov, cov


# --------------------------------------------------------------------------
# statistics


def kendall_tau(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from scipy.stats import kendalltau
    r = kendalltau(x, y)
    return float(r.statistic), float(r.pvalue)


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def boot_ci(x: np.ndarray, stat, n_boot: int = 2000, seed: int = 0,
            alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for a statistic of one sample.

    Used for correlations and subgroup means where the only randomness we can
    resample over is the finite set of measured observations.  Seeds are fixed
    so the exported numbers are reproducible.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = stat(x[rng.integers(0, n, n)])
    return (float(np.quantile(vals, alpha / 2)),
            float(np.quantile(vals, 1 - alpha / 2)))


def boot_ci_pair(x: np.ndarray, y: np.ndarray, stat, n_boot: int = 2000,
                 seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for a statistic of a paired sample.

    Resamples observation *pairs*, which keeps the dependence between a
    variant's prediction and its measurement intact.  Enumerated candidates
    are not independent replicates of anything, so this resamples measured
    observations only -- never the 6916 enumerated candidates.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    assert len(y) == n
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        vals[b] = stat(x[i], y[i])
    return (float(np.quantile(vals, alpha / 2)),
            float(np.quantile(vals, 1 - alpha / 2)))


def standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(ddof=1)
    return (x - x.mean()) / (sd if sd > 0 else 1.0)


# --------------------------------------------------------------------------
# distribution-level diagnostics


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) in nats over the enumerated candidate space.

    Both arguments are complete categorical laws over the same 19L support, so
    this is exact.  q is the pretrained law, which is strictly positive
    everywhere in practice; the assert guards the one case that would make the
    divergence undefined.
    """
    p = np.asarray(p, dtype=np.float64); q = np.asarray(q, dtype=np.float64)
    p = p / p.sum(); q = q / q.sum()
    assert (q[p > 0] > 0).all(), "support of p escapes support of q"
    m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum())


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64); q = np.asarray(q, dtype=np.float64)
    return float(0.5 * np.abs(p / p.sum() - q / q.sum()).sum())


def entropy_nats(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum()
    m = p > 0
    return float(-(p[m] * np.log(p[m])).sum())


def effective_support(p: np.ndarray) -> float:
    """exp(H) -- the number of candidates the law behaves as if it spreads over."""
    return float(np.exp(entropy_nats(p)))


# --------------------------------------------------------------------------
# provenance


def git_commit() -> dict:
    def run(*a):
        return subprocess.run(a, cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"),
            "remote": run("git", "remote", "get-url", "origin"),
            "dirty": bool(run("git", "status", "--porcelain"))}


def write_table(df: pd.DataFrame, name: str) -> Path:
    """Write a table at full precision; manuscript rounding happens in LaTeX."""
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / name
    df.to_csv(path, index=False, float_format="%.17g")
    print(f"wrote {path.relative_to(REPO)}  ({len(df)} rows)")
    return path
