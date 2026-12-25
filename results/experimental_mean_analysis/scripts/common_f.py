"""Shared setup for Experiment F -- mechanisms of experimental *mean* transfer.

Experiment E asked where the gap between predicted and experimental
*discovery* (Best@N) comes from, and found the transfer of predicted gains to
be a budget phenomenon: strong at N = 1, gone by N = 10.  N = 1 is the mean.
So the one regime where post-training demonstrably moves the measured metric
is exactly the regime Experiment F is about, and the question becomes
mechanical rather than statistical:

    the experimental mean is LINEAR in the proposal distribution, so its
    change decomposes EXACTLY over any partition of the candidate space.

That is the whole analytical content of F1.  Writing q for the pretrained law
and p for a post-trained law, both restricted to the evaluation population and
renormalised, and v for the normalised measured activity,

    mean(p) - mean(q) = sum_i (p_i - q_i) v_i
                      = sum_r [ sum_{i in r} (p_i - q_i) v_i ]          (F1.1)

for any partition {r}.  No approximation, no interpolation, no Monte Carlo:
the candidate space is the 6916 enumerable single mutants and every law is a
complete categorical over it.  Compare Experiment E5, where the Best@N gap
needed a functional derivative because E[max] is *not* linear in p.

Everything here is retrospective.  No training job is launched, no checkpoint
is modified, no new candidate is generated.  The artifacts read are the ones
Experiments D and E already produced, at commit 1e29f19.

Reused without modification
---------------------------
``common_e`` (Experiment E) and through it ``common`` (Experiment D): the
label loader with its five-fold partition asserts, the fold-0 reward table,
the enumerated-distribution loader, the fixed measured min-max scale, and the
paired bootstrap that resamples observation *pairs* rather than the 6916
enumerated candidates.  Reimplementing any of them here would discard the
validation they already carry (verify_d.py, verify_e.py).

Independence, carried as a column and not a footnote
----------------------------------------------------
Class B (independent of the fold-0 reward predictor) and class D (previously
inspected during research) coincide exactly on this data: the only
reward-independent population is fold-0 test, which Experiment D already
reported on.  Per the brief, every analysis here is therefore labelled
EXPLORATORY.  ``P_MEASURED`` rows are additionally contaminated for the
predictor and are reported as contrast only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_E_SCRIPTS = Path(__file__).resolve().parents[2] / "experimental_transfer" / "scripts"
sys.path.insert(0, str(_E_SCRIPTS))
import common_e as E  # noqa: E402

# re-export the validated primitives
REPO = E.REPO
RESULTS = E.RESULTS
load_labels = E.load_labels
load_predictions = E.load_predictions
load_distribution = E.load_distribution
measured_scale = E.measured_scale
minmax = E.minmax
populations = E.populations
restrict = E.restrict
spearman = E.spearman
kendall_tau = E.kendall_tau
boot_ci = E.boot_ci
boot_ci_pair = E.boot_ci_pair
standardize = E.standardize
weighted_mean = E.weighted_mean
weighted_sd = E.weighted_sd
sha256_file = E.sha256_file
git_commit = E.git_commit
P_HELD = E.P_HELD
P_MEASURED = E.P_MEASURED
P_SEEN = E.P_SEEN
N_CANDIDATES = E.N_CANDIDATES
N_MEASURED = E.N_MEASURED
TARGET = E.TARGET

OUT = Path(__file__).resolve().parents[1]
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

PRETRAINED_RUN = E.PRETRAINED_RUN
UNIFORM_RUN = "uniform_reference"

N_REGIONS = 5
REGION_LABELS = ("Bottom 20%", "20-40%", "40-60%", "60-80%", "Top 20%")

# The matched headline comparison.  All four discovery objectives have a
# seed-matched triple at exactly eta = 100, 500 steps, lr = 1e-5, affine RWR,
# so Table 1 compares objectives with every other knob held fixed.  Experiment
# D's table only had matched triples for two of them; this is strictly a
# superset of it and reproduces its two shared rows.
#
# `preference_best_of_n` has a single seed at this setting and is reported
# separately rather than folded into a three-seed row.
METHODS: dict[str, list[str]] = {
    "uniform": [],                       # synthesised, not a trained run
    "pretrained": [PRETRAINED_RUN],
    "mean_activity": ["meanact_eta100", "meanact_eta100_seed43",
                      "meanact_eta100_seed44"],
    "best_of_n": ["bon_eta100_seed42", "bon_eta100_seed43", "bon_eta100_seed44"],
    "scalarized": ["scal_eta100", "scal_eta100_seed43", "scal_eta100_seed44"],
    "hypervolume": ["hv500_eta100_seed42", "hv500_eta100_seed43",
                    "hv500_eta100_seed44"],
}
METHOD_ORDER = ("uniform", "pretrained", "mean_activity", "best_of_n",
                "scalarized", "hypervolume")
METHOD_LABEL = {
    "uniform": "Uniform draw",
    "pretrained": "Pretrained",
    "mean_activity": "Mean reward",
    "best_of_n": "Best-of-N",
    "scalarized": "Scalarization",
    "hypervolume": "Hypervolume",
}

N_DECILES = 10
BOOT = 2000


def region_edges(v: np.ndarray, n_regions: int = N_REGIONS) -> np.ndarray:
    """Interior quantile cut points of `v`, shared by every method.

    The brief requires fixed boundaries shared across models.  They are
    quantiles of the *evaluation population* (not of any method's proposals),
    so a uniform draw puts exactly 1/n_regions in each region -- which
    verify.py asserts, and which makes every other row readable as a
    departure from uniform.
    """
    qs = np.arange(1, n_regions) / n_regions
    return np.quantile(np.asarray(v, dtype=np.float64), qs)


def region_of(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """0-based region index for each value, with ties resolved consistently.

    ``np.searchsorted(..., side='right')`` puts a value exactly on an edge
    into the region ABOVE the edge, uniformly for every method, so the regions
    are a genuine partition and (F1.1) sums exactly.  Measured DMS scores
    repeat, so this matters: an earlier float-comparison mask in Experiment E5
    silently dropped boundary points.
    """
    return np.searchsorted(edges, np.asarray(v, dtype=np.float64), side="right")


def write_table(df: pd.DataFrame, name: str) -> Path:
    """Full numerical precision in the CSV; manuscript rounding is separate."""
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / name
    df.to_csv(path, index=False, float_format="%.17g")
    print(f"wrote {path.relative_to(REPO)}  ({len(df)} rows)")
    return path


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


def cluster_boot_ci(groups: list[np.ndarray], stat, n_boot: int = BOOT,
                    seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI resampling whole CLUSTERS, not individual rows.

    The 322 frozen runs are not independent biological replicates: they share
    one reward table, one evaluation population and one set of measurements,
    and they come in families that differ only by seed.  Resampling runs
    individually would understate the uncertainty by pretending the families
    are independent.  This resamples families with replacement and recomputes
    the statistic on the pooled rows.

    `groups` is a list of index arrays, one per cluster.
    """
    rng = np.random.default_rng(seed)
    k = len(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, k, k)
        idx = np.concatenate([groups[j] for j in pick])
        try:
            vals.append(stat(idx))
        except Exception:
            continue
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    if vals.size == 0:
        return (np.nan, np.nan)
    return (float(np.quantile(vals, alpha / 2)),
            float(np.quantile(vals, 1 - alpha / 2)))
