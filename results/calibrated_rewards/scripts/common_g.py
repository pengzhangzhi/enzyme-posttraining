"""Experiment G shared primitives: data roles, calibration maps, uncertainty.

Experiment G asks whether *calibrating* an imperfect reward model -- replacing
the raw predicted score with an estimate of the conditional mean measured
outcome -- yields a better learning signal for post-training than the raw
score.

Everything here builds on the validated loaders of Experiments D/E/F
(`results/uncertainty/scripts/common.py`), which are imported rather than
reimplemented so that the candidate space, the measured-label scale and the
evaluation populations are bit-identical across experiments.

Data roles (see PROTOCOL.md, written before any evaluation number was read)
--------------------------------------------------------------------------
The MultiFit predictor was fit five times under
``KFold(n_splits=5, shuffle=True, random_state=0)`` over the 6387 measured
variants.  The five test sets therefore *partition* the measured set, which
gives every measured variant exactly one fold for which its label was never
seen.  That yields three disjoint roles:

``FIT``          each fold's own train+val (5109 variants) -- collaborator's
                 reward-model fitting data.  Never used here for calibration.
``DEV``          the union of the fold-1..4 test sets (5109 variants), each
                 scored by *the fold that held it out*.  Out-of-sample
                 predictions throughout.  Used for reward-model
                 characterisation (G1), calibration fitting and method
                 selection (G2), and nothing else.
``EVAL``         the fold-0 test set (1278 variants), scored by the fold-0
                 predictor -- the reward table every post-training run in this
                 repository actually optimises.  Out-of-sample for that
                 predictor.  DEV and EVAL are disjoint by construction, so no
                 calibration map ever sees an EVAL label.

DEV is exactly fold-0's train+val, so the *fold-0* predictor has memorised it
(rho = 0.798 there vs 0.551 on EVAL).  That is why DEV is scored with
out-of-fold predictions instead: the calibration map is fit only on
predictions that were out-of-sample for the model that produced them.

Exploratory vs confirmatory
---------------------------
EVAL is the fold-0 test set, which Experiments D/E/F already inspected.  It is
therefore *not* virgin data and every number computed on it is labelled
exploratory, exactly as in Experiment F.  No genuinely untouched measured
population exists for a fold-0-reward generator: for predictor fold k the only
out-of-sample variants are fold-k's test set, so "calibrate out-of-sample" and
"evaluate out-of-sample" compete for the same 1278 rows unless the calibration
is transferred across folds -- which is what G does.  The mitigation is
procedural, not statistical: every method and hyperparameter is fixed on DEV
and recorded in PROTOCOL.md before the EVAL tables are generated.

Scale conventions
-----------------
* ``s`` -- predicted activity score, *standardised within its own prediction
  table* (subtract the mean and divide by the sd of that fold's full 6916-row
  candidate table).  The five folds' raw score scales differ by up to 17% in
  sd, so pooling raw scores across folds would mis-weight folds 2 and 4.
  Standardising is a positive affine map, hence invisible to training (see
  below), and makes a map fit on DEV directly applicable to the fold-0 table.
* ``v`` -- measured activity on the min-max scale of Experiments D/E/F, fixed
  once over all 6387 measured variants.  These are published ProteinGym
  (Vanella et al. 2023) values.

The affine-invariance that drives the whole design
--------------------------------------------------
`train.py` forms per-sample weights as ``1 + eta * minmax_norm(g)`` where
``minmax_norm`` rescales the marginal reward to [0, 1] *within the batch*, and
for the mean-activity objective ``g`` is the reward itself.  Composing with any
positive affine map ``r -> a*r + b`` (a > 0) leaves ``minmax_norm(g)``
unchanged, so it leaves the training weights, and hence the entire trajectory,
*exactly* unchanged.  Consequences used throughout Experiment G:

1. "Original reward" and "linear calibration" are the same post-training
   method.  Linear calibration is a null control whose effect is provably
   zero, not merely small -- a positive control for the pipeline.
2. Only the *shape* of a calibration map matters, never its location or scale.
   Calibration quality must therefore be scored modulo positive affine maps,
   which is what `affine_optimal_mse` does.
3. Reward normalisation inside `RewardTable` recomputes min-max bounds from
   whatever table it is handed, so writing a calibrated table and pointing
   `predictions_csv` at it needs no change to the training code.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS_G = HERE.parent
REPO = RESULTS_G.parents[1]
DATA = REPO / "data"
TABLES = RESULTS_G / "tables"
FIGURES = RESULTS_G / "figures"

# Reuse the validated Experiment F primitives (F -> E -> D, one chain).
_F_SCRIPTS = REPO / "results" / "experimental_mean_analysis" / "scripts"
if str(_F_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_F_SCRIPTS))
import common_f as F  # noqa: E402

load_labels = F.load_labels
load_predictions = F.load_predictions
load_distribution = F.load_distribution
measured_scale = F.measured_scale
minmax = F.minmax
populations = F.populations
restrict = F.restrict
spearman = F.spearman
boot_ci = F.boot_ci
boot_ci_pair = F.boot_ci_pair
weighted_mean = F.weighted_mean
weighted_sd = F.weighted_sd
region_edges = F.region_edges
region_of = F.region_of
sha256_file = F.sha256_file
git_commit = F.git_commit

P_HELD = F.P_HELD
P_MEASURED = F.P_MEASURED

N_CANDIDATES = 6916
N_MEASURED = 6387
REWARD_FOLD = 0
PRETRAINED_RUN = F.PRETRAINED_RUN

# Data roles.  DEV_FOLDS are the predictor folds whose test sets form DEV.
EVAL_FOLD = 0
DEV_FOLDS = (1, 2, 3, 4)
N_DEV = 5109
N_EVAL = 1278

BOOT = 2000
SEED = 20261224

# ---------------------------------------------------------------- data roles


def fold_splits() -> pd.DataFrame:
    """One column per fold giving that fold's train/val/test assignment."""
    lab = load_labels()
    cols = [f"split_fold{k}" for k in range(5)]
    missing = [c for c in cols if c not in lab.columns]
    assert not missing, f"load_labels() lost {missing}"
    return lab[cols]


def oof_scores() -> pd.DataFrame:
    """Out-of-fold predicted activity for every measured variant.

    Each variant is scored by the single fold whose test set contains it, so
    every score here was produced by a model that never saw that variant's
    label.  Scores are standardised within their own fold's 6916-row candidate
    table (a positive affine map, invisible to training) so that the five folds
    share one scale.

    Returns a frame indexed by mutation with columns
    ``fold`` (the holding fold), ``score_raw``, ``score`` (standardised),
    ``role`` ("dev"/"eval") and ``v`` (min-max measured activity).
    """
    lab = load_labels()
    sp = fold_splits()

    # Per-fold standardisation constants come from the *full candidate table*,
    # not from the measured subset, so they are reward-side quantities only.
    _, full = load_predictions()
    stats = {}
    for k in range(5):
        x = full[f"activity_fold{k}"].to_numpy(dtype=np.float64)
        assert x.size == N_CANDIDATES
        stats[k] = (float(x.mean()), float(x.std(ddof=0)))

    idx = lab.index
    fold = np.full(len(idx), -1, dtype=int)
    raw = np.full(len(idx), np.nan)
    for k in range(5):
        m = (sp.loc[idx, f"split_fold{k}"] == "test").to_numpy()
        assert fold[m].max(initial=-1) == -1, "fold test sets overlap"
        fold[m] = k
        raw[m] = full.loc[idx, f"activity_fold{k}"].to_numpy(dtype=np.float64)[m]
    assert (fold >= 0).all(), "some measured variant is in no fold's test set"
    assert np.isfinite(raw).all()

    mu = np.array([stats[k][0] for k in fold])
    sd = np.array([stats[k][1] for k in fold])
    sc = measured_scale(load_labels())
    out = pd.DataFrame(
        {
            "fold": fold,
            "score_raw": raw,
            "score": (raw - mu) / sd,
            "role": np.where(fold == EVAL_FOLD, "eval", "dev"),
            "v": minmax(
                lab["activity_measured"].to_numpy(dtype=np.float64),
                sc["activity_measured_min"],
                sc["activity_measured_max"],
            ),
        },
        index=idx,
    )
    assert int((out.role == "dev").sum()) == N_DEV
    assert int((out.role == "eval").sum()) == N_EVAL
    return out


def eval_fold_scores() -> pd.DataFrame:
    """Fold-0 predicted activity for the whole candidate table, standardised.

    This is the reward every post-training run in the repository optimises.
    The standardisation uses the fold-0 table's own mean/sd, matching
    `oof_scores`, so a map fit on DEV applies directly.
    """
    p0, _ = load_predictions()
    x = p0["activity"].to_numpy(dtype=np.float64)
    assert x.size == N_CANDIDATES
    return pd.DataFrame({"score_raw": x, "score": (x - x.mean()) / x.std(ddof=0)},
                        index=p0.index)


# ------------------------------------------------------------- calibration

#: The six representations fixed in PROTOCOL.md before any result was seen.
#: The pre-registered selection rule of §5 draws only from these.
METHODS = ("original", "linear", "binary", "binned", "isotonic", "lsc")

#: Added *after* the §5 literature review, and excluded from the selection
#: rule for that reason.  `lsc` as pre-registered grid-searches a reference and
#: a scale, but Wang et al. (arXiv:2402.00742, Theorem 1) specify neither:
#: their transform is exactly ``log sigmoid(r - r_ref)`` -- no scale -- with
#: ``r_ref`` the 85th percentile of the *base distribution's* reward.  This arm
#: implements that recipe literally, with the base distribution being the
#: pretrained generator's proposal over the candidate table.
METHODS_POST = METHODS + ("lsc_paper",)

METHOD_LABELS = {
    "original": "Original reward",
    "linear": "Linear calibration",
    "binary": "Binary reward",
    "binned": "Binned calibration",
    "isotonic": "Isotonic calibration",
    "lsc": "LSC transformation (fitted)",
    "lsc_paper": "LSC transformation (as published)",
}

#: Wang et al.'s stated default reference quantile.
LSC_PAPER_QUANTILE = 0.85

N_BINS = 10          # pre-registered: deciles of the DEV score distribution
BINARY_QUANTILE = 0.5  # pre-registered: DEV median score


def _lsc(s: np.ndarray, ref: float, scale: float) -> np.ndarray:
    """Log-sigmoid-centred transform of Wang et al. (arXiv:2402.00742).

    ``u(r) = log sigmoid((r - ref) / scale)``.  Concave and increasing, so it
    is a *diminishing-returns* reward: the gain from improving an already-good
    candidate shrinks, while the penalty for a bad one keeps growing.  In the
    source paper ``ref`` is a reference-response reward, chosen there so that
    the transform is near zero for a typical good response; here ``ref`` is
    fit on DEV (see `fit_calibrators`).
    """
    z = (s - ref) / scale
    # log sigmoid(z) computed stably.
    return -np.logaddexp(0.0, -z)


def fit_calibrators(s: np.ndarray, v: np.ndarray) -> dict:
    """Fit every reward representation on (standardised score, measured value).

    Each returned entry maps a standardised score array to a reward array.
    Only the *shape* of each map is identified (see the module docstring), so
    nothing here tries to match the location or scale of ``v``.
    """
    from sklearn.isotonic import IsotonicRegression

    s = np.asarray(s, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    out: dict[str, dict] = {}

    out["original"] = {"kind": "identity", "params": {}}

    a, b = np.polyfit(s, v, 1)
    out["linear"] = {"kind": "linear", "params": {"a": float(a), "b": float(b)}}

    tau = float(np.quantile(s, BINARY_QUANTILE))
    out["binary"] = {"kind": "binary", "params": {"tau": tau,
                                                  "quantile": BINARY_QUANTILE}}

    edges = np.quantile(s, np.arange(1, N_BINS) / N_BINS)
    b_idx = np.searchsorted(edges, s, side="right")
    means = np.array([v[b_idx == j].mean() for j in range(N_BINS)])
    out["binned"] = {"kind": "binned",
                     "params": {"edges": edges.tolist(), "means": means.tolist()}}

    iso = IsotonicRegression(out_of_bounds="clip", increasing=True).fit(s, v)
    out["isotonic"] = {"kind": "isotonic", "params": {"x": iso.X_thresholds_.tolist(),
                                                      "y": iso.y_thresholds_.tolist()}}

    # LSC: grid-search (ref, scale) for best affine-optimal fit to v on the
    # data it is given.  Pre-registered grid; concavity holds for any scale>0.
    best, best_mse = None, np.inf
    for ref in np.quantile(s, np.linspace(0.05, 0.95, 19)):
        for scale in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0):
            mse = affine_optimal_mse(_lsc(s, ref, scale), v)
            if mse < best_mse:
                best, best_mse = (float(ref), float(scale)), mse
    out["lsc"] = {"kind": "lsc", "params": {"ref": best[0], "scale": best[1]}}

    # Paper-faithful LSC: scale fixed at 1 (the Bradley-Terry logit scale, for
    # which `log sigmoid` is derived) and the reference at the 85th percentile
    # of the base distribution's reward.  Nothing here is fit to `v`.
    out["lsc_paper"] = {"kind": "lsc",
                        "params": {"ref": float(_base_reference_score()),
                                   "scale": 1.0,
                                   "reference_rule": (
                                       f"{LSC_PAPER_QUANTILE:.2f} quantile of the "
                                       "standardised fold-0 score under the pretrained "
                                       "proposal over the 6916 candidates")}}
    return out


def _base_reference_score() -> float:
    """The 85th percentile of the predicted score under the *base* proposal.

    Wang et al. take the reference from the base distribution's reward, not
    from a uniform draw over candidates, so the quantile is weighted by the
    pretrained generator's proposal mass.
    """
    s = eval_fold_scores()["score"]
    d = load_distribution(PRETRAINED_RUN)
    p = d.loc[s.index, "prob_joint"].to_numpy(dtype=np.float64)
    p = p / p.sum()
    x = s.to_numpy(dtype=np.float64)
    o = np.argsort(x, kind="mergesort")
    cdf = np.cumsum(p[o])
    return float(x[o][np.searchsorted(cdf, LSC_PAPER_QUANTILE)])


def apply_calibrator(spec: dict, s: np.ndarray) -> np.ndarray:
    """Evaluate a fitted representation on standardised scores."""
    s = np.asarray(s, dtype=np.float64)
    k, p = spec["kind"], spec["params"]
    if k == "identity":
        return s.copy()
    if k == "linear":
        return p["a"] * s + p["b"]
    if k == "binary":
        return (s > p["tau"]).astype(np.float64)
    if k == "binned":
        return np.asarray(p["means"], dtype=np.float64)[
            np.searchsorted(np.asarray(p["edges"], dtype=np.float64), s, side="right")]
    if k == "isotonic":
        return np.interp(s, np.asarray(p["x"], dtype=np.float64),
                         np.asarray(p["y"], dtype=np.float64))
    if k == "lsc":
        return _lsc(s, p["ref"], p["scale"])
    raise ValueError(f"unknown calibrator kind {k!r}")


def affine_optimal_mse(r: np.ndarray, v: np.ndarray) -> float:
    """MSE of ``v`` against the best positive-affine rescaling of ``r``.

    The training weights are invariant to ``r -> a*r + b`` with ``a > 0``, so
    the location and scale of a reward representation carry no information and
    must be optimised out before representations are compared.  A constant
    ``r`` (no information) returns the variance of ``v``.
    """
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    sr = r.std(ddof=0)
    if sr < 1e-12:
        return float(v.var(ddof=0))
    a, b = np.polyfit(r, v, 1)
    if a <= 0:  # sign-flipped maps are outside the invariance class
        return float(v.var(ddof=0))
    return float(np.mean((v - (a * r + b)) ** 2))


def calibration_error(r: np.ndarray, v: np.ndarray, n_bins: int = N_BINS) -> float:
    """Mean |E[v|bin] - predicted| over equal-count bins, after affine fit.

    The affine fit is the same identification step as `affine_optimal_mse`:
    without it, a representation on the wrong scale would be called
    miscalibrated for a reason training cannot see.
    """
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if r.std(ddof=0) < 1e-12:
        return float(np.abs(v - v.mean()).mean())
    a, b = np.polyfit(r, v, 1)
    if a <= 0:
        return float(np.abs(v - v.mean()).mean())
    p = a * r + b
    # Bin on the representation's own values; ties (binary) collapse to the
    # distinct levels, which is the right granularity for a coarse reward.
    uniq = np.unique(p)
    if uniq.size <= n_bins:
        groups = [p == u for u in uniq]
    else:
        edges = np.quantile(p, np.arange(1, n_bins) / n_bins)
        idx = np.searchsorted(edges, p, side="right")
        groups = [idx == j for j in range(n_bins)]
    num = sum(int(g.sum()) * abs(v[g].mean() - p[g].mean()) for g in groups if g.any())
    return float(num / p.size)


def conditional_bias(r: np.ndarray, v: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Signed per-bin bias ``E[v|bin] - predicted`` after the affine fit."""
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    a, b = np.polyfit(r, v, 1)
    p = a * r + b
    edges = np.quantile(p, np.arange(1, n_bins) / n_bins)
    idx = np.searchsorted(edges, p, side="right")
    return np.array([v[idx == j].mean() - p[idx == j].mean() if (idx == j).any()
                     else np.nan for j in range(n_bins)])


def auc(a: np.ndarray, b: np.ndarray) -> float:
    """P(score of a random b-element > score of a random a-element), ties 0.5.

    Exact over all ``len(a) * len(b)`` pairs via the Mann-Whitney identity
    ``AUC = (R_b - n_b (n_b + 1) / 2) / (n_a n_b)``; identical convention to
    Experiment F's `f3_concordance.py`.
    """
    from scipy.stats import rankdata

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = a.size, b.size
    if na == 0 or nb == 0:
        return float("nan")
    r = rankdata(np.concatenate([a, b]))
    return float((r[na:].sum() - nb * (nb + 1) / 2.0) / (na * nb))


# ------------------------------------------------------------- uncertainty


def kfold_indices(n: int, k: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return [np.sort(x) for x in np.array_split(perm, k)]


def cluster_boot_ci(groups, stat, n_boot: int = 500, seed: int = SEED,
                    alpha: float = 0.05):
    """Percentile CI resampling whole clusters, not rows.

    Identical to Experiment F's estimator.  Used for run-level statistics,
    where the cluster is a configuration family (every config field but the
    seed), because the 322 frozen runs are not 322 independent replicates.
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
    if not vals:
        return float("nan"), float("nan")
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


# ------------------------------------------------------------------- io


def write_table(df: pd.DataFrame, name: str) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / name
    df.to_csv(path, index=False)
    print(f"  wrote {path.relative_to(REPO)}  ({len(df)} rows)")
    return path


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def dump_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    print(f"  wrote {path.relative_to(REPO)}")
