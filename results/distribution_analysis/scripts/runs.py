"""The run registry for the distribution analysis, and the loader.

Every number in `results/distribution_analysis/` comes from the
`mutation_distribution.csv` of one of the runs named here.  That file is the
*exact* learned distribution: `prob_joint` is `p(position) * p(aa | position)`
with `p(position) = 1/L` fixed, enumerated over the complete 19L candidate
space.  Nothing here samples, and no checkpoint is loaded.

Protocol (`CROSS_ENZYME.md` section 3): ESM2-35M, 500 steps, batch 256,
lr 1e-5, N=10, M=32, affine weights `1 + eta * minmax_norm(g)`, with eta
transferred from the development target -- 100 for mean reward / best-of-N /
scalarized, 60 for hypervolume.  The eta asymmetry is *not* a choice made by
this analysis; see `findings.md` section "Confounds".
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "results"

# The second property is NOT "expression" on every target even though
# `evaluate.export_distribution` hard-codes that column name.  This is the
# authoritative mapping, taken from each run's own config.yaml.
PROPERTY_2 = {
    "OXDA_RHOTO": "expression",
    "CP2C9_HUMAN": "abundance",
    "HXK4_HUMAN": "abundance",
    "PTEN_HUMAN": "abundance",
    "VKOR1_HUMAN": "abundance",
    "SRC_HUMAN": "dasatinib_binding",
}

# Which predictor head is the activity head (CROSS_ENZYME.md section 2).
ACTIVITY_HEAD = {
    "OXDA_RHOTO": "A", "CP2C9_HUMAN": "B", "HXK4_HUMAN": "A",
    "PTEN_HUMAN": "B", "VKOR1_HUMAN": "B", "SRC_HUMAN": "A",
}

SEQ_LENGTH = {
    "OXDA_RHOTO": 364, "CP2C9_HUMAN": 490, "HXK4_HUMAN": 465,
    "PTEN_HUMAN": 403, "VKOR1_HUMAN": 163, "SRC_HUMAN": 536,
}

# eta actually used, per (target, method).
ETA = {"mean_activity": 100.0, "best_of_n": 100.0,
       "scalarized": 100.0, "hypervolume": 60.0, "pretrained": None}

METHOD_ORDER = ["pretrained", "mean_activity", "best_of_n",
                "scalarized", "hypervolume"]

TARGET_ORDER = ["OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
                "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN"]

# The three seeds that exist for every (target, method) pair.
MATCHED_SEEDS = (42, 43, 44)


def _oxda() -> dict[str, list[tuple[str, int]]]:
    """OXDA is the development target; its runs predate the `ce_` naming."""
    return {
        "pretrained": [("full_base_esm2", 42)],
        "mean_activity": [("meanact_eta100", 42),
                          ("meanact_eta100_seed43", 43),
                          ("meanact_eta100_seed44", 44)],
        "best_of_n": [(f"bon_eta100_seed{s}", s) for s in (42, 43, 44)],
        "scalarized": [("scal_eta100", 42),
                       ("scal_eta100_seed43", 43),
                       ("scal_eta100_seed44", 44)],
        # Eight seeds exist here and only here; 42-44 are the matched set and
        # 45-49 are used for the seed-stability check only.
        "hypervolume": [(f"hv_eta60_seed{s}", s) for s in range(42, 50)],
    }


def _cross_enzyme(target: str) -> dict[str, list[tuple[str, int]]]:
    reg = {"pretrained": [(f"ce_{target}_base", 42)]}
    for method in ("mean_activity", "best_of_n", "scalarized", "hypervolume"):
        reg[method] = [(f"ce_{target}_{method}", 42),
                       (f"ce_{target}_{method}_seed43", 43),
                       (f"ce_{target}_{method}_seed44", 44)]
    return reg


RUNS: dict[str, dict[str, list[tuple[str, int]]]] = {"OXDA_RHOTO": _oxda()}
for _t in TARGET_ORDER[1:]:
    RUNS[_t] = _cross_enzyme(_t)

# The pretrained model is a single evaluation of the untrained generator, not a
# trained run: it has no seed-to-seed variation to report.  It is recorded with
# seed 42 and checkpoint step 0.
CHECKPOINT_STEP = {"pretrained": 0}
DEFAULT_STEP = 500


def iter_runs(include_extra_seeds: bool = False):
    """Yield `(target, method, seed, run_name, step)` in a stable order."""
    for target in TARGET_ORDER:
        for method in METHOD_ORDER:
            for run_name, seed in RUNS[target][method]:
                if not include_extra_seeds and seed not in MATCHED_SEEDS:
                    continue
                yield (target, method, seed, run_name,
                       CHECKPOINT_STEP.get(method, DEFAULT_STEP))


def load_run(run_name: str) -> pd.DataFrame:
    """Read one run's enumerated distribution, ordered canonically."""
    path = RESULTS / run_name / "mutation_distribution.csv"
    df = pd.read_csv(path)
    return df.sort_values(["position", "mut_aa"], kind="mergesort").reset_index(drop=True)


def candidate_fingerprint(df: pd.DataFrame) -> str:
    """Hash of the candidate space *and its rewards* -- must match per target.

    If two runs on the same target disagree here, they were trained against
    different reward tables and must not be compared.
    """
    cols = df[["mutation", "activity_normalized", "expression_normalized"]]
    payload = cols.to_csv(index=False, float_format="%.17g").encode()
    return hashlib.sha256(payload).hexdigest()


def probs_and_rewards(df: pd.DataFrame):
    """`(p [K], r [K, 2])` as float64, p renormalised to sum to exactly 1."""
    p = df["prob_joint"].to_numpy(dtype=np.float64)
    r = np.stack([df["activity_normalized"].to_numpy(dtype=np.float64),
                  df["expression_normalized"].to_numpy(dtype=np.float64)], axis=1)
    return p / p.sum(), r


def position_index(df: pd.DataFrame) -> np.ndarray:
    return df["position"].to_numpy(dtype=np.int64)
