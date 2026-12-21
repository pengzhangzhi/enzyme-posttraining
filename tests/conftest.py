"""Shared fixtures: a small synthetic reward table and wild type.

These synthetic objects exist only to validate the implementation.  No
scientific claim is ever made from them.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rewards import CANONICAL_AA, RewardTable  # noqa: E402

TOY_WT = "MKVLATGCWYFHIQNDESRPM"  # 21 residues, all canonical


@pytest.fixture(scope="session")
def toy_wild_type() -> str:
    return TOY_WT


@pytest.fixture(scope="session")
def toy_predictions_csv(tmp_path_factory) -> Path:
    """A complete, valid 19L table with deterministic pseudo-rewards."""
    rows = []
    for i, wt_aa in enumerate(TOY_WT):
        for a, mut_aa in enumerate(CANONICAL_AA):
            if mut_aa == wt_aa:
                continue
            rows.append({
                "mutation": f"{wt_aa}{i + 1}{mut_aa}",
                "position": i + 1,
                "wt_aa": wt_aa,
                "mut_aa": mut_aa,
                "sequence": TOY_WT[:i] + mut_aa + TOY_WT[i + 1:],
                # Deterministic, non-degenerate, and intentionally not
                # aligned between the two objectives.
                "activity": 0.01 * i - 0.05 * a + 0.3,
                "expression": -0.02 * i + 0.04 * a - 0.1,
            })
    df = pd.DataFrame(rows)
    path = tmp_path_factory.mktemp("rewards") / "predictions_toy.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def toy_table(toy_predictions_csv, toy_wild_type) -> RewardTable:
    return RewardTable(toy_predictions_csv, toy_wild_type, device="cpu")


@pytest.fixture(scope="session")
def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
