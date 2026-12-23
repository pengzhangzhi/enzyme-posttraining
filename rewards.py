"""Frozen reward function: a cached single-mutant fitness landscape.

The search space is only 19L sequences, so the fitness predictor is run
once offline (`scripts/prepare_rewards.py`) and the post-training loop
just does a table lookup.  Nothing here depends on MultiFit internals, so
the table can be swapped for another fold, a five-fold ensemble, better
predictors, or real experimental measurements.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(CANONICAL_AA)}
N_AA = len(CANONICAL_AA)

BASE_COLUMNS = ["mutation", "position", "wt_aa", "mut_aa"]
#: The two property columns of the OXDA development target.  Other targets in
#: the cross-enzyme benchmark name their properties differently (abundance,
#: dasatinib_binding, ...), so the pair is a constructor argument; these stay
#: the default so every Phase 1-3 call site is unchanged.
DEFAULT_PROPERTIES = ("activity", "expression")
REQUIRED_COLUMNS = BASE_COLUMNS + list(DEFAULT_PROPERTIES)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class NormBounds:
    """Fixed min-max bounds, computed once from the full prediction table."""

    activity_min: float
    activity_max: float
    expression_min: float
    expression_max: float

    def as_tensor(self, device=None, dtype=torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
        lo = torch.tensor(
            [self.activity_min, self.expression_min], device=device, dtype=dtype
        )
        hi = torch.tensor(
            [self.activity_max, self.expression_max], device=device, dtype=dtype
        )
        return lo, hi

    def to_dict(self) -> dict:
        return {
            "activity_min": self.activity_min,
            "activity_max": self.activity_max,
            "expression_min": self.expression_min,
            "expression_max": self.expression_max,
        }


class RewardTable:
    """Dense `[L, 20]` lookup of cached (activity, expression) predictions.

    Parameters
    ----------
    predictions_csv
        CSV with columns `mutation,position,wt_aa,mut_aa,[sequence,]activity,expression`.
        `position` is **1-based** (standard mutation nomenclature, e.g. `A42G`);
        internally everything is 0-based residue indices.
    wild_type
        Wild-type sequence, used to validate every `wt_aa` annotation.
    device, dtype
        Where the lookup tensors live.  `float64` by default so that exact
        distribution-level metrics are numerically clean.
    """

    def __init__(
        self,
        predictions_csv: str | Path,
        wild_type: str,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
        eps: float = 1e-8,
        properties: tuple[str, str] = DEFAULT_PROPERTIES,
    ) -> None:
        self.path = Path(predictions_csv)
        if len(properties) != 2:
            raise ValueError(
                f"RewardTable handles exactly two properties, got {properties}")
        #: Column names read from the CSV.  `self.activity`/`self.expression`
        #: below are SLOT names -- slot 0 is whichever property is listed
        #: first here, which for every cross-enzyme target is its catalytic
        #: activity assay.  `property_names` records what they actually are.
        self.property_names = tuple(properties)
        self.wild_type = wild_type
        self.L = len(wild_type)
        self.device = torch.device(device)
        self.dtype = dtype
        self.eps = eps
        self.table_sha256 = sha256_file(self.path)

        df = pd.read_csv(self.path)
        required = BASE_COLUMNS + list(self.property_names)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"{self.path} is missing required column(s) {missing} "
                f"for properties {self.property_names}; "
                f"found {list(df.columns)}"
            )
        self.df = df
        self._validate(df)

        # Dense tables; `valid` marks the 19L real mutations.
        activity = np.zeros((self.L, N_AA), dtype=np.float64)
        expression = np.zeros((self.L, N_AA), dtype=np.float64)
        valid = np.zeros((self.L, N_AA), dtype=bool)

        pos0 = df["position"].to_numpy() - 1
        aa_idx = np.array([AA_TO_IDX[a] for a in df["mut_aa"]])
        activity[pos0, aa_idx] = df[self.property_names[0]].to_numpy(dtype=np.float64)
        expression[pos0, aa_idx] = df[self.property_names[1]].to_numpy(dtype=np.float64)
        valid[pos0, aa_idx] = True

        self.activity = torch.as_tensor(activity, device=device, dtype=dtype)
        self.expression = torch.as_tensor(expression, device=device, dtype=dtype)
        self.valid = torch.as_tensor(valid, device=device)
        # [L, 20, 2]
        self.raw = torch.stack([self.activity, self.expression], dim=-1)

        self.wt_idx = torch.tensor(
            [AA_TO_IDX[a] for a in wild_type], device=device, dtype=torch.long
        )
        self._check_coverage()

        self.bounds = NormBounds(
            activity_min=float(self.activity[self.valid].min()),
            activity_max=float(self.activity[self.valid].max()),
            expression_min=float(self.expression[self.valid].min()),
            expression_max=float(self.expression[self.valid].max()),
        )
        lo, hi = self.bounds.as_tensor(device=device, dtype=dtype)
        self._lo, self._hi = lo, hi
        # [L, 20, 2] normalised; invalid entries are meaningless but never read.
        self.normalized = (self.raw - lo) / (hi - lo + eps)

    # ---------------------------------------------------------------- checks

    def _validate(self, df: pd.DataFrame) -> None:
        if df["mutation"].duplicated().any():
            dups = df.loc[df["mutation"].duplicated(), "mutation"].unique()[:10]
            raise ValueError(
                f"duplicate mutation identifiers in {self.path}: {list(dups)}"
            )

        pos = df["position"].to_numpy()
        if pos.min() < 1 or pos.max() > self.L:
            raise ValueError(
                f"positions must be 1-based within [1, {self.L}]; "
                f"got [{pos.min()}, {pos.max()}]"
            )

        bad_aa = sorted(set(df["mut_aa"]) - set(CANONICAL_AA))
        if bad_aa:
            raise ValueError(f"non-canonical mut_aa in table: {bad_aa}")

        # wt_aa annotations must match the wild-type sequence at that residue.
        wt_from_seq = np.array([self.wild_type[p - 1] for p in pos])
        mismatch = wt_from_seq != df["wt_aa"].to_numpy()
        if mismatch.any():
            i = int(np.flatnonzero(mismatch)[0])
            raise ValueError(
                "wt_aa annotation disagrees with the wild-type sequence "
                f"(residue indexing error?): row {i} says "
                f"{df['wt_aa'].iloc[i]}{pos[i]} but wild_type[{pos[i] - 1}] = "
                f"{wt_from_seq[i]}.  {int(mismatch.sum())} rows mismatch."
            )

        if (df["mut_aa"].to_numpy() == df["wt_aa"].to_numpy()).any():
            raise ValueError("table contains wild-type 'mutations' (mut_aa == wt_aa)")

        for col in self.property_names:
            v = df[col].to_numpy(dtype=np.float64)
            if not np.isfinite(v).all():
                n = int((~np.isfinite(v)).sum())
                raise ValueError(
                    f"{n} non-finite values in column {col!r} of {self.path}; "
                    "resolve the missing predictions rather than defaulting them to zero"
                )

        # Mutation string must parse consistently, e.g. 'A42G'.
        expected = df["wt_aa"].astype(str) + df["position"].astype(str) + df["mut_aa"].astype(str)
        if not (expected.to_numpy() == df["mutation"].astype(str).to_numpy()).all():
            i = int(np.flatnonzero(expected.to_numpy() != df["mutation"].to_numpy())[0])
            raise ValueError(
                f"mutation id does not match its fields at row {i}: "
                f"{df['mutation'].iloc[i]!r} != {expected.iloc[i]!r}"
            )

    def _check_coverage(self) -> None:
        """Every (position, non-wt amino acid) pair must be present exactly once."""
        expected = torch.ones((self.L, N_AA), dtype=torch.bool, device=self.device)
        expected[torch.arange(self.L, device=self.device), self.wt_idx] = False
        missing = expected & ~self.valid
        if missing.any():
            n = int(missing.sum())
            p, a = [int(x) for x in missing.nonzero()[0]]
            raise ValueError(
                f"prediction table does not cover the full 19L mutation space: "
                f"{n} of {19 * self.L} mutations are missing, e.g. "
                f"{self.wild_type[p]}{p + 1}{CANONICAL_AA[a]}.  "
                "Resolve the missing predictions or raise them explicitly; "
                "they must not be silently treated as zero reward."
            )
        extra = self.valid & ~expected
        if extra.any():
            n = int(extra.sum())
            raise ValueError(f"{n} table entries mutate a residue to its wild-type identity")

    # ------------------------------------------------------------- interface

    def __call__(
        self, positions: torch.Tensor, amino_acids: torch.Tensor
    ) -> torch.Tensor:
        """Raw predictions for a batch of mutations.

        `positions` are 0-based residue indices `[B]`, `amino_acids` are
        indices into `CANONICAL_AA` `[B]`.  Returns `[B, 2]`
        = (activity, expression).
        """
        positions = positions.to(self.device)
        amino_acids = amino_acids.to(self.device)
        if not torch.all(self.valid[positions, amino_acids]):
            bad = (~self.valid[positions, amino_acids]).nonzero().flatten()[:5]
            detail = ", ".join(
                f"{self.wild_type[int(positions[i])]}{int(positions[i]) + 1}"
                f"{CANONICAL_AA[int(amino_acids[i])]}"
                for i in bad
            )
            raise KeyError(
                f"{len(bad)}+ queried mutations are absent from the reward table "
                f"(e.g. {detail}).  These are either wild-type identities or "
                "outside the cached mutation space."
            )
        return self.raw[positions, amino_acids]

    def normalize(self, rewards: torch.Tensor) -> torch.Tensor:
        """Apply the *fixed* table-wide min-max bounds to `[..., 2]` rewards."""
        return (rewards - self._lo.to(rewards.dtype)) / (
            self._hi.to(rewards.dtype) - self._lo.to(rewards.dtype) + self.eps
        )

    def normalized_lookup(
        self, positions: torch.Tensor, amino_acids: torch.Tensor
    ) -> torch.Tensor:
        return self.normalize(self(positions, amino_acids))

    # ------------------------------------------------------------- metadata

    def metadata(self) -> dict:
        return {
            "predictions_csv": str(self.path),
            "table_sha256": self.table_sha256,
            "wild_type_sha256": sha256_text(self.wild_type),
            "wild_type_length": self.L,
            "n_mutations": int(self.valid.sum()),
            "expected_n_mutations": 19 * self.L,
            "norm_bounds": self.bounds.to_dict(),
            "properties": list(self.property_names),
            "score_directions": {p: "maximize" for p in self.property_names},
        }


def load_wild_type(fasta: str | Path) -> tuple[str, str]:
    """Read a single-record FASTA.  Returns `(header, sequence)`."""
    header, seq = "", []
    with open(fasta) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header:
                    raise ValueError(f"{fasta} contains more than one record")
                header = line[1:]
            else:
                seq.append(line)
    sequence = "".join(seq).upper()
    bad = sorted(set(sequence) - set(CANONICAL_AA))
    if bad:
        raise ValueError(f"wild type contains non-canonical residues {bad}")
    return header, sequence


def load_reward_metadata(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)
