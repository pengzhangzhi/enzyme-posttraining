"""Tests for the cached reward table: lookup, validation and weights."""

import math
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from objectives import minmax_norm  # noqa: E402
from rewards import AA_TO_IDX, CANONICAL_AA, RewardTable, load_wild_type  # noqa: E402


# ------------------------------------------------------------- lookup


def test_table_covers_the_whole_mutation_space(toy_table, toy_wild_type):
    L = len(toy_wild_type)
    assert int(toy_table.valid.sum()) == 19 * L
    assert toy_table.raw.shape == (L, 20, 2)


def test_lookup_maps_position_and_amino_acid_to_the_right_row(
    toy_table, toy_predictions_csv, toy_wild_type
):
    df = pd.read_csv(toy_predictions_csv)
    for _, row in df.sample(50, random_state=0).iterrows():
        p = int(row["position"]) - 1
        a = AA_TO_IDX[row["mut_aa"]]
        got = toy_table(torch.tensor([p]), torch.tensor([a]))
        assert math.isclose(float(got[0, 0]), row["activity"], rel_tol=1e-12)
        assert math.isclose(float(got[0, 1]), row["expression"], rel_tol=1e-12)
        # and the mutation name/indexing agrees
        assert row["mutation"] == f"{toy_wild_type[p]}{p + 1}{CANONICAL_AA[a]}"


def test_lookup_is_batched(toy_table, toy_wild_type):
    L = len(toy_wild_type)
    pos = torch.tensor([0, 1, L - 1])
    aa = torch.tensor([
        (AA_TO_IDX[toy_wild_type[p]] + 1) % 20 for p in pos.tolist()
    ])
    out = toy_table(pos, aa)
    assert out.shape == (3, 2)
    assert torch.isfinite(out).all()


def test_wild_type_lookup_raises(toy_table, toy_wild_type):
    """Querying a wild-type 'mutation' is an error, not a zero reward."""
    pos = torch.tensor([3])
    aa = torch.tensor([AA_TO_IDX[toy_wild_type[3]]])
    with pytest.raises(KeyError, match="absent from the reward table"):
        toy_table(pos, aa)


def test_all_rewards_are_finite(toy_table):
    assert torch.isfinite(toy_table.raw[toy_table.valid]).all()


# --------------------------------------------------------- normalization


def test_normalization_bounds_are_fixed_and_cover_zero_to_one(toy_table):
    n = toy_table.normalized[toy_table.valid]
    assert float(n.min()) >= -1e-12
    assert float(n.max()) <= 1 + 1e-12
    assert math.isclose(float(toy_table.normalized[..., 0][toy_table.valid].max()), 1.0,
                        abs_tol=1e-7)
    assert math.isclose(float(toy_table.normalized[..., 0][toy_table.valid].min()), 0.0,
                        abs_tol=1e-7)


def test_normalize_uses_table_bounds_not_batch_bounds(toy_table):
    """A batch that spans only part of the range must not be rescaled to [0,1]."""
    pos = torch.tensor([0, 0, 0])
    aa = torch.tensor([0, 1, 2])
    r = toy_table(pos, aa)
    n = toy_table.normalize(r)
    assert not math.isclose(float(n[:, 0].min()), 0.0, abs_tol=1e-6) or \
        not math.isclose(float(n[:, 0].max()), 1.0, abs_tol=1e-6)
    b = toy_table.bounds
    expected = (r[:, 0] - b.activity_min) / (b.activity_max - b.activity_min + 1e-8)
    assert torch.allclose(n[:, 0], expected)


def test_metadata_records_provenance(toy_table, toy_wild_type):
    m = toy_table.metadata()
    assert m["wild_type_length"] == len(toy_wild_type)
    assert m["n_mutations"] == m["expected_n_mutations"] == 19 * len(toy_wild_type)
    assert m["score_directions"] == {"activity": "maximize", "expression": "maximize"}
    assert len(m["table_sha256"]) == 64
    assert set(m["norm_bounds"]) == {
        "activity_min", "activity_max", "expression_min", "expression_max"
    }


# ---------------------------------------------------------- validation


def _write(tmp_path, df):
    p = tmp_path / "t.csv"
    df.to_csv(p, index=False)
    return p


@pytest.fixture
def good_frame(toy_predictions_csv):
    return pd.read_csv(toy_predictions_csv)


def test_missing_predictions_raise_a_clear_error(tmp_path, good_frame, toy_wild_type):
    df = good_frame.iloc[:-5]
    with pytest.raises(ValueError, match="does not cover the full 19L"):
        RewardTable(_write(tmp_path, df), toy_wild_type)


def test_non_finite_predictions_raise(tmp_path, good_frame, toy_wild_type):
    df = good_frame.copy()
    df.loc[0, "activity"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        RewardTable(_write(tmp_path, df), toy_wild_type)


def test_duplicate_mutation_ids_raise(tmp_path, good_frame, toy_wild_type):
    df = pd.concat([good_frame, good_frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate mutation identifiers"):
        RewardTable(_write(tmp_path, df), toy_wild_type)


def test_wrong_residue_indexing_raises(tmp_path, good_frame, toy_wild_type):
    """An off-by-one in `position` must be caught, not silently accepted."""
    df = good_frame.copy()
    df["position"] = df["position"] + 1
    with pytest.raises(ValueError, match="residue indexing|positions must be 1-based"):
        RewardTable(_write(tmp_path, df), toy_wild_type)


def test_wt_aa_mismatch_raises(tmp_path, good_frame, toy_wild_type):
    df = good_frame.copy()
    df.loc[0, "wt_aa"] = "W" if df.loc[0, "wt_aa"] != "W" else "A"
    with pytest.raises(ValueError, match="wt_aa annotation disagrees"):
        RewardTable(_write(tmp_path, df), toy_wild_type)


def test_missing_column_raises(tmp_path, good_frame, toy_wild_type):
    df = good_frame.drop(columns=["expression"])
    with pytest.raises(ValueError, match="missing required column"):
        RewardTable(_write(tmp_path, df), toy_wild_type)


def test_non_canonical_amino_acid_raises(tmp_path, good_frame, toy_wild_type):
    df = good_frame.copy()
    df.loc[0, "mut_aa"] = "X"
    df.loc[0, "mutation"] = f"{df.loc[0, 'wt_aa']}{df.loc[0, 'position']}X"
    with pytest.raises(ValueError, match="non-canonical"):
        RewardTable(_write(tmp_path, df), toy_wild_type)


def test_inconsistent_mutation_id_raises(tmp_path, good_frame, toy_wild_type):
    df = good_frame.copy()
    df.loc[0, "mutation"] = "Z999Z"
    with pytest.raises(ValueError, match="does not match its fields|wt_aa annotation"):
        RewardTable(_write(tmp_path, df), toy_wild_type)


# ----------------------------------------------------------- weights


def test_weights_from_real_table_are_in_range(toy_table):
    torch.manual_seed(0)
    L = toy_table.L
    pos = torch.randint(L, (128,))
    aa = torch.stack([
        torch.tensor([a for a in range(20) if a != int(toy_table.wt_idx[p])])[
            torch.randint(19, (1,))
        ][0]
        for p in pos.tolist()
    ])
    r = toy_table.normalize(toy_table(pos, aa))
    for eta in (0.0, 0.1, 0.5, 1.0, 3.0):
        w = 1.0 + eta * minmax_norm(r[:, 0])
        assert torch.isfinite(w).all() and (w > 0).all()
        assert float(w.min()) >= 1.0 - 1e-12
        assert float(w.max()) <= 1.0 + eta + 1e-12


# --------------------------------------------------------- wild type IO


def test_load_wild_type(tmp_path):
    p = tmp_path / "wt.fasta"
    p.write_text(">test\nMKVL\nATGC\n")
    header, seq = load_wild_type(p)
    assert header == "test" and seq == "MKVLATGC"


def test_load_wild_type_rejects_non_canonical(tmp_path):
    p = tmp_path / "wt.fasta"
    p.write_text(">test\nMKVLX\n")
    with pytest.raises(ValueError, match="non-canonical"):
        load_wild_type(p)


def test_real_wild_type_fasta_matches_recorded_checksum():
    repo = Path(__file__).resolve().parent.parent
    fasta = repo / "data" / "wild_type.fasta"
    if not fasta.exists():
        pytest.skip("wild_type.fasta not present")
    import hashlib
    header, seq = load_wild_type(fasta)
    assert len(seq) == 364
    digest = hashlib.sha256(seq.encode()).hexdigest()
    assert digest in header, "FASTA header checksum does not match the sequence"
