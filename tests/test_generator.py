"""Tests for ESM2 mutation sampling, masked cross entropy and enumeration."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generator import ESM2MutationGenerator  # noqa: E402
from rewards import AA_TO_IDX, CANONICAL_AA  # noqa: E402

MODEL = "facebook/esm2_t12_35M_UR50D"


@pytest.fixture(scope="module")
def gen(toy_wild_type, device):
    return ESM2MutationGenerator(toy_wild_type, model_name=MODEL, device=device)


# ------------------------------------------------------------- tokenisation


def test_token_offset_is_inferred_not_assumed(gen, toy_wild_type):
    """BOS/EOS are accounted for: residue i sits at token i + offset."""
    assert gen.token_offset == 1  # ESM2 prepends <cls>
    tokens = gen.wt_tokens[0].tolist()
    for i, aa in enumerate(toy_wild_type):
        assert tokens[gen.token_offset + i] == gen.tokenizer.convert_tokens_to_ids(aa)
    assert len(tokens) == len(toy_wild_type) + 2  # <cls> ... <eos>


def test_amino_acid_token_ids_round_trip(gen):
    ids = gen.aa_token_ids.tolist()
    assert len(ids) == 20 and len(set(ids)) == 20
    for a, aa in enumerate(CANONICAL_AA):
        assert gen.tokenizer.convert_ids_to_tokens(ids[a]) == aa


def test_dropout_is_disabled(gen):
    assert not gen.model.training
    assert all(not m.training for m in gen.model.modules())


# ---------------------------------------------------------------- sampling


def test_sampled_mutations_are_valid_single_substitutions(gen, toy_wild_type):
    pos, aa = gen.sample(256)
    assert pos.shape == aa.shape == (256,)
    assert pos.dtype == aa.dtype == torch.long
    assert int(pos.min()) >= 0 and int(pos.max()) < gen.L
    assert int(aa.min()) >= 0 and int(aa.max()) < 20
    for p, a in zip(pos.tolist(), aa.tolist()):
        seq = gen.mutate(p, a)
        assert len(seq) == len(toy_wild_type)
        diffs = [i for i in range(len(seq)) if seq[i] != toy_wild_type[i]]
        assert diffs == [p], (p, a, diffs)


def test_only_canonical_amino_acids_are_generated(gen):
    _, aa = gen.sample(512)
    assert set(aa.tolist()) <= set(range(20))
    assert all(CANONICAL_AA[a] in CANONICAL_AA for a in aa.tolist())


def test_wild_type_amino_acid_is_never_sampled(gen, toy_wild_type):
    pos, aa = gen.sample(1024)
    wt = torch.tensor([AA_TO_IDX[toy_wild_type[p]] for p in pos.tolist()],
                      device=aa.device)
    assert not (aa == wt).any()


def test_positions_are_sampled_uniformly(gen):
    pos, _ = gen.sample(40_000)
    counts = torch.bincount(pos.cpu(), minlength=gen.L).double()
    freq = counts / counts.sum()
    assert torch.allclose(freq, torch.full_like(freq, 1 / gen.L), atol=0.01)
    assert (counts > 0).all()


def test_sampling_is_reproducible_with_a_generator(gen):
    g1 = torch.Generator(device=gen.device).manual_seed(123)
    g2 = torch.Generator(device=gen.device).manual_seed(123)
    p1, a1 = gen.sample(64, generator=g1)
    p2, a2 = gen.sample(64, generator=g2)
    assert torch.equal(p1, p2) and torch.equal(a1, a2)


def test_sampling_produces_no_gradients(gen):
    pos, aa = gen.sample(16)
    assert not pos.requires_grad and not aa.requires_grad


# ------------------------------------------------------- cross entropy


def test_ce_loss_shape_and_finiteness(gen):
    pos, aa = gen.sample(64)
    ce = gen.ce_loss(pos, aa)
    assert ce.shape == (64,)
    assert torch.isfinite(ce).all()
    assert (ce >= 0).all()


def test_ce_loss_matches_the_sampling_distribution(gen):
    """Sampling and the loss must use the same 19-amino-acid distribution."""
    probs = gen.enumerate_probabilities()                     # [L, 20]
    pos = torch.arange(gen.L, device=gen.device)
    for a in (0, 5, 19):
        aa = torch.full((gen.L,), a, device=gen.device, dtype=torch.long)
        allowed = probs[torch.arange(gen.L), aa] > 0
        ce = gen.ce_loss(pos, aa)
        expected = -probs[torch.arange(gen.L), aa].log()
        assert torch.allclose(
            ce[allowed].double(), expected[allowed], atol=1e-4
        ), (a, ce[allowed][:3], expected[allowed][:3])


def test_ce_loss_is_infinite_for_the_wild_type_amino_acid(gen, toy_wild_type):
    """The wild type carries zero probability, so its CE is +inf -- it can never
    be produced by `sample`, and the restriction is identical in both paths."""
    pos = torch.tensor([2], device=gen.device)
    aa = torch.tensor([AA_TO_IDX[toy_wild_type[2]]], device=gen.device)
    assert torch.isinf(gen.ce_loss(pos, aa)).all()


def test_ce_loss_gradients_are_finite(gen):
    pos, aa = gen.sample(32)
    ce = gen.ce_loss(pos, aa)
    ce.mean().backward()
    grads = [p.grad for p in gen.model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    gen.model.zero_grad(set_to_none=True)


def test_deduplication_preserves_per_sample_losses(gen):
    """Deduplicating repeated positions must not change the per-sample loss or
    the multiplicity of repeated mutations."""
    pos = torch.tensor([3, 3, 7, 3, 7], device=gen.device)
    aa = torch.tensor([1, 1, 2, 4, 2], device=gen.device)
    with torch.no_grad():
        dedup = gen._logits_for_batch(pos, deduplicate=True, amp=False)
        plain = gen._logits_for_batch(pos, deduplicate=False, amp=False)
    assert torch.allclose(dedup, plain, atol=1e-5)
    # repeated (position, aa) pairs keep their multiplicity
    with torch.no_grad():
        ce = gen.ce_loss(pos, aa)
    assert math.isclose(float(ce[0]), float(ce[1]), rel_tol=1e-5)
    assert math.isclose(float(ce[2]), float(ce[4]), rel_tol=1e-5)


# ------------------------------------------------------------ enumeration


def test_enumerate_probabilities_is_a_valid_distribution(gen, toy_wild_type):
    probs = gen.enumerate_probabilities()
    assert probs.shape == (gen.L, 20)
    assert probs.dtype == torch.float64
    assert (probs >= 0).all()
    # sums to one at each position
    assert torch.allclose(probs.sum(-1), torch.ones(gen.L, dtype=torch.float64,
                                                    device=probs.device), atol=1e-12)
    # wild-type substitutions have exactly zero probability
    wt = torch.tensor([AA_TO_IDX[a] for a in toy_wild_type], device=probs.device)
    assert float(probs[torch.arange(gen.L), wt].max()) == 0.0
    # exactly 19 candidates per position carry mass
    assert int((probs > 0).sum(-1).min()) == 19


def test_joint_probabilities_sum_to_one_and_keep_uniform_positions(gen):
    joint = gen.joint_probabilities()
    assert math.isclose(float(joint.sum()), 1.0, abs_tol=1e-12)
    pos_marginal = joint.sum(-1)
    assert torch.allclose(
        pos_marginal, torch.full_like(pos_marginal, 1 / gen.L), atol=1e-12
    )


def test_enumeration_agrees_with_empirical_sampling(gen):
    """The enumerated conditional must match the empirical sampling frequency."""
    probs = gen.enumerate_probabilities().cpu()
    g = torch.Generator(device=gen.device).manual_seed(0)
    pos, aa = gen.sample(200_000, generator=g)
    flat = (pos * 20 + aa).cpu()
    counts = torch.bincount(flat, minlength=gen.L * 20).double().reshape(gen.L, 20)
    empirical = counts / counts.sum(-1, keepdim=True)
    # compare only the well-sampled entries
    mask = counts > 50
    assert mask.any()
    assert torch.allclose(empirical[mask], probs[mask], atol=0.02)


def test_enumeration_is_deterministic(gen):
    assert torch.equal(gen.enumerate_probabilities(), gen.enumerate_probabilities())


def test_mutation_name_matches_table_convention(gen, toy_wild_type):
    assert gen.mutation_name(0, AA_TO_IDX["W"]) == f"{toy_wild_type[0]}1W"
    assert gen.mutation_name(7, AA_TO_IDX["P"]) == f"{toy_wild_type[7]}8P"


def test_mutate_rejects_wild_type_substitution(gen, toy_wild_type):
    with pytest.raises(ValueError, match="wild-type residue"):
        gen.mutate(0, AA_TO_IDX[toy_wild_type[0]])
