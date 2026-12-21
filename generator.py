"""ESM2 single-point-mutation generator.

The generative distribution is

    p(position, amino acid) = p(position) * p_theta(amino acid | position)

with `p(position) = 1 / L` fixed by construction.  Post-training only ever
changes *which substitution* ESM2 proposes at a given position, never
which position is chosen.

Amino acids are indexed by `rewards.CANONICAL_AA` (0..19), not by the ESM
vocabulary, so the reward table is independent of the tokenizer.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer

from rewards import AA_TO_IDX, CANONICAL_AA, N_AA

__all__ = ["ESM2MutationGenerator"]


class ESM2MutationGenerator:
    """Masked-language-model proposer for single substitutions.

    Parameters
    ----------
    wild_type
        Wild-type amino-acid sequence (length `L`).
    model_name
        HF id, e.g. `facebook/esm2_t12_35M_UR50D`.
    temperature
        Applied to the 19 allowed amino-acid logits.  The *same* temperature
        and the *same* amino-acid restriction are used for sampling and for
        `ce_loss`, so the cross entropy is the exact negative log-likelihood
        of the sampling distribution.
    max_forward_batch
        Masked sequences per forward pass (chunking only; the gradient graph
        is preserved across chunks).

    Notes
    -----
    Dropout is disabled permanently (`model.eval()`) so the sampling and
    training distributions are identical.
    """

    def __init__(
        self,
        wild_type: str,
        model_name: str = "facebook/esm2_t12_35M_UR50D",
        device: torch.device | str = "cuda",
        temperature: float = 1.0,
        max_forward_batch: int = 128,
        amp_dtype: torch.dtype | None = None,
        model: AutoModelForMaskedLM | None = None,
        tokenizer: AutoTokenizer | None = None,
    ) -> None:
        self.wild_type = wild_type
        self.L = len(wild_type)
        self.device = torch.device(device)
        self.temperature = float(temperature)
        self.max_forward_batch = int(max_forward_batch)
        self.model_name = model_name
        # Mixed precision is used for rollouts and training forwards only;
        # `enumerate_probabilities` always runs in full precision because the
        # exact metrics are computed from it.
        self.amp_dtype = amp_dtype

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = model or AutoModelForMaskedLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()  # no dropout, ever

        self.mask_token_id = self.tokenizer.mask_token_id
        if self.mask_token_id is None:
            raise ValueError(f"{model_name} has no mask token")

        # Canonical amino acid -> ESM vocabulary id.
        ids = self.tokenizer.convert_tokens_to_ids(list(CANONICAL_AA))
        if any(i is None or i == self.tokenizer.unk_token_id for i in ids):
            raise ValueError("tokenizer does not cover all 20 canonical amino acids")
        self.aa_token_ids = torch.tensor(ids, device=self.device, dtype=torch.long)

        # Tokenise the wild type once and *verify* the residue->token offset
        # instead of assuming a BOS/EOS layout.
        enc = self.tokenizer(wild_type, return_tensors="pt", add_special_tokens=True)
        self.wt_tokens = enc["input_ids"].to(self.device)          # [1, T]
        self.attention_mask = enc["attention_mask"].to(self.device)
        self.token_offset = self._infer_token_offset()

        self.wt_aa_idx = torch.tensor(
            [AA_TO_IDX[a] for a in wild_type], device=self.device, dtype=torch.long
        )

    # ------------------------------------------------------------------ setup

    def _infer_token_offset(self) -> int:
        """Residue i lives at token index `i + offset`; verified, not assumed."""
        tokens = self.wt_tokens[0].tolist()
        expected = self.tokenizer.convert_tokens_to_ids(list(self.wild_type))
        for offset in range(len(tokens) - self.L + 1):
            if tokens[offset : offset + self.L] == expected:
                return offset
        raise ValueError(
            "could not locate the wild-type residues in the tokenised sequence; "
            "tokenizer behaviour is unexpected for this model"
        )

    def token_index(self, positions: torch.Tensor) -> torch.Tensor:
        return positions + self.token_offset

    # ---------------------------------------------------------------- logits

    def _autocast(self, enabled: bool):
        if enabled and self.amp_dtype is not None and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=self.amp_dtype)
        return torch.autocast("cuda", enabled=False) if self.device.type == "cuda" \
            else torch.autocast("cpu", enabled=False)

    def _forward_logits(self, positions: torch.Tensor, amp: bool = True) -> torch.Tensor:
        """Allowed-amino-acid logits at each masked position.

        `positions` is `[U]` of 0-based residue indices (ideally unique).
        Returns `[U, 20]` with the wild-type amino acid set to `-inf` and the
        temperature already applied.
        """
        chunks = []
        for start in range(0, positions.numel(), self.max_forward_batch):
            pos = positions[start : start + self.max_forward_batch]
            n = pos.numel()
            input_ids = self.wt_tokens.expand(n, -1).clone()
            tok = self.token_index(pos)
            input_ids[torch.arange(n, device=self.device), tok] = self.mask_token_id
            with self._autocast(amp):
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=self.attention_mask.expand(n, -1),
                )
            logits = out.logits[torch.arange(n, device=self.device), tok]  # [n, V]
            chunks.append(logits.index_select(-1, self.aa_token_ids).float())
        logits = torch.cat(chunks, dim=0) / self.temperature

        # Exclude the wild-type residue: exactly 19 candidates per position.
        wt = self.wt_aa_idx[positions]
        logits = logits.masked_fill(
            F.one_hot(wt, N_AA).bool(), float("-inf")
        )
        return logits

    def _logits_for_batch(
        self, positions: torch.Tensor, deduplicate: bool = True, amp: bool = True
    ) -> torch.Tensor:
        """`[B, 20]` logits, computing each distinct position only once.

        Deduplication saves forward passes when `B > L`; multiplicity of the
        sampled mutations is preserved by the inverse mapping, so the
        training objective is unchanged.
        """
        positions = positions.to(self.device)
        if not deduplicate:
            return self._forward_logits(positions, amp=amp)
        unique, inverse = torch.unique(positions, return_inverse=True)
        return self._forward_logits(unique, amp=amp).index_select(0, inverse)

    # ------------------------------------------------------------- interface

    @torch.no_grad()
    def sample(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw `batch_size` single mutations.

        Positions are uniform over `0..L-1` (fixed throughout training);
        amino acids come from the tempered, wild-type-excluded softmax.
        Returns `(positions [B], amino_acids [B])`, both int64 and detached.
        """
        positions = torch.randint(
            self.L, (batch_size,), device=self.device, generator=generator
        )
        probs = self._logits_for_batch(positions).softmax(dim=-1)
        amino_acids = torch.multinomial(
            probs, num_samples=1, generator=generator
        ).squeeze(-1)
        return positions, amino_acids

    def ce_loss(
        self, positions: torch.Tensor, amino_acids: torch.Tensor
    ) -> torch.Tensor:
        """Per-sample masked cross entropy `[B]` (no reduction).

        Computed only at the masked residue, over the same 19 allowed amino
        acids used for sampling.  `amino_acids` is treated as a constant
        target -- no gradient flows through the sampled identity.
        """
        logits = self._logits_for_batch(positions)
        return F.cross_entropy(
            logits, amino_acids.to(self.device).detach(), reduction="none"
        )

    @torch.no_grad()
    def enumerate_probabilities(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Exact conditional distribution `p(aa | position)` as `[L, 20]`.

        Row `i` sums to 1 and has a hard zero at the wild-type amino acid.
        Combined with the uniform position prior this is the complete
        generative distribution over the 19L mutation space, which makes the
        distribution-level metrics in `metrics.py` exact.
        """
        positions = torch.arange(self.L, device=self.device)
        logits = self._forward_logits(positions, amp=False).to(dtype)
        probs = logits.softmax(dim=-1)
        # softmax of -inf is already exactly 0; make it explicit.
        probs[torch.arange(self.L, device=self.device), self.wt_aa_idx] = 0.0
        return probs

    def joint_probabilities(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """`p(position, aa)` as `[L, 20]`, summing to 1 over the whole table."""
        return self.enumerate_probabilities(dtype=dtype) / self.L

    # -------------------------------------------------------------- helpers

    def mutate(self, position: int, amino_acid: int) -> str:
        """Wild-type sequence with one substitution applied."""
        aa = CANONICAL_AA[int(amino_acid)]
        p = int(position)
        if aa == self.wild_type[p]:
            raise ValueError(f"substitution at {p} is the wild-type residue {aa}")
        return self.wild_type[:p] + aa + self.wild_type[p + 1 :]

    def mutation_name(self, position: int, amino_acid: int) -> str:
        p = int(position)
        return f"{self.wild_type[p]}{p + 1}{CANONICAL_AA[int(amino_acid)]}"

    def parameters(self):
        return self.model.parameters()

    def save_pretrained(self, path) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
