# ProteinDPO: literature assessment and comparability

**Why this document exists.** The Phase 6 brief adds "DPO, motivated by
ProteinDPO" to the baseline set. Before any number is reported we have to be
able to say exactly what the published method is, whether its checkpoint can
be evaluated under our protocol, and -- if not -- precisely what our DPO row
is and is not. The short answer is that a head-to-head row is **not
justified**, and our DPO arm is labelled accordingly everywhere.

## 0. Sources

| Source | URL | Status |
|---|---|---|
| Nature Methods paper | <https://doi.org/10.1038/s41592-026-03137-3> | Paywalled at nature.com; read in full from the open-access PMC deposit <https://pmc.ncbi.nlm.nih.gov/articles/PMC13541614/> (CC-BY 4.0) |
| Preprint | bioRxiv <https://doi.org/10.1101/2024.05.20.595026> | Body not read (bioRxiv returned HTTP 429). Title/authors/abstract verified via Europe PMC `PPR855510` |
| Official repo | <https://github.com/evo-design/protein-dpo> | Read in full: README, `environment.yml`, `sample.py`, `score.py`, `score_complex.py`, git tree, all 13 issues |
| Checkpoint | <https://doi.org/10.5281/zenodo.11218181> | Zenodo API read; open access, MIT |
| **Supplementary Code 1** (the training code) | `41592_2026_3137_MOESM3_ESM.zip`, 33,968 B | **Recovered and read in full**: 11 Python files, 2,010 LOC. The PMC download serves an HTML interstitial; the file came from the Europe PMC `supplementaryFiles` bundle, a streaming zip whose data descriptors need manual local-header extraction |
| ProteinGym reference | `reference_files/DMS_substitutions.csv` (217 substitution assays) | Read and queried directly |

Citation: Widatalla T., Borah A. A., King S. H., Driscoll C. L., Rafailov R.,
Hie B. L., *Nature Methods* **23**, 1805-1813 (2026).

## 1. Original model architecture

**ESM-IF1** (Hsu et al. 2022): a **structure-conditioned, autoregressive
inverse-folding model** -- a GVP geometric encoder over backbone coordinates
feeding a transformer decoder over the amino-acid vocabulary. Sequence
log-likelihood is the **sum of per-position log-probabilities over the whole
sequence**. The repo loads `esm_if1_gvp4_t16_142M_UR50.pt`; the parameter
count is not stated in the paper and ESM's own README is self-inconsistent
(filename "142M", model table "124M"), so we write "~142M" and do not assert a
figure. Full-parameter fine-tune; no adapters.

**Structure conditioning is the single most important compatibility fact.**
Both `score.py` and `score_complex.py` require a `WT_name` column holding a
**path to a PDB file** and extract coordinates with
`esm.inverse_folding.util.load_structure`. No structure, no score.

## 2. Original supervision and preference data

* **Dataset**: the Megascale proteolysis dataset of Tsuboyama et al., *Nature*
  **620**:434-444 (2023), version "v2 4/20/2023". ~1.84M variants over 479
  domains raw; after dropping measurements the Megascale authors marked
  unreliable, **~660,000 variants over 403-405 domains**. (The paper says 403
  in two places and 405 in Methods; we quote the range and flag it.)
* Insertions and deletions were dropped; single and double substitutions kept.
* **Property: thermodynamic folding stability**, trained on absolute **ΔG**
  (the authors report negligible difference against ΔΔG).
* **Domain size 40-72 residues** (stated as 40-75 elsewhere in the paper).
* **Splits**: FoldSeek `easy-cluster` at 50% alignment, clusters assigned
  randomly 90/5/5 to train/validation/test.
* **Pair construction**: candidates for one native backbone are ranked by
  label and paired by a "gap level" heuristic in [0,1]; **0.5** was selected
  on validation. K = 2 for the paired and weighted objectives, K = 3 for
  ranked.
* **Number of preference pairs is not stated in the sources we read.**
  (~330k follows arithmetically from 660k variants with all-sequences-used
  pairing, but that is our inference, not a published number.)

## 3. Public checkpoints

* **One checkpoint, openly downloadable, no request required**:
  `paired_weights.pt.zip`, 526,918,292 bytes, MIT, at
  <https://doi.org/10.5281/zenodo.11218181>.
* **Only the `paired` objective is released.** Several headline numbers are
  range upper bounds attributable to the `ranked` or `weighted` variants,
  which are **not** downloadable.
* **The GitHub repo contains no training code**, despite its README claiming
  to. The full tree is `.gitignore`, `LICENSE`, `README.md`,
  `environment.yml`, `sample.py`, `score.py`, `score_complex.py`, two example
  CSVs and `weights/.gitkeep`. Issues #3, #10 and #12 (open) all ask for it;
  the maintainer replied on #3 "Yes there is! Not sure when we will get around
  to this but sometime soon."
* **The training code IS published -- as Nature Methods Supplementary Code 1,
  not on GitHub.** We recovered and read it: `train_dpo.py` (323 LOC),
  `get_ref_lls.py`, `refold_samples.py`, `sample.py`, and
  `utils/{loss,datasets,data_utils,train_utils,sample_utils,env}.py`. It is a
  complete trainer with wandb logging, early stopping at `--patience 3`, and a
  gap curriculum. **Any claim that ProteinDPO's training code is unavailable
  is wrong** -- but it is effectively undiscoverable from the repository.
* **The splits and the training CSVs are still unavailable.** Confirmed from
  the code: `train_dpo.py` reads
  `data/{dataset_folder}/processed_csvs/{dataset_name}.csv` (default
  `640k_no_test_dGML.csv`), and the supplementary archive ships **zero data
  files** -- only `.py`, `environment.yml` and `.gitignore`. Issue #7 asked for
  the FoldSeek split assignments and they were not released. **No independent
  leakage audit is possible.**
* The trainer's `--max_len` defaults to **80**: the input pipeline was built
  for the 40-72 aa Megascale regime and nothing else.

## 4. Original evaluation protocol

Metrics are **Pearson R, Spearman ρ and AUROC** throughout -- i.e. *ranking
quality*, not properties of a sampled distribution. Benchmarks: Megascale
holdout (5% clustered test split), Megascale double mutants (n = 20,202) vs
ThermoMPNN, FireProt homolog-free (2,578), S669 (669), SKEMPIv2 (6,487),
AB-Bind (1,011), antibody Tm (483), a generation study (500 samples each for
PDB 1STN/1PHP/4P79, scored by Rosetta `cart_ddg` REU and ESMFold
scTM/pLDDT), and a wet-lab H5N1 hemagglutinin campaign (45 designs, 27
stabilizing, up to +17 °C Tm).

Headline numbers: Megascale holdout Pearson R **0.55** (vanilla ESM-IF1) →
**0.59** (SFT) → **0.72-0.73** (ProteinDPO); AUROC **0.74 → 0.76 →
0.82-0.84**. S669 R **0.44-0.47** vs ThermoMPNN 0.43. FireProt homolog-free R
**0.6** vs ThermoMPNN **0.65** (ProteinDPO loses). On double mutants with
additive scoring ProteinDPO loses (0.36-0.40 vs 0.41) and with whole-sequence
scoring it wins (0.44-0.48) -- a scoring-mode effect, not a capacity effect.

Ranges such as "0.72-0.73" span the three DPO objectives; they are **not error
bars**. There are no confidence intervals or seed replicates on any of the
reported correlations.

## 5. The exact objective, verified against the released code

The reference policy is **frozen vanilla ESM-IF1 with precomputed
log-likelihoods** -- confirmed by `get_ref_lls.py`, which runs `model.eval()`
over the dataset and dumps `{dataset}_lls.json`. Static, no EMA.
Log-likelihoods are whole-sequence sums, so the implicit reward is
sequence-level, never token-level.

**Paired** (the released checkpoint) -- Eq. 10 / Algorithm 2 /
`utils/loss.py::dpo_pair_loss`:

```python
policy_logratios = policy_pos_logprobs - policy_neg_logprobs
ref_logratios    = ref_pos_logprobs    - ref_neg_logprobs
loss = -F.logsigmoid(beta * (policy_logratios - ref_logratios)).mean()
```

Canonical Rafailov DPO with the backbone as the prompt. The code also exposes
`no_ref=True`, dropping the reference entirely -- an ablation the paper does
not report.

**Weighted** (new in this paper) -- Eq. 15-17 / Algorithm 4 /
`dpo_scalar_loss`:

```python
log_ratios = beta * (policy_log_probs - ref_log_probs)   # (batch, K)
return F.cross_entropy(log_ratios, weights)              # soft targets
```

with the targets built in `datasets.py` as
`weights = F.softmax(torch.tensor([dG_pos / T, dG_neg / T]))`. So it is
**literally soft-target cross entropy over K candidates**, where the logits
are implicit DPO rewards and the targets are a Boltzmann distribution over the
scalar labels -- exactly the `D_KL[w || w_theta]` the paper motivates.

**Ranked** -- Eq. 9 / Algorithm 3 / `dpo_rank_loss`: Plackett-Luce over K
ranked sequences with `r_k = beta (log p_t(y_k|X) - log p_ref(y_k|X))`.

### Paper/code discrepancies, for anyone citing an equation

1. **Ranked loss: where sigma goes.** Algorithm 3 line 15 applies
   `-log sigma(r_k - s_k)` *inside* the k-loop; the code accumulates
   `log_ratio` across all k and applies one `-F.logsigmoid(loss).mean()`
   *after* the loop. These are not the same objective.
2. **Temperature T.** Algorithm 4 line 12 shows `log softmax(r_k / T)` on the
   policy side; Eq. 15 does not, and neither does the code -- T appears only in
   constructing the weights. Algorithm 4 disagrees with both.
3. **Weight decay.** Methods say "decay of 0.1"; `train_dpo.py` defaults to
   `--weight_decay 0.01`.
4. **Dead code.** `simpo_loss` and `ipo_loss` are unreported and unused; the
   latter contains a typo (`subraction_term`) and would raise if called.

Beyond gap level 0.5, `DPOPairDataset.make_pairs` also implements
`gap_level = -1.0` (random pairing), a `'binary'` mode, and an undocumented
**curriculum** that decays the gap from 1 to 0.01 across epochs.

Hyperparameters, verbatim: **beta = 0.1**, learning rate **1e-7**, ≤30 epochs,
Adam (0.9, 0.98, 1e-8, decay 0.1), batch 32 (paired/weighted) or 8 (ranked),
0.1 Å coordinate noise, one H100 80 GB. Every code default matches
(`--beta 0.1`, `--learning_rate 1e-7`, `--epochs 30`, `--batch_size 32`,
`--noise_level 0.1`), except the weight decay noted above.

## 6. Generator or scorer?

Both, but **every reported correlation and AUROC, and the wet-lab design
ranking, is scoring-mode**: ranking candidates by likelihood. The only
generation-as-generation evaluation is 500 samples on three unrelated
backbones scored by Rosetta energy and ESMFold self-consistency, with no
experimental validation and no fitness-predictor evaluation of the sampled
distribution.

**Consequence for us:** our metrics are properties of a *sampled
distribution* (expected best-of-10, expected hypervolume@10). **ProteinDPO
has no published number of that kind.**

## 7. Data overlap with our six targets

We queried ProteinGym's `DMS_substitutions.csv` directly.

| Target | Residues | Study | In Megascale? |
|---|---|---|---|
| OXDA_RHOTO | 364 | Vanella 2023 | **No** |
| CP2C9_HUMAN | 490 | Amorosi 2021 | **No** |
| HXK4_HUMAN | 465 | Gersing 2022/2023 | **No** |
| PTEN_HUMAN | 403 | Matreyek 2021 / Mighell 2018 | **No** |
| VKOR1_HUMAN | 163 | Chiasson 2020 | **No** |
| SRC_HUMAN | 536 | Ahler 2019 / Chakraborty 2022 / Nguyen 2022 | **No** |

1. **For our six targets there is no direct training-set overlap.** None is
   Tsuboyama-derived; all are 163-536 aa multi-domain proteins measured by
   activity, abundance or binding, not by the Tsuboyama proteolysis assay.
2. ProteinGym *does* contain **64 Tsuboyama-2023 stability assays** (37-72 aa).
   Any benchmark including one of those is hard leakage for ProteinDPO. Ours
   includes none.
3. **Residual, unverifiable concern:** Megascale domains are 40-72-residue
   domains drawn from the PDB, and SRC_HUMAN contains SH3 and SH2 domains.
   Whether a homologous domain sits in ProteinDPO's training split **cannot be
   determined** -- the split assignments are unpublished. Recorded as a
   bounded caveat, not resolved in either direction.
4. **ProteinGym is never mentioned in the ProteinDPO paper** (zero occurrences
   in the full text). **There is no published ProteinDPO number on any
   ProteinGym assay.**

## 8. Differences from our setup

| Axis | ProteinDPO (published) | This benchmark |
|---|---|---|
| Conditioning | Backbone coordinates are the prompt; a PDB per target is required | Sequence-level generator over single mutants of one wild-type enzyme |
| Output distribution | Full autoregressive law over whole sequences | Categorical law over the 19L single-mutant space, exactly enumerable |
| Supervision | Real wet-lab ΔG from a 1.84M-measurement assay | A fitness predictor's scores as rewards -- a learned, possibly miscalibrated surrogate |
| Breadth | 403-405 distinct backbones; cross-fold generalization is the paper's claim | Six enzymes, each post-trained separately |
| Objective | Contrastive, reference-anchored, beta = 0.1, frozen precomputed `p_ref`; KL-to-reference is structural | Reward-weighted masked cross entropy; **no reference model and hence no KL anchor** |
| Loss granularity | Sequence-level implicit reward | Position-level masked CE weighted by a sample-level reward |
| Property | Thermodynamic folding stability only | Enzyme catalytic activity / abundance -- not monotone in stability |

**The sharpest overlap, stated plainly because a reviewer will find it:**
ProteinDPO's **"weighted" objective is itself a reward-weighted cross
entropy** (the paper's own Algorithm 4 comments it as such). The real
distinction is not "ours is reward-weighted CE and theirs is DPO". It is that
ProteinDPO's weighted CE is taken over a **softmax across K candidate
sequences of implicit rewards** `beta (log p_t - log p_ref)` -- still
reference-anchored, still contrastive across candidates, still sequence-level
-- whereas ours reweights **token likelihoods at masked positions absolutely**,
with no reference model and no cross-candidate normalization. The weighted
checkpoint is not released.

## 9. Is a direct numerical comparison justified?

**No -- not as a head-to-head row in a results table.** In descending order of
severity:

1. **Different input modality.** ProteinDPO cannot be evaluated without
   per-target backbones. Supplying predicted structures the original authors
   never used is a new experimental condition, not a reproduction.
2. **Different property.** Trained and validated exclusively on folding
   stability of 40-72-residue domains; our targets are catalytic/abundance
   fitness of 163-536-residue multi-domain enzymes. The paper's own
   generalization evidence stops at binding affinity and antibody Tm, both
   still thermodynamic.
3. **No overlapping published number.** ProteinGym is absent from the paper;
   none of its seven benchmarks intersects our six assays. There is nothing to
   quote.
4. **Generator-metric mismatch.** Our metrics are properties of a sampled
   distribution; ProteinDPO's only generative evaluation is Rosetta REU on
   three unrelated backbones.
5. **Checkpoint asymmetry.** Only `paired` is downloadable; several headline
   numbers come from checkpoints that are not.
6. **Unpublished splits.** Leakage cannot be certified either way for any
   Megascale-derived assay.
7. **Reward provenance.** Real ΔG measurements versus a surrogate predictor.
   Even a methodologically perfect comparison would be confounded by reward
   quality.

### What we therefore do

* ProteinDPO is cited as **prior art for preference-based post-training of
  protein generative models** -- which it is, and which nobody will dispute.
* Its **own** benchmark delta is reported where relevant (Megascale holdout
  Pearson R 0.55 → 0.72-0.73; AUROC 0.74 → 0.82-0.84), attributed to its own
  benchmark, as evidence that alignment-style post-training helps in its own
  regime.
* **We do not run the released checkpoint on our targets.** Doing so would
  require inventing structures and would test transfer, not the objective.
* Our DPO row is **"DPO-style objective (our implementation, after Widatalla
  et al. 2026)"** -- pairs constructed from our own fitness predictor's
  marginal rewards, our own generator as both policy and frozen reference,
  beta selected on our own development target. It is **never** labelled a
  reproduction of ProteinDPO.
* **Our paired loss is term-for-term the authors' `dpo_pair_loss`.** We can now
  say that against their actual code rather than against the paper's equation.
  One subtlety in our favour: our generator's log-likelihood of a sample is
  `log p(aa | position) - log L`, and the `- log L` term appears in all four
  log-probabilities of the DPO log-ratio, so it cancels exactly. Our implicit
  reward is therefore the full sequence-level log-ratio of our generator, the
  same quantity ProteinDPO uses, not a per-token surrogate of it.
* We use **beta = 0.1** in our grid, which is also ProteinDPO's published and
  coded value. What it isolates is the thing a reviewer
  actually wants isolated: *contrastive, reference-anchored, sign-only
  supervision* versus *absolute reward-weighted reweighting*, with every other
  factor held fixed.

### Suggested manuscript wording

> ProteinDPO (Widatalla et al., Nat. Methods 2026) post-trains the
> structure-conditioned inverse-folding model ESM-IF1 on ~660,000
> experimental folding-stability measurements from ~403 small protein domains
> (40-72 residues) with a DPO objective (beta = 0.1, frozen reference policy).
> It is not directly comparable to our setting: it requires backbone
> coordinates as input, optimizes thermodynamic stability rather than
> catalytic fitness, and reports no results on ProteinGym-style DMS assays.
> We therefore compare against a DPO-style objective reimplemented within our
> own single-target, sequence-level framework, following the authors' released
> training code, rather than against the published model.

## 10. Verified vs unverified

**Verified.** Authors and venue; ESM-IF1 base, structure-conditioned, full
fine-tune; Megascale v2 (2023-04-20), ~660k variants / 403-405 domains, indels
dropped, trained on ΔG, domains 40-72 aa; FoldSeek 50% / 90-5-5 splits,
assignments unreleased; gap level 0.5, K = 2 or 3; all three objectives'
equations; beta = 0.1, lr 1e-7, ≤30 epochs, batch 32/8, 0.1 Å noise, frozen
precomputed reference, 1x H100; only `paired` released (526,918,292 B, MIT,
open); the GitHub repo has no training code but Supplementary Code 1 does
(11 files, 2,010 LOC, read in full) and ships no data; the three loss
implementations and the four paper/code discrepancies; `--max_len 80`; all
eight evaluation benchmarks and their sizes; the headline correlations; ProteinGym never mentioned; none of our six
targets is Tsuboyama-derived; ProteinGym contains 64 Tsuboyama assays.

**Could not verify.** The number of preference pairs. The parameter count
(paper states none; ESM's README is self-inconsistent). 403 vs 405 domains and
40-72 vs 40-75 residues (the paper states both). Absolute correlation values
on SKEMPIv2 and AB-Bind (text gives only deltas; the absolutes are in Fig. 3b,
not read as a figure). Per-objective breakdowns behind each reported range
(Extended Data tables, not read as tables -- the 4.8 MB Supplementary
Information PDF `41592_2026_3137_MOESM2_ESM.pdf` was extracted but not read
and probably resolves both this and the 403/405 question). The bioRxiv
preprint body. **Whether any domain
homologous to SRC_HUMAN's SH3/SH2 sits in ProteinDPO's training split.**
Per-objective breakdowns behind each reported range. Any ProteinDPO result on
an enzyme-activity DMS assay -- none exists.

## 11. Reproduction gotchas, if anyone does run the checkpoint

* In `score.py`, mutation positions parsed from `mut_type` are **0-indexed**
  (`assert mut_res == seq[mut_idx]`), although `sample.py --fixed_pos` is
  documented as 1-indexed. Verified against
  `example/fireprot_homologue_free.csv`.
* `score.py` writes `pd.DataFrame(outputs_dict).T` -- the output CSV is
  **transposed**.
