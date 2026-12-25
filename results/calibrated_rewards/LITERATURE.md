# Experiment G, §5: literature review

Five papers, read for what they actually establish and under which
assumptions. The division that matters for Experiment G is stated first,
because it is the one the results turn on.

## The division: estimation versus post-training

| Paper | What it demonstrates | Generator trained? |
|---|---|---|
| Prediction-Powered Inference (2301.09633) | valid confidence intervals from ML predictions | no |
| Calibeating PPI (2604.21260) | calibrating a score improves semi-supervised **mean estimation** | no |
| Transforming and Combining Rewards (2402.00742) | a reward transform improves **RLHF win rates** | yes |
| Reward Model Ensembles (2310.02743) | conservative aggregation mitigates **overoptimization** | yes |
| Scaling Laws for RM Overoptimization (2210.10760) | empirical characterization of the proxy-gold gap | yes (as the object of study) |

Two of the five calibrate a predictor, and neither trains a generator with it.
Two train generators, and neither calibrates toward a conditional mean --- they
*transform* or *aggregate* rewards for a different reason. **No paper in this
set demonstrates that conditional-mean calibration of a reward model improves
generative post-training.** Experiment G is testing a conjunction that the
literature supports only in its two halves separately, and §5 of the results
shows the halves come apart.

---

## 1. Transforming and Combining Rewards for Aligning LLMs (arXiv:2402.00742, ICML 2024)

**Method.** For alignment by KL-regularized utility maximization, whose
optimum is `π* ∝ π₀ · exp(u/γ)`, the paper asks what utility makes the target
`π_target ∝ π₀ · p(G=1 | x,y)^(1/γ)`, where `G=1` means "preferred to a
reference response `y_ref(x)`". The answer forces `u = log p(G=1 | x,y)`, and
under Bradley-Terry this is (Theorem 1):

```
u(x, y) = log σ( r(x, y) − r_ref(x) )
```

with `r_ref(x) = r(x, y_ref(x))`. There is **no scale parameter**: the
Bradley-Terry logit scale is the scale. The reference is per-prompt, not a
global constant, because Bradley-Terry rewards are identified only up to an
additive `C(x)`. The stated default is the 85th quantile of base-distribution
rewards. For combining N properties, `u = Σᵢ log σ(rᵢ − rᵢ_ref)`, which is
`log P(all good)` and so corresponds to a logical AND.

**Assumptions.** Bradley-Terry holds; alignment is KL-regularized utility
maximization; for aggregation, conditional independence of the per-property
"good" events. The reference is a hyperparameter the paper does not derive.

**Evidence.** Anthropic Helpfulness (44K) and Harmlessness (42K); T5-base
(220M) reward models; a PaLM-2-XXS policy; PPO over a KL sweep. Transformed
rewards dominate raw rewards at every KL level, and raw-reward training shows
reward hacking at high KL. Win rates are judged by automated models, not
humans. Ablations report that centering alone does not help and that a
log-sigmoid with a *constant* reference hurts.

**Limitations.** Small models; automated judges; limited hyperparameter search;
the reference choice is acknowledged as "likely not optimal".

**Relevance, and why it does not transfer cleanly.** This is the closest paper
to Experiment G: a concave reward transform with diminishing returns at the
top, which is exactly the shape Experiment F's saturation finding motivates.
But its derivation is tied to the exponential tilt `exp(u/γ)`. This
repository's rule is `w = 1 + η · minmax_norm(g)`, where `minmax_norm` rescales
to [0,1] *within the batch*. That discards the absolute reward scale on which
`log σ` depends --- the very quantity the theorem exploits. So **only the shape
of LSC transfers here, not the method**, and Experiment G's `lsc` arms should
be read as testing a concave shape, not as a replication. The ablation finding
that a constant reference hurts is also a warning for the transplant: this
setting has no prompt, so the reference can only be a constant.

---

## 2. "Calibeating" Prediction-Powered Inference (arXiv:2604.21260, v2 Nov 2026)

**Method.** The black-box score `m(X)` is kept fixed and recalibrated on the
labeled sample by least squares, `f_n ∈ argmin_h P_n^L[(Y − h(m(X)))²]`, giving
`m*_n = f_n ∘ m`. The estimator is
`ψ̂ = ρ_n · P_n^L{m*_n} + (1 − ρ_n) · P_N^U{m*_n}` with `ρ_n = n/(n+N)`, which
takes an AIPW form when the calibration class contains constants.

**Calibration families analysed.** Linear (least squares on the slope and
intercept) and **isotonic** (nondecreasing, by PAVA). Platt scaling and
histogram binning are mentioned but not analysed. Linearly calibrated PPI is
shown to be first-order equivalent to PPI++.

**What is proved vs shown.** Proved asymptotically: isotonic calibration is
asymptotically linear with `‖m*_iso − m₀‖² = O_p(n^(−2/3))`, admits a Wald
interval, is efficient when `m₀ = μ₀`, and is at least as efficient as AIPW
applied to any nondecreasing transform of `m`. The asymptotic variance for a
fixed score `q` is `ρ₀Var[μ₀(X)] + E[Var(Y|X)] + (1−ρ₀)Var[q(X) − μ₀(X)]`,
minimized at `q = μ₀`. Shown empirically: simulations and three `ppi_py`
benchmarks, plus an LLM-judge application that estimates **evaluation means**.

**Limitations.** First-order asymptotics; finite-sample bias without
cross-fitting; isotonic regression is unstable at small `n` (coverage 0.814 to
0.871 at `n = 20`); gains are largest under substantial miscalibration and
small when the score is already calibrated.

**Relevance.** This is the theoretical warrant for Experiment G's §6.1
retrospective: isotonic calibration of a miscalibrated score should improve
mean estimation, and the variance formula says the gain scales with
`Var[q(X) − μ₀(X)]`, the score's departure from the conditional mean. G
confirms the *calibration* half of that (the fitted maps are far more accurate
conditional means, §3) and then finds the estimation half fails in a way the
paper's assumptions exclude: its theory is for i.i.d. draws from the labeled
population, whereas G's estimand is a mean under a **post-trained proposal**,
a heavily reweighted distribution that concentrates inside one score bin.
Calibration guarantees `E[Y | m(X)]` is right on average over the labeled
margin; it says nothing about the sub-population a reweighting selects within
a level set of `m`.

---

## 3. Prediction-Powered Inference (arXiv:2301.09633)

**Method.** Confidence intervals, not point estimation and not generation.
`θ̂^PP = (1/N)Σ f(X̃ᵢ) − (1/n)Σ(f(Xᵢ) − Yᵢ)` --- an imputed mean minus an
empirical rectifier. The predictor is used raw; there is no calibration step.

**Assumptions.** Labeled and unlabeled samples i.i.d. from a common
distribution; the predictor independent of the data; `n/N → p ∈ (0,1)` for the
asymptotics.

**Evidence.** Seven applications including protein disorder with AlphaFold
(10,803 residues), Galaxy Zoo (1.36M galaxies) and census regression (378,817
individuals), over 100 random splits. PPI intervals are narrower than classical
ones; the naive imputation approach fails to cover.

**Limitations.** Asymptotic; the nonasymptotic variant is conservative and not
recommended for linear regression; underpowered when the model is inaccurate
or the unlabeled set is small.

**Relevance.** Mostly as the baseline the Calibeating paper improves on, and as
the source of the rectifier idea. Its i.i.d. assumption is exactly what a
post-trained proposal violates, which is the mechanism G isolates in §5.

---

## 4. Reward Model Ensembles Help Mitigate Overoptimization (arXiv:2310.02743)

**Method.** Conservative aggregation of `k` proxy reward models (default
`k = 5`, different seeds): mean `R̄`; worst-case `min_i Rᵢ`; and
uncertainty-weighted `R̄ − λ · (1/k)Σ(Rᵢ − R̄)²` with `λ = 0.5`. This is not
calibration --- the reward scale is never mapped onto outcomes --- but
pessimism under model disagreement.

**Assumptions.** Reward models fixed during optimization; ensemble disagreement
is a usable uncertainty signal; a gold *reward model* stands in for humans.

**Evidence.** AlpacaFarm; Pythia-1.4B policy; proxy reward models at 7M, 44M
and 1.3B; a 7B gold reward model; label-noise settings at 0%, 25%, 35%;
best-of-n to `n = 12,500`. The headline is "up to 70%" improvement for BoN.
Note that in the reported PPO comparison the differences (60.2 ± 3.5,
62.2 ± 2.9, 63.0 ± 3.1) are smaller than their own standard deviations.

**Limitations.** One dataset; small models; offline RLHF only; the gold reward
is itself a model.

**Relevance, with a direct bearing on this repository.** The ensemble route is
the obvious alternative to calibration, and Experiment G's §2 audit shows why
it is unavailable here: the five MultiFit folds share 4/5 of their training
data, so on the evaluation population the ensemble scores +0.81 Spearman
against the fold-0 predictor's +0.55 --- not because it is better, but because
four of its five members trained on those labels. The paper's own caveat about
correlated ensemble members is, in this dataset, fatal. The PPO result also
sets a sobering precedent for G's own power problem: differences smaller than
the run-to-run spread are reported as findings there, and G declines to.

---

## 5. Scaling Laws for Reward Model Overoptimization (arXiv:2210.10760)

**Functional forms.** With `d = √KL`:

```
best-of-n:  R_bon(d) = d · (α_bon − β_bon · d),   KL_bon = log n − (n−1)/n
RL (PPO):   R_RL(d)  = d · (α_RL − β_RL · log d)
```

with `R(0) := 0`. Coefficients vary smoothly (roughly logarithmically) with
reward-model size and data size; `α_RL` is nearly constant across reward-model
sizes. The BoN form's peak is at `d = α_bon / (2β_bon)`. The paper fits on
`n ≤ 1000` and verifies by extrapolation to `n = 60,000`.

**The proxy-gold gap.** No closed form is given. The proxy score "appears to
eventually grow roughly linearly in √KL" and resisted a satisfactory fit.
Section 4.2.1 gives the identity that matters for calibration: for
`X̂ = X + Z`,

```
E[X | X̂ = x̂] = E[X] + (x̂ − E[X] − E[Z]) · Var(X)/(Var(X) + Var(Z)) + ε
```

which the paper calls regressional Goodhart and uses to interpret the `α` term.
Section 2.2 recalibrates the proxy reward models by rescaling logits --- a
positive affine map, which the paper notes does not affect best-of-n.

**Evidence.** A synthetic setup: a 6B gold reward model labels 100,000
comparisons for proxy models from 3M to 3B; policies at 1.2B and 6B.

**Limitations.** Synthetic; one environment; two policy sizes; adversarial
Goodhart not captured; KL called an inadequate cross-algorithm metric.

**Relevance.** Two points carry directly. First, the regressional-Goodhart
identity is the Gaussian special case of exactly what Experiment G fits
nonparametrically: it predicts the conditional mean is a *linear* shrinkage of
the score, which under this repository's affine-invariant weighting would make
calibration a provable no-op. G's measured conditional mean is **not** linear
(it is six times flatter in the bottom third than the top third), which is what
leaves any room for calibration at all --- and the measured gain is
correspondingly small. Second, the paper's own recalibration is affine and is
noted not to affect best-of-n, which is the same invariance Experiment G uses
as its null control.
