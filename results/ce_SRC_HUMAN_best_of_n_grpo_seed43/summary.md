# Run `ce_SRC_HUMAN_best_of_n_grpo_seed43`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -1.95503 | +0.2962 |
| Mean expression (exact) | -2.15378 | -1.91209 | +0.2417 |
| Expected best-of-10 activity (exact) | 3.59083 | 5.5757 | +1.985 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.54945 | +0.07059 |
| Joint entropy (nats) | 8.35396 | 7.01185 | -1.342 |
| Effective substitutions / position | 7.92346 | 2.07035 | -5.853 |
| Expected unique mutations in 10 | 9.98093 | 9.93956 | -0.04138 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
