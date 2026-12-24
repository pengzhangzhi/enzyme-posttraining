# Run `ce_SRC_HUMAN_best_of_n_rejection_seed43`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -1.39254 | +0.8587 |
| Mean expression (exact) | -2.15378 | -1.39857 | +0.7552 |
| Expected best-of-10 activity (exact) | 3.59083 | 5.14782 | +1.557 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.532784 | +0.05393 |
| Joint entropy (nats) | 8.35396 | 7.53354 | -0.8204 |
| Effective substitutions / position | 7.92346 | 3.48828 | -4.435 |
| Expected unique mutations in 10 | 9.98093 | 9.9574 | -0.02354 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
