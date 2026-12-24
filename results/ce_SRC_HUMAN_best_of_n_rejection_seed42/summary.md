# Run `ce_SRC_HUMAN_best_of_n_rejection_seed42`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -1.34626 | +0.905 |
| Mean expression (exact) | -2.15378 | -1.37759 | +0.7762 |
| Expected best-of-10 activity (exact) | 3.59083 | 5.00555 | +1.415 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.529509 | +0.05065 |
| Joint entropy (nats) | 8.35396 | 7.50858 | -0.8454 |
| Effective substitutions / position | 7.92346 | 3.40227 | -4.521 |
| Expected unique mutations in 10 | 9.98093 | 9.95694 | -0.02399 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
