# Run `ce_PTEN_HUMAN_best_of_n_seed43`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `434a0ae0b8dddf90...`
- code version: `7891432-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.64624 | -0.974121 | +0.6721 |
| Mean expression (exact) | -2.71566 | -2.1802 | +0.5355 |
| Expected best-of-10 activity (exact) | 0.824275 | 1.72499 | +0.9007 |
| Expected hypervolume of 10 (MC) | 0.647048 | 0.713224 | +0.06618 |
| Joint entropy (nats) | 8.28444 | 6.81324 | -1.471 |
| Effective substitutions / position | 9.83059 | 2.2576 | -7.573 |
| Expected unique mutations in 10 | 9.97942 | 9.92655 | -0.05287 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
