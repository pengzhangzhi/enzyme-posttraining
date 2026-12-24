# Run `ce_PTEN_HUMAN_best_of_n_rejection_seed43`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `434a0ae0b8dddf90...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.64624 | -1.16244 | +0.4838 |
| Mean expression (exact) | -2.71566 | -2.39144 | +0.3242 |
| Expected best-of-10 activity (exact) | 0.824275 | 1.62374 | +0.7995 |
| Expected hypervolume of 10 (MC) | 0.647048 | 0.712113 | +0.06506 |
| Joint entropy (nats) | 8.28444 | 7.16046 | -1.124 |
| Effective substitutions / position | 9.83059 | 3.19479 | -6.636 |
| Expected unique mutations in 10 | 9.97942 | 9.94029 | -0.03913 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
