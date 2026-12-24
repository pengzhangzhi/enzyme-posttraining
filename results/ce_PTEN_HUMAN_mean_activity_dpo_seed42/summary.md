# Run `ce_PTEN_HUMAN_mean_activity_dpo_seed42`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `434a0ae0b8dddf90...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.64624 | -0.636782 | +1.009 |
| Mean expression (exact) | -2.71566 | -2.03037 | +0.6853 |
| Expected best-of-10 activity (exact) | 0.824275 | 1.41996 | +0.5957 |
| Expected hypervolume of 10 (MC) | 0.647048 | 0.696084 | +0.04904 |
| Joint entropy (nats) | 8.28444 | 6.64791 | -1.637 |
| Effective substitutions / position | 9.83059 | 1.91358 | -7.917 |
| Expected unique mutations in 10 | 9.97942 | 9.91951 | -0.05991 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
