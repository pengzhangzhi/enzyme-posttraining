# Run `calib_lsc_paper_seed42`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b50b58fa8af26626...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.40961 | -1.08207 | +0.3275 |
| Mean expression (exact) | -0.779331 | -0.388208 | +0.3911 |
| Expected best-of-10 activity (exact) | -0.549087 | -0.472951 | +0.07614 |
| Expected hypervolume of 10 (MC) | 0.566015 | 0.587812 | +0.0218 |
| Joint entropy (nats) | 8.11427 | 6.46351 | -1.651 |
| Effective substitutions / position | 9.18079 | 1.76183 | -7.419 |
| Expected unique mutations in 10 | 9.97672 | 9.90629 | -0.07042 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
