# Run `calib_lsc_paper_seed47`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 47
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b50b58fa8af26626...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.40961 | -1.09602 | +0.3136 |
| Mean expression (exact) | -0.779331 | -0.381538 | +0.3978 |
| Expected best-of-10 activity (exact) | -0.549087 | -0.476968 | +0.07212 |
| Expected hypervolume of 10 (MC) | 0.566015 | 0.588637 | +0.02262 |
| Joint entropy (nats) | 8.11427 | 6.38867 | -1.726 |
| Effective substitutions / position | 9.18079 | 1.63479 | -7.546 |
| Expected unique mutations in 10 | 9.97672 | 9.90213 | -0.07459 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
