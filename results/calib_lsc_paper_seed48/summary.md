# Run `calib_lsc_paper_seed48`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 48
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b50b58fa8af26626...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.40961 | -1.06836 | +0.3412 |
| Mean expression (exact) | -0.779331 | -0.33425 | +0.4451 |
| Expected best-of-10 activity (exact) | -0.549087 | -0.466265 | +0.08282 |
| Expected hypervolume of 10 (MC) | 0.566015 | 0.588887 | +0.02287 |
| Joint entropy (nats) | 8.11427 | 6.33519 | -1.779 |
| Effective substitutions / position | 9.18079 | 1.54966 | -7.631 |
| Expected unique mutations in 10 | 9.97672 | 9.89998 | -0.07673 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
