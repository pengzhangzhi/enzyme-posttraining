# Run `ce_VKOR1_HUMAN_mean_activity_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `7891432-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -1.10491 | +1.567 |
| Mean expression (exact) | -1.79121 | -0.651758 | +1.139 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.00252 | +0.6303 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.626591 | +0.04481 |
| Joint entropy (nats) | 7.47296 | 5.56889 | -1.904 |
| Effective substitutions / position | 10.7964 | 1.60824 | -9.188 |
| Expected unique mutations in 10 | 9.96325 | 9.7838 | -0.1795 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
