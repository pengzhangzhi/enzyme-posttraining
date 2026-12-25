# Run `calib_lsc_seed42`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `61aa65f891f369ef...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -9.65916 | -6.02543 | +3.634 |
| Mean expression (exact) | -0.779331 | -0.331229 | +0.4481 |
| Expected best-of-10 activity (exact) | -0.84952 | -0.365642 | +0.4839 |
| Expected hypervolume of 10 (MC) | 0.613926 | 0.635337 | +0.02141 |
| Joint entropy (nats) | 8.11427 | 6.30533 | -1.809 |
| Effective substitutions / position | 9.18079 | 1.50408 | -7.677 |
| Expected unique mutations in 10 | 9.97672 | 9.89834 | -0.07838 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
