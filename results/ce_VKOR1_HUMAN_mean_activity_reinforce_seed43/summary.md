# Run `ce_VKOR1_HUMAN_mean_activity_reinforce_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -0.75862 | +1.913 |
| Mean expression (exact) | -1.79121 | -0.401827 | +1.389 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.51994 | +1.148 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.659987 | +0.07821 |
| Joint entropy (nats) | 7.47296 | 5.25465 | -2.218 |
| Effective substitutions / position | 10.7964 | 1.17457 | -9.622 |
| Expected unique mutations in 10 | 9.96325 | 9.74685 | -0.2164 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
