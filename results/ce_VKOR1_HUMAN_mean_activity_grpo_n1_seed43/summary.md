# Run `ce_VKOR1_HUMAN_mean_activity_grpo_n1_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -0.722205 | +1.949 |
| Mean expression (exact) | -1.79121 | -0.350213 | +1.441 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.49606 | +1.124 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.655393 | +0.07361 |
| Joint entropy (nats) | 7.47296 | 5.24509 | -2.228 |
| Effective substitutions / position | 10.7964 | 1.16339 | -9.633 |
| Expected unique mutations in 10 | 9.96325 | 9.74639 | -0.2169 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
