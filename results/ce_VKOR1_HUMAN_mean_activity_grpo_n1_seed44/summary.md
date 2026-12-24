# Run `ce_VKOR1_HUMAN_mean_activity_grpo_n1_seed44`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -0.712916 | +1.959 |
| Mean expression (exact) | -1.79121 | -0.443907 | +1.347 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.55518 | +1.183 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.662683 | +0.0809 |
| Joint entropy (nats) | 7.47296 | 5.22622 | -2.247 |
| Effective substitutions / position | 10.7964 | 1.14165 | -9.655 |
| Expected unique mutations in 10 | 9.96325 | 9.74324 | -0.22 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
