# Run `ce_VKOR1_HUMAN_hypervolume_grpo_seed42`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -2.13001 | +0.5416 |
| Mean expression (exact) | -1.79121 | -1.20942 | +0.5818 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.47852 | +1.106 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.661592 | +0.07981 |
| Joint entropy (nats) | 7.47296 | 5.38301 | -2.09 |
| Effective substitutions / position | 10.7964 | 1.33544 | -9.461 |
| Expected unique mutations in 10 | 9.96325 | 9.76256 | -0.2007 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
