# Run `ce_VKOR1_HUMAN_best_of_n_grpo_seed42`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -2.52678 | +0.1448 |
| Mean expression (exact) | -1.79121 | -1.82305 | -0.03185 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.50332 | +1.131 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.64915 | +0.06737 |
| Joint entropy (nats) | 7.47296 | 5.48192 | -1.991 |
| Effective substitutions / position | 10.7964 | 1.47428 | -9.322 |
| Expected unique mutations in 10 | 9.96325 | 9.7762 | -0.1871 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
