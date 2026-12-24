# Run `ce_VKOR1_HUMAN_scalarized_reinforce_seed43`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -0.828282 | +1.843 |
| Mean expression (exact) | -1.79121 | -0.0505575 | +1.741 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.41894 | +1.047 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.665084 | +0.0833 |
| Joint entropy (nats) | 7.47296 | 5.17825 | -2.295 |
| Effective substitutions / position | 10.7964 | 1.08817 | -9.708 |
| Expected unique mutations in 10 | 9.96325 | 9.73714 | -0.2261 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
