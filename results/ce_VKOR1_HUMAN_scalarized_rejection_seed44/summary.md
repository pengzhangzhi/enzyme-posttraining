# Run `ce_VKOR1_HUMAN_scalarized_rejection_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -1.97702 | +0.6946 |
| Mean expression (exact) | -1.79121 | -1.06456 | +0.7267 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.40321 | +1.031 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.655073 | +0.07329 |
| Joint entropy (nats) | 7.47296 | 5.76961 | -1.703 |
| Effective substitutions / position | 10.7964 | 1.96571 | -8.831 |
| Expected unique mutations in 10 | 9.96325 | 9.80727 | -0.156 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
