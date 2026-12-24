# Run `ce_HXK4_HUMAN_mean_activity_rejection_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `8687c6e8ae921264...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.19739 | -0.777404 | +0.42 |
| Mean expression (exact) | -0.982398 | -0.664338 | +0.3181 |
| Expected best-of-10 activity (exact) | 0.822679 | 1.24179 | +0.4191 |
| Expected hypervolume of 10 (MC) | 0.52424 | 0.565451 | +0.04121 |
| Joint entropy (nats) | 8.59672 | 7.02562 | -1.571 |
| Effective substitutions / position | 11.6427 | 2.41956 | -9.223 |
| Expected unique mutations in 10 | 9.98738 | 9.93976 | -0.04762 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
