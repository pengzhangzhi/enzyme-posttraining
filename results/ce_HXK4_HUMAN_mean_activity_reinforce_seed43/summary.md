# Run `ce_HXK4_HUMAN_mean_activity_reinforce_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `8687c6e8ae921264...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.19739 | -0.330083 | +0.8673 |
| Mean expression (exact) | -0.982398 | -0.319243 | +0.6632 |
| Expected best-of-10 activity (exact) | 0.822679 | 1.39711 | +0.5744 |
| Expected hypervolume of 10 (MC) | 0.52424 | 0.585426 | +0.06119 |
| Joint entropy (nats) | 8.59672 | 6.42189 | -2.175 |
| Effective substitutions / position | 11.6427 | 1.32293 | -10.32 |
| Expected unique mutations in 10 | 9.98738 | 9.9149 | -0.07247 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
