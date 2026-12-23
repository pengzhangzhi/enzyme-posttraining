# Run `ce_HXK4_HUMAN_hypervolume_seed43`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `8687c6e8ae921264...`
- code version: `d7e5c30-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.19739 | -0.63615 | +0.5612 |
| Mean expression (exact) | -0.982398 | -0.33856 | +0.6438 |
| Expected best-of-10 activity (exact) | 0.822679 | 1.38665 | +0.564 |
| Expected hypervolume of 10 (MC) | 0.52424 | 0.597699 | +0.07346 |
| Joint entropy (nats) | 8.59672 | 6.69964 | -1.897 |
| Effective substitutions / position | 11.6427 | 1.74649 | -9.896 |
| Expected unique mutations in 10 | 9.98738 | 9.92609 | -0.06129 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
