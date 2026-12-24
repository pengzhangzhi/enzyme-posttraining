# Run `ce_HXK4_HUMAN_best_of_n_rejection_seed44`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `8687c6e8ae921264...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.19739 | -0.830981 | +0.3664 |
| Mean expression (exact) | -0.982398 | -0.685093 | +0.2973 |
| Expected best-of-10 activity (exact) | 0.822679 | 1.32175 | +0.4991 |
| Expected hypervolume of 10 (MC) | 0.52424 | 0.567652 | +0.04341 |
| Joint entropy (nats) | 8.59672 | 7.10953 | -1.487 |
| Effective substitutions / position | 11.6427 | 2.63135 | -9.011 |
| Expected unique mutations in 10 | 9.98738 | 9.9427 | -0.04467 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
