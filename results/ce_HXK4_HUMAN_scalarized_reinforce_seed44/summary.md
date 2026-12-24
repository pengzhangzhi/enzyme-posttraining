# Run `ce_HXK4_HUMAN_scalarized_reinforce_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `8687c6e8ae921264...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.19739 | -0.318116 | +0.8793 |
| Mean expression (exact) | -0.982398 | -0.0260283 | +0.9564 |
| Expected best-of-10 activity (exact) | 0.822679 | 1.43209 | +0.6094 |
| Expected hypervolume of 10 (MC) | 0.52424 | 0.599782 | +0.07554 |
| Joint entropy (nats) | 8.59672 | 6.25023 | -2.346 |
| Effective substitutions / position | 11.6427 | 1.11426 | -10.53 |
| Expected unique mutations in 10 | 9.98738 | 9.90786 | -0.07951 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
