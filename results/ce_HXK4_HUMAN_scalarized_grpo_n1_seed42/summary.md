# Run `ce_HXK4_HUMAN_scalarized_grpo_n1_seed42`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `8687c6e8ae921264...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.19739 | -0.380415 | +0.817 |
| Mean expression (exact) | -0.982398 | -0.0208921 | +0.9615 |
| Expected best-of-10 activity (exact) | 0.822679 | 1.31741 | +0.4947 |
| Expected hypervolume of 10 (MC) | 0.52424 | 0.590987 | +0.06675 |
| Joint entropy (nats) | 8.59672 | 6.24568 | -2.351 |
| Effective substitutions / position | 11.6427 | 1.1092 | -10.53 |
| Expected unique mutations in 10 | 9.98738 | 9.90793 | -0.07945 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
