# Run `ce_HXK4_HUMAN_best_of_n_grpo_seed44`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `8687c6e8ae921264...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.19739 | -0.829459 | +0.3679 |
| Mean expression (exact) | -0.982398 | -0.754362 | +0.228 |
| Expected best-of-10 activity (exact) | 0.822679 | 1.38911 | +0.5664 |
| Expected hypervolume of 10 (MC) | 0.52424 | 0.572268 | +0.04803 |
| Joint entropy (nats) | 8.59672 | 6.57759 | -2.019 |
| Effective substitutions / position | 11.6427 | 1.54581 | -10.1 |
| Expected unique mutations in 10 | 9.98738 | 9.92157 | -0.06581 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
