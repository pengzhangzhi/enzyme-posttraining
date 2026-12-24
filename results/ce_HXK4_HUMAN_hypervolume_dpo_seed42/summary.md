# Run `ce_HXK4_HUMAN_hypervolume_dpo_seed42`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `8687c6e8ae921264...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.19739 | -0.576708 | +0.6207 |
| Mean expression (exact) | -0.982398 | -0.265055 | +0.7173 |
| Expected best-of-10 activity (exact) | 0.822679 | 1.29548 | +0.4728 |
| Expected hypervolume of 10 (MC) | 0.52424 | 0.587881 | +0.06364 |
| Joint entropy (nats) | 8.59672 | 6.53152 | -2.065 |
| Effective substitutions / position | 11.6427 | 1.47622 | -10.17 |
| Expected unique mutations in 10 | 9.98738 | 9.92024 | -0.06714 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
