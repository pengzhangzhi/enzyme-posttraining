# Run `ce_HXK4_HUMAN_hypervolume`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `8687c6e8ae921264...`
- code version: `1b716c4-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.19739 | -0.647229 | +0.5502 |
| Mean expression (exact) | -0.982398 | -0.397051 | +0.5853 |
| Expected best-of-10 activity (exact) | 0.822679 | 1.42865 | +0.606 |
| Expected hypervolume of 10 (MC) | 0.52424 | 0.60134 | +0.0771 |
| Joint entropy (nats) | 8.59672 | 6.68604 | -1.911 |
| Effective substitutions / position | 11.6427 | 1.72289 | -9.92 |
| Expected unique mutations in 10 | 9.98738 | 9.92558 | -0.0618 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
