# Run `ce_PTEN_HUMAN_scalarized_dpo_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `434a0ae0b8dddf90...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.64624 | -0.79953 | +0.8467 |
| Mean expression (exact) | -2.71566 | -0.869514 | +1.846 |
| Expected best-of-10 activity (exact) | 0.824275 | 1.39445 | +0.5702 |
| Expected hypervolume of 10 (MC) | 0.647048 | 0.721958 | +0.07491 |
| Joint entropy (nats) | 8.28444 | 6.57484 | -1.71 |
| Effective substitutions / position | 9.83059 | 1.77874 | -8.052 |
| Expected unique mutations in 10 | 9.97942 | 9.91632 | -0.0631 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
