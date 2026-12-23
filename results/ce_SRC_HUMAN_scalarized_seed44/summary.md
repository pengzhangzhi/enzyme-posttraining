# Run `ce_SRC_HUMAN_scalarized_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `7891432-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -1.01412 | +1.237 |
| Mean expression (exact) | -2.15378 | -0.964454 | +1.189 |
| Expected best-of-10 activity (exact) | 3.59083 | 4.54524 | +0.9544 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.514429 | +0.03557 |
| Joint entropy (nats) | 8.35396 | 7.04052 | -1.313 |
| Effective substitutions / position | 7.92346 | 2.13057 | -5.793 |
| Expected unique mutations in 10 | 9.98093 | 9.94287 | -0.03806 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
