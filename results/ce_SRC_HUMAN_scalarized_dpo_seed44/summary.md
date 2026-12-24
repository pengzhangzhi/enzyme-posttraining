# Run `ce_SRC_HUMAN_scalarized_dpo_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -0.807385 | +1.444 |
| Mean expression (exact) | -2.15378 | -0.816478 | +1.337 |
| Expected best-of-10 activity (exact) | 3.59083 | 4.58391 | +0.9931 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.514735 | +0.03588 |
| Joint entropy (nats) | 8.35396 | 7.05462 | -1.299 |
| Effective substitutions / position | 7.92346 | 2.16081 | -5.763 |
| Expected unique mutations in 10 | 9.98093 | 9.94366 | -0.03728 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
