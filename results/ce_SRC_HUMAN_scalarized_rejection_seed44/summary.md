# Run `ce_SRC_HUMAN_scalarized_rejection_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -1.20797 | +1.043 |
| Mean expression (exact) | -2.15378 | -1.12049 | +1.033 |
| Expected best-of-10 activity (exact) | 3.59083 | 4.68653 | +1.096 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.520345 | +0.04149 |
| Joint entropy (nats) | 8.35396 | 7.09364 | -1.26 |
| Effective substitutions / position | 7.92346 | 2.24681 | -5.677 |
| Expected unique mutations in 10 | 9.98093 | 9.94476 | -0.03618 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
