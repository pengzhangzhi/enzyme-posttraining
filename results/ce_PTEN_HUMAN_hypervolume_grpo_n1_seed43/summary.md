# Run `ce_PTEN_HUMAN_hypervolume_grpo_n1_seed43`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `434a0ae0b8dddf90...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.64624 | -1.14895 | +0.4973 |
| Mean expression (exact) | -2.71566 | -1.39067 | +1.325 |
| Expected best-of-10 activity (exact) | 0.824275 | 1.63894 | +0.8147 |
| Expected hypervolume of 10 (MC) | 0.647048 | 0.753104 | +0.1061 |
| Joint entropy (nats) | 8.28444 | 6.16655 | -2.118 |
| Effective substitutions / position | 9.83059 | 1.18248 | -8.648 |
| Expected unique mutations in 10 | 9.97942 | 9.89695 | -0.08248 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
