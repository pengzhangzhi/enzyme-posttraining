# Run `calib_linear_seed46`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 46
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `7ba537dfff1eabc7...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.223215 | 0.252224 | +0.02901 |
| Mean expression (exact) | -0.779331 | -0.309961 | +0.4694 |
| Expected best-of-10 activity (exact) | 0.307669 | 0.324063 | +0.01639 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.488248 | +0.03487 |
| Joint entropy (nats) | 8.11427 | 6.33693 | -1.777 |
| Effective substitutions / position | 9.18079 | 1.55237 | -7.628 |
| Expected unique mutations in 10 | 9.97672 | 9.89988 | -0.07684 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
