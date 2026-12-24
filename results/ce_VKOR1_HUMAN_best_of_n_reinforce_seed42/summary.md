# Run `ce_VKOR1_HUMAN_best_of_n_reinforce_seed42`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `f0beb5ef337445a0...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.67161 | -2.17369 | +0.4979 |
| Mean expression (exact) | -1.79121 | -1.39261 | +0.3986 |
| Expected best-of-10 activity (exact) | 1.3722 | 2.53517 | +1.163 |
| Expected hypervolume of 10 (MC) | 0.581781 | 0.652206 | +0.07043 |
| Joint entropy (nats) | 7.47296 | 5.37792 | -2.095 |
| Effective substitutions / position | 10.7964 | 1.32866 | -9.468 |
| Expected unique mutations in 10 | 9.96325 | 9.76194 | -0.2013 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
