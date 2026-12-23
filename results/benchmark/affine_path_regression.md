# Regression check: did the `algorithms.py` refactor change the affine path?

`train.py` gained an algorithm dispatch in Phase 6. The dispatch fires only
when `cfg.algorithm != "affine_rwr"`, so the original affine code path should be
semantically unchanged. This is the check of that claim.

**Run.** `repro_ce_VKOR1_HUMAN_mean_activity_seed42` --- the same config, seed,
eta, step count and micro-batch as the Phase 4 run `ce_VKOR1_HUMAN_mean_activity`.

| Metric (exact) | Phase 4 (`a32aade`) | Phase 6 repro (`68e65b9`) | Delta | Relative |
|---|---|---|---|---|
| `expected_max_activity_N1` (= mean activity) | -1.044010 | -1.040985 | +0.003024 | 0.3% |
| `expected_max_activity_N2` | 0.329179 | 0.331434 | +0.002254 | 0.7% |
| `expected_max_activity_N10` | 2.224316 | 2.174520 | -0.049796 | 2.2% |
| `expected_max_activity_N100` | 4.686498 | 4.649283 | -0.037214 | 0.8% |
| `discovery_activity_q0.9_N10` | 0.896841 | 0.894014 | -0.002827 | 0.3% |

**What this does and does not establish.**

The two runs executed on **different GPU models** --- Phase 4 on an
A100-SXM4-80GB, the repro on an H200 --- because the Phase 6 sweep uses both
partitions. Different cuBLAS kernel selections make bitwise agreement
impossible by construction, so this check **cannot separate refactor drift from
cross-device nondeterminism**, and no claim of bit-exactness is made.

What it does establish is a bound: the affine path after the refactor lands
within 2.2% relative on expected best-of-10 and within 0.3--0.8% on every other
exact statistic. `train.py` already documents that two runs at a fixed seed on
the *same* GPU differed by 0.013 in expected best-of-10 on OXDA, which is 1.7%
of that target's scale --- the same order as the deviation here. The refactor is
therefore consistent with having left the affine path unchanged, but the
evidence is a magnitude bound, not an identity proof.

The stronger evidence for the refactor's correctness is the unit-test suite:
`tests/test_algorithms.py` pins each new algorithm's gradient against a
closed-form expectation on a mock generator, including the exact equivalence
between GRPO at `n_inner = 1` and std-normalised REINFORCE, and the DPO
gradient to 1e-10. 246 tests pass.
