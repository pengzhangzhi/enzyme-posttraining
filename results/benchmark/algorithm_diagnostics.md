# What each algorithm actually did, measured over all 288 main-matrix runs

Every value below is the per-run mean of a diagnostic logged during training,
then averaged over runs. These are not performance numbers; they exist so the
reader can check that each arm is the algorithm its label claims.

| Arm | Diagnostic | Value |
|---|---|---|
| GRPO (`n_inner = 2`) | fraction of sample-updates clipped | **0.0238** (72 runs, 0.0126--0.0311) |
| GRPO (`n_inner = 2`) | mean abs. deviation of the ratio from 1 | 0.0158 |
| GRPO (`n_inner = 1`) | fraction clipped | **exactly 0.0 in all 72 runs** |
| GRPO (`n_inner = 1`) | mean abs. ratio deviation | exactly 0.0 |
| REINFORCE | advantage s.d. after normalisation | 0.510 (mixed: `std` arms = 1, `center` arms free) |
| DPO | preference pairs per step | 127.8 of a possible 128 |
| DPO | tie fraction (pairs dropped) | 0.00177 |
| DPO | preference accuracy of the implicit reward | **0.554** |
| DPO | implicit margin | 0.0214 |
| Rejection FT | candidates kept per step | 64.0 of 256 (`top_q = 0.25`) |
| Rejection FT | reward threshold kept at | 0.714 (normalised) |

## Three things this establishes

**1. The Phase 6 GRPO is a real GRPO.** Phase 5's clip never bound once in
204,800 sample-updates. Here it binds on 2.4% of them, and the ratio departs
from 1 by 1.6% on average. The clip is now a hyperparameter that can change a
number, which is the precondition for reporting it as one.

**2. `GRPO (matched grad. steps)` is REINFORCE, exactly, and is reported as a
budget control rather than as a method.** At `n_inner = 1` the importance ratio
is 1 by construction, so the clipped objective reduces to
std-normalised-advantage REINFORCE. The measured clip fraction is exactly zero
in all 72 runs, and `tests/test_algorithms.py` pins the gradient identity to
1e-12. The row exists to isolate what GRPO's extra inner step buys at a fixed
reward budget; it is not an independent sixth algorithm, and any reader
counting distinct algorithms should count five, not six.

**3. Two table cells are duplicate configurations, and we say so.** Because
each arm was tuned independently, the selections collided:

| Objective | REINFORCE selection | GRPO (`n_inner=1`) selection | Same estimator? |
|---|---|---|---|
| mean activity | `adv_norm=std`, lr 1e-5 | `clip=0.1`, lr 1e-5 | **yes** |
| scalarization | `adv_norm=std`, lr 3e-5 | `clip=0.1`, lr 3e-5 | **yes** |
| best-of-N | `adv_norm=center`, lr 3e-5 | `clip=0.2`, lr 3e-5 | no (centred vs standardised) |
| hypervolume | `adv_norm=center`, lr 1e-5 | `clip=0.2`, lr 3e-5 | no (both differ) |

For mean activity and scalarization the two rows are the *same loss at the same
learning rate*, differing only in the RNG stream. That is a redundancy in the
table, and it is also a free internal consistency check: 36 run pairs that
should agree to within seed-level noise. The measured agreement is reported in
`BASELINE_BENCHMARK.md`. Where it is marked "yes" above, the two rows must not
be read as evidence from two methods.

**DPO's preference accuracy of 0.554 is the headline caveat for that arm.** The
implicit reward ranks a held-out pair correctly barely more often than chance,
with a margin of 0.021. DPO sees only the *sign* of each reward gap, never its
size, so a pair separated by 0.001 and a pair separated by 1.0 give the same
target. On a reward landscape where most candidate pairs are nearly tied, that
discards most of the signal the other arms consume. This is a property of the
objective under this benchmark, not a defect in the implementation --- the loss
is term-for-term the published ProteinDPO loss at its published `beta = 0.1`,
and its gradient is pinned against a closed form to 1e-10.

---

## What the discovery objectives do to rank-only and sign-only methods

Rejection FT and DPO were run under all four objectives (the brief's row lists
asked for them only under the individual-reward objectives; the discovery-
objective cells were added so that both arms could enter the
objective-by-algorithm factorial at all). The diagnostics show a mechanism, not
just an outcome.

| Arm | Objective | Diagnostic | Value |
|---|---|---|---|
| DPO | mean activity | tie fraction | 0.0017 |
| DPO | scalarization | tie fraction | 0.0018 |
| DPO | hypervolume | tie fraction | 0.0177 |
| DPO | **best-of-N** | **tie fraction** | **0.4132** |
| DPO | best-of-N | usable pairs per step | 75.1 of 128 |
| Rejection FT | mean activity | reward threshold kept at | 0.721 |
| Rejection FT | scalarization | reward threshold kept at | 0.707 |
| Rejection FT | hypervolume | reward threshold kept at | 0.020 |
| Rejection FT | **best-of-N** | **reward threshold kept at** | **0.011** |

The set-level objectives assign a marginal reward of exactly zero to every
candidate that does not improve on its reference group, so most of the rollout
is tied at zero. The two arms that consume only an *ordering* of the reward
degrade in two different ways:

* **DPO loses 41% of its supervision outright under best-of-N.** A tied pair has
  no winner, so it is dropped; 53 of 128 pairs per step vanish. Its preference
  accuracy stays near 0.55 under every objective, so the pairs that survive are
  no more informative --- there are simply fewer of them.
* **Rejection FT keeps the right number of candidates but cannot tell which
  ones.** It retains exactly 32 of 256 at `top_q = 0.125`, but the reward
  threshold defining that top slice sits at 0.011 under best-of-N and 0.020
  under hypervolume, against 0.72 and 0.71 under the dense objectives. A
  threshold at the floor means the kept set is chosen largely among ties, which
  is close to selecting at random.

This predicts that both arms should fall furthest behind precisely under the
discovery objectives, and it is measured rather than assumed. It also sharpens
what separates affine RWR from them: all three consume the same marginal
reward, but affine RWR consumes its *magnitude*, which is the only part of the
signal that survives when most of the rollout is tied at zero.
