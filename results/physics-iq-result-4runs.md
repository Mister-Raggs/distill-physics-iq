# Physics-IQ result, 4 runs per arm: student ≈ teacher; location-vs-timing NOT confirmed (2026-11-19)

Rules: [physics-iq-paper-plan.md](../preregistration/physics-iq-paper-plan.md) (Deviations, 2026-11-09,
fixed before any run-2 data). Run 1: [physics-iq-gate-result.md](../results/physics-iq-gate-result.md).
Wan2.2-I2V-A14B teacher, 40 steps, CFG 3.5/3.5 (T40) vs the LightX2V 4-step LoRA
student (S4); 198 clips per run, 480p, 16 fps, seeds `1000·run + id`; runs 2–4 on
1× L40S (`ml.g6e.4xlarge`), Nov 12–19, same code and settings as run 1. Scored with
the official scorer (Verified). Analysis: [physiq_analysis.py](../physiq_analysis.py)
(`064f297`) with the scorer's `IQTable` at commit `3aa1141`; per-clip scores
reproduce every official score. 10,000 paired bootstrap resamples over the 66
setups, seed 0. Receipts: [primary](receipts/physiq-primary-runs1-4-20261119.json),
[confirmatory](receipts/physiq-confirmatory-runs2-4-20261119.json). Per-clip scores:
`results/scores/`.

## Official scores (Verified)

| Run | S4 | T40 | S4 − T40 |
| --- | --- | --- | --- |
| 1 | 34.04 | 33.38 | +0.66 |
| 2 | 33.58 | 32.24 | +1.34 |
| 3 | 34.45 | 33.84 | +0.61 |
| 4 | 33.28 | 33.30 | −0.01 |
| **Mean ± SD** | **33.84 ± 0.51** | **33.19 ± 0.68** | +0.65 |

T40 matches the published Wan2.2-I2V-A14B entry (32.2 ± 0.6) to within 1 point.

## Primary (pre-set): C3, S4 − T40, runs 1–4

**+0.65 points, 95% CI [−1.04, +2.28]** over 66 setups (S4 better on 37, worse on
29). The CI includes 0 and its upper end passes +2.0 by 0.28, so the pre-set
reading is **inconclusive**: not a difference, and, narrowly, not "no difference".

What it does establish: the student is **at most ~2.3 points better and at most
~1.0 points worse** than its teacher on Physics-IQ Verified (95%). The +6.8 that
Physics in 2-Steps reported for a Wan 2.1 student (original benchmark) is far
outside this range.

**Why the CI did not shrink as predicted:** averaging 4 runs narrowed the
half-width from 2.1 (run 1) to 1.66, not to the ~1.05 estimated from the
leaderboard's run-to-run SD. The remaining width comes from the 66 setups
themselves: the student is better on some setups and worse on others, and more
runs of the same 66 setups cannot average that away. More runs are therefore not
a cheap route to a "no difference" reading; per the plan (4 runs, whatever they
show) none are added, and the result is reported as the bound above.

## Confirmatory (pre-set): location vs timing, runs 2–4 only, 97.5% CIs

| Verified sub-score, S4 − T40 | Run 1 (where the idea came from) | Runs 2–4 [97.5% CI] |
| --- | --- | --- |
| Spatial IoU (where things move) | +4.40 | **+3.05 [−0.33, +6.44]** |
| Spatiotemporal IoU (where and when) | −4.21 | **−2.77 [−5.75, +0.01]** |

Both CIs include 0, so by the pre-set rule the pattern is **not confirmed**. On
fresh data both shifts kept their direction and about 70% of their run-1 size
(the shrinkage expected when a pattern is picked out of one run), and both
intervals end at or just across 0. It stays a lead, not a finding.

Descriptive, all 4 runs at 95% (includes run 1, so **not** a test): Spatial +3.39
[+0.71, +6.10], Spatiotemporal −3.13 [−5.54, −0.79], Weighted spatial +1.23
[−0.69, +3.12], MSE +1.11 [−0.68, +3.02].

## Cost

Runs 2–4: ~6.8 days on `ml.g6e.4xlarge` (boot Nov 12 17:48 → generation done Nov 19
13:29 PT, then scoring), ~$620. Pilot total so far roughly $860 (gate ~$195,
smoke and setup ~$45).
