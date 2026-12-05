# Physics-IQ gate result: student vs teacher, run 1 — INCONCLUSIVE (2026-11-09)

Plan and rules: [physics-iq-paper-plan.md](../preregistration/physics-iq-paper-plan.md) (fixed before
any full run). Wan2.2-I2V-A14B teacher, 40 steps, CFG 3.5/3.5 (T40) vs the LightX2V
4-step LoRA student (S4); 198 clips each, 480p, 16 fps, seed `1000 + id`, scored
with the official scorer (Verified). Analysis: [physiq_analysis.py](../physiq_analysis.py)
(`bfbb97c`), 10,000 paired bootstrap resamples over the 66 setups, seed 0.
Receipt: [physiq-gate-run01-20261109.json](receipts/physiq-gate-run01-20261109.json).
Score CSV sha256: student `b673d41c…f8c`, teacher `386a2690…d22b`; files in
`results/scores/`.

## Result

| | S4 (student) | T40 (teacher) |
| --- | --- | --- |
| Physics-IQ **Verified** | **34.04** | **33.38** |
| Physics-IQ Original | 32.16 | 30.28 |

- **Primary contrast C3, S4 − T40: +0.66 points, 95% CI [−1.53, +2.77].**
  The CI includes 0 and reaches past +2.0, so the pre-set reading is
  **inconclusive**. The student is better on 40 of 66 setups, worse on 26.
- **Harness check passed:** T40 at 33.38 vs the published 32.2 ± 0.6 for
  Wan2.2-I2V-A14B. Our pipeline reproduces the leaderboard, so the 5B harness
  check (pilot stage 2) is not needed.
- The per-clip scores recomputed with the scorer's own `IQTable` match both
  official Verified scores exactly.

## Sub-scores (descriptive, not pre-set as decisive; 4 comparisons, no correction)

| Verified sub-score | S4 | T40 | Δ [95% CI] |
| --- | --- | --- | --- |
| Spatial IoU (where things move) | 52.71 | 48.31 | +4.40 [+1.11, +7.66] |
| Spatiotemporal IoU (where *and when*) | 21.24 | 25.45 | −4.21 [−7.44, −1.03] |
| Weighted spatial IoU | 30.52 | 28.69 | +1.83 [−0.97, +4.58] |
| MSE | 31.70 | 31.08 | +0.63 [−1.15, +2.38] |

The near-zero total hides two opposite shifts: the student puts motion in the
right places more often but at the wrong times more often. One explanation to
test (not yet tested): the student's motion is larger or more spread out, which
raises spatial overlap and lowers timing overlap. The motion-ratio analysis in
the plan measures this directly.

## Context

Physics in 2-Steps reported +6.8 for the Wan 2.1 student over its teacher, on the
original benchmark. Here, on Wan2.2 and Verified, the gap is +0.7 on Verified and
+1.9 on Original (one run each).

## Why one more run may not settle it

The leaderboard's run-to-run SD for a model's score is 0.6–0.9. A difference of
two such scores then has SD ~1.1 from seeds alone, i.e. a 95% half-width of ~2.1,
which is about our whole CI. So seed noise likely dominates, and averaging runs
shrinks it: roughly ±1.5 with 2 runs per arm, ±1.05 with 4. To read "no
difference" (CI inside ±2.0) at the current estimate needs about 4 runs per arm.
This is an estimate borrowed from other models' leaderboard SDs; run 2 measures
it for ours.

## Decision (pre-set rule: inconclusive → 1 more run of S4 and T40, then decide again)

Pending the user's choice; see the session notes for options.
