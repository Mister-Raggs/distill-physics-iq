# Physics-IQ phase 2 results (2026-12-01; all runs complete)

Plan: [physics-iq-phase2-plan.md](../preregistration/physics-iq-phase2-plan.md). Scores from the official
scorer (Verified unless noted); analyses with `physiq_analysis.py` /
`physiq_precision.py` / `physiq_motion.py`, scorer `IQTable` at `3aa1141`, 10,000
setup-bootstrap resamples, seed 0. Receipts: `receipts/physiq-phase2-*-20261127.json`.
Per-clip scores: `results/scores/`.

## 1. Wan 2.1 replication

| Wan 2.1, 2 runs each | Verified | Original |
| --- | --- | --- |
| Teacher (40 steps, CFG 5, shift 5) | 26.86 (26.43, 27.29) | 22.88 (22.59, 23.17) |
| Student (LightX2V 4-step full model) | 23.57 (23.73, 23.41) | 21.66 (22.10, 21.22) |

- **W1 (primary, pre-set): S4 − T40 = −3.29, 95% CI [−6.30, −0.20] → difference.**
  On Wan 2.1 the distilled student scores *below* its teacher (worse on 43 of 66
  setups). Physics in 2-Steps reported +6.8 the other way (Original benchmark, one
  run): their teacher (20.9) is close to ours on Original (22.9), their student
  (27.7) is not (ours 21.7). The CI's upper end is near 0, so the size is uncertain;
  the direction is not in their favour.
- **W2 (confirmatory, pre-set, 97.5%): not confirmed.** Spatial −3.39 [−9.12, +1.98],
  Spatiotemporal −3.72 [−7.13, −0.35]: the Wan 2.1 student is worse on *where* as well
  as *when*, so the Wan2.2 pattern (better where, worse when) does not carry over.
- No published Wan 2.1 Verified score exists to check our teacher against (the
  analysis script's "below 32.2" warning referred to Wan2.2's score and misfired
  here; fixed to apply to the Wan2.2 teacher only).
- **Sensitivity analyses** (added after seeing W1's point estimate, when a settings
  re-check found that official Wan 2.1 uses shift 3.0 at 480p; rules fixed before
  their data; receipts `physiq-phase2-SENS*-20261201.json`):

  | Wan 2.1 arm | Runs | Verified | Original |
  | --- | --- | --- | --- |
  | Teacher, shift 3.0 (official) | 2 | 27.38 (26.86, 27.90) | 23.64 (23.41, 23.87) |
  | Student, rank-64 LoRA (same repo) | 1 | 28.20 | 26.27 |

  - **S4 − T40 (shift 3.0): −3.81 [−6.80, −0.77] → difference.** W1 does not depend
    on the teacher's shift.
  - **T40 shift 3.0 − shift 5.0: +0.52 [+0.12, +0.93] → no difference** (inside ±2).
  - **LoRA student − full-model student: +4.63 [+3.42, +5.98] → difference**
    (LoRA better on 57 of 66 setups; 1 run vs 2). The two releases of "the same"
    4-step distillation differ by more than any teacher–student gap measured here.
  - LoRA student − teacher: +0.82 [−2.37, +4.22] vs shift 3.0, +1.34 [−1.87, +4.76]
    vs shift 5.0 → both inconclusive (1 run).
  - **Reading of the 2-Steps gap:** their student (27.7, Original) is close to our
    *LoRA* student (26.3, Original), not the full model (21.7); their teacher (20.9)
    sits 2–3 points under ours (22.9 / 23.6). The most likely explanation of their
    +6.8 is the LoRA student plus a low teacher run; this is an inference (they don't
    name the file), not a test.
  - Exploratory, not pre-set, 1 run: against the shift-3.0 teacher the LoRA student
    shows the Wan2.2 student's pattern (Spatial +3.29, Spatiotemporal −3.10, both
    CIs crossing 0). Both students with that pattern are rank-64 LoRAs; the full-model
    student is worse on both. A hypothesis for later work only.

## 2. Motion (descriptive; scorer's own masks; medians per clip)

| | Real | Wan2.2 S4 | Wan2.2 T40 | Wan 2.1 S4 | Wan 2.1 T40 |
| --- | --- | --- | --- | --- | --- |
| Moving area (% of frame) | 6.8 | 9.4 | 12.0 | 20.3 | 14.9 |
| Last moving frame, ≥0.1% / ≥1% of frame | 33 / 14.5 | 79 / 76 | 77 / 72 | 79 / 79 | 79 / 76.5 |
| Frames moving, ≥1% of frame | 5 | 34 | 43 | 62 | 48.5 |

- Paired S4 − T40: Wan2.2 area −3.90 [−5.19, −2.66]; Wan 2.1 area +2.81 [−0.87, +6.43]
  and duration (≥0.1%) +7.94 [+4.77, +11.40] frames. **Distillation changed motion in
  opposite directions on the two models**; in both, the student that moves more
  scores worse.
- **Generated videos don't come to rest.** Real motion stops by ~frame 15 at the 1%
  threshold; every generated arm keeps moving to frames 72–79 of 80. The robustness
  check rules out low-level flicker as the cause.
- The plan's stated expectations were both wrong: the Wan2.2 student moves less, not
  more; the Wan 2.1 teacher's zoom-out does not make its moving area larger (its area
  is smaller than the student's).

## 3. Benchmark precision (6 entries)

| Entry | Mean | Run SD (leaderboard ±) | 95% CI over setups | Design effect |
| --- | --- | --- | --- | --- |
| Cosmos3-Nano + Prompt Upsampling | 45.86 | 1.07 | 40.60–50.92 | 2.72 |
| Physical Registry (Cosmos3-Nano) | 44.00 | 0.60 | 39.10–48.76 | 2.77 |
| Wan2.2 S4 | 33.84 | 0.51 | 29.71–38.21 | 2.65 |
| Wan2.2 T40 | 33.19 | 0.68 | 29.03–37.49 | 2.80 |
| Wan 2.1 S4 (2 runs) | 23.57 | 0.23 | 19.87–27.49 | 2.55 |
| Wan 2.1 T40 (2 runs) | 26.86 | 0.60 | 23.28–30.58 | 2.53 |

- Both public entries reproduce their published scores (45.84 ± 1.09; 44.00 ± 0.60).
- **Design effect 2.53–2.80 for every entry**: the 3 views of a setup are strongly
  correlated, so 198 clips carry about the information of ~73 independent ones.
- **Resolvable gap** (1.96 × bootstrap SD of the paired difference): 1.64 for the
  Wan2.2 teacher–student pair (closely related, 4 runs each), 2.4–3.7 for all other
  pairs (median 3.3). Gaps under ~3 points between unrelated entries are mostly not
  distinguishable; e.g. Cosmos3-Nano PU − Physical Registry +1.86 [−0.62, +4.53],
  listed as distinct leaderboard entries.
