# Physics-IQ paper: analysis plan and outline (fixed 2026-11-07, before any full run)

Builds on the pilot plan (generation setup and stages; not included) and the prior-art notes (summarised in the paper's related work).
Written before any full run so the scope decision follows rules set in advance.
Revised the same day after a hardening pass (see "Why the design looks like
this"). Changes after the first full run go in the dated "Deviations" list at
the end, never by editing the rules above it.

## Question

[Physics in 2-Steps](https://arxiv.org/html/2606.06361) reports Wan 2.1 14B at
20.9 and its LightX2V 4-step student at 27.7 on (original) Physics-IQ: one run,
no fewer-steps control, no motion analysis. **Does a distilled few-step student
score differently from its teacher on Physics-IQ Verified, and if so, is that
due to the distillation, to sampling fewer steps, or to the student moving
less?** Main pair: Wan2.2-I2V-A14B (two experts) and its LightX2V 4-step LoRAs.

## Arms

All at 480p (832×464 as LightX2V sizes it), 81 frames, 16 fps, `torch_sdpa`,
seed `1000·run + scenario id` shared by every arm.

| Arm | Weights | Sampler | Role |
| --- | --- | --- | --- |
| T40 | teacher | native, 40 steps, CFG 3.5/3.5 | the teacher as used |
| S4 | LoRA on both experts | student's: DMD2 timesteps [1000, 750, 500, 250], no CFG | the student as used |
| T16, T8, T4 | teacher | native, 16 / 8 / 4 steps, CFG 3.5/3.5 | step-count curve |
| T4d | teacher | student's | weights-only control (LoRA on neither expert) |
| Sh, Sl | LoRA on the high- / low-noise expert only | student's | which expert (factorial) |

T4d, Sh, Sl and S4 form a 2×2 design (LoRA on high-noise expert × LoRA on
low-noise expert), everything else equal; the experts switch after step 2.
T4d needs `distill_method="dmd2"` without `enable_lora`; check on 1 clip that
it runs the student timesteps before using it.

## Contrasts

- **Primary, C3: S4 − T40.** The student against the teacher as each is
  actually used; the comparison 2-Steps made, on Verified.
- **Secondary:**
  - **Step-count curve:** T40 → T16 → T8 → T4, read together with the
    sharpness covariate below.
  - **C1, S4 − T4,** and **C4, S4 − T4d (weights only)** are reported only if the
    smoke clips show T4 / T4d are not degenerate (judged on the 4 smoke clips
    before any full run, recorded under Deviations with frames). A teacher
    sampled with too few steps gives blur, and blur also hides motion from the
    scorer, so against a degenerate control the student wins for a trivial
    reason.
  - **Factorial:** main effects of the high-noise and low-noise LoRA, and their
    interaction. Hypothesis from 2-Steps, stated in advance: the high-noise
    (early-step) expert carries most of the change.

## Statistics

- **Unit:** the 198 clips are 66 physical setups × 3 camera views, so views are
  not independent. Confidence intervals come from a **cluster bootstrap over the
  66 setups** (10,000 resamples), recomputing the official Verified score from
  the scorer's per-scenario table (`IQTable`) on each resample. Paired: every
  resample takes the same setups for both arms.
- **Check first:** the recomputed score on the full sample matches the scorer's
  printed Verified score to 0.01.
- **Smallest effect of interest: 2.0 points.** That is about 2–3× the
  leaderboard's 4-run SD (0.6–0.9) and ~15% of the range between the do-nothing
  floor (18.6) and the published teacher (32.2).
- Each contrast gets one of three readings:
  - **Difference:** 95% CI excludes 0 and |Δ| ≥ 2.0.
  - **No difference:** 95% CI lies inside (−2.0, +2.0).
  - **Inconclusive:** anything else; add runs, don't interpret.
- Seed variance: repeated runs give the run-to-run SD; report mean ± SD as the
  leaderboard does, and the bootstrap CI on the run-averaged scores.
- No clips are excluded. A crashed clip is regenerated with the same seed; the
  count is reported.

## Motion and sharpness (descriptive)

The score rewards predicting where nothing moves (blank videos score 18.6), so
an arm that moves less, or blurs motion away, can score differently without
better physics. The score is itself computed from motion masks, so adjusting
for motion is partly circular: these analyses **describe**, they don't decide.
- **Motion ratio** per clip: area of the generated video's motion mask ÷ area of
  the real video's, with the scorer's own mask generator (`binary_mask_generator.py`).
  Per arm: median ratio and share of near-static clips (ratio < 0.1).
- **Sharpness** per clip: variance of the Laplacian per frame, averaged, divided
  by the same for the real video.
- Per contrast: per-setup score difference against motion-ratio difference
  (scatter plus regression, with bootstrap CI).
- The four sub-metrics (Spatial IoU, Spatiotemporal IoU, Weighted Spatial IoU,
  MSE) per arm.

## Phases and the scope decision

Costs, from the smoke timings (2026-11-07; 1× L40S, block offload, `torch_sdpa`):
S4 136–181 s per clip (mean 155), T4 154–208 (mean 187), T40 937 and 871 (mean
~904). That is **~10 s per model pass** ((T40 − T4) / 72 extra passes) plus ~110 s
fixed per clip (encoders, VAE, trim). Per 198-clip run: S4 ~8.5 h, T4 ~10 h,
T8 ~15 h, T16 ~24 h, T40 **~50 h**; at ~$3.40–3.80/h, T40 is ~$170–190 per run.
Attention is 3.6 s of each pass at 228 TFLOPS (PyTorch's built-in
FlashAttention-2 path; benchmarked), and the GPU is 100% busy in denoising, so
neither a FlashAttention install nor `--offload model` would help.

| Phase | Runs | Estimate (1× L40S) |
| --- | --- | --- |
| **Gate** | 1 run of S4 and T40 | ~$200–220, ~59 h |
| A | 1 run of T16, T8, T4, T4d, Sh, Sl | ~$250–280, ~75 h |
| B | 3 more runs of S4 and T40 (and of any arm in a contrast read "difference") | ~$600–650 (+ factorial) , ~175 h |
| C | Replication pair: Wan2.1-I2V-14B-480P and LightX2V StepDistill-CfgDistill (the pair 2-Steps used), 1 run each of teacher, student, then as above | ~$200 per teacher run, untested |

**Decision after the gate** (applied mechanically, on C3):
- **Difference** → phase A, then B and C: the full paper.
- **No difference** → stop generating; short paper (workshop or arXiv) on
  "the student matches the teacher on Physics-IQ Verified for Wan2.2", with the
  motion and sharpness description, against 2-Steps' +6.8 on Wan 2.1. Optional:
  phase C's teacher and student only (~$400), to test whether the gap is
  specific to Wan 2.1.
- **Inconclusive** → 1 more run of S4 and T40, then decide again.
- **Investigate first** if T40 scores more than 5 points below the published
  32.2 (setting not stated there, possibly 720p): check our setup before
  interpreting anything.

TurboWan (rCM) is dropped from the plan; a direct replication of 2-Steps' pair
is the stronger second pair.

GPU time, not money, is the main constraint: a full paper is ~400 GPU hours
(~17 days on one GPU). The way to cut it is sharding a run across a 4-GPU
training job (one process per GPU, ~70 GB RAM each; g6e.12xlarge has 384 GB),
if capacity allows.

## Outline

Working title: *Is the fast student really better at physics? Distillation,
step count and motion on Physics-IQ Verified.*

1. **Introduction.** Few-step students are what people deploy; 2-Steps saw a
   distilled student beat its teacher on Physics-IQ but could not say why.
2. **Related work.** From the prior-art doc: Physics-IQ / Verified, 2-Steps,
   DMD and consistency distillation, motion loss in DMD students (Adaptive
   Video Distillation, DyMD).
3. **Setup.** Models, students, arms, Verified protocol, seeds, the do-nothing
   floor, statistics.
4. **Student vs teacher** (C3; main table, mean ± SD).
5. **Fewer steps or distillation?** Step-count curve with sharpness; C1 / C4 if
   the controls are usable (figure 1).
6. **Motion or physics?** Motion ratios, sub-metrics (figure 2: score vs motion).
7. **Where does it change?** The 2×2 expert factorial (figure 3).
8. **Replication on Wan 2.1** (phase C).
9. **Limitations.** Few model families; LightX2V has not published the LoRA's
   training recipe; 480p; a benchmark that rewards stillness; no training.

Qualitative figure: the same setups across arms, picked by a rule (largest and
smallest per-setup |C3|), not by eye.

## Timeline (target)

- Smoke tests and the T4d check: by 2026-11-09.
- Gate (S4 + T40): ~11-10 → ~11-14.
- Then A → B → C as the gate decides, to ~mid-December; writing in December.
- Venue: realistic target is a 2027 workshop or an arXiv report; ICML 2027
  (third-party trackers say ~2027-01-22, not confirmed) only if the gate shows a
  clear difference and the full design finishes in time.

## Why the design looks like this (hardening pass, 2026-11-07)

- The original primary contrast (S4 − T4) is likely degenerate: 4 native
  teacher steps blur, and blur hides motion from the scorer. Now secondary and
  conditional on the smoke clips.
- Motion adjustment is partly circular (the score is built from motion masks),
  so it no longer decides anything.
- One run may be too noisy for a 2-point effect: added the "inconclusive" reading.
- One undocumented student is thin evidence: the second pair is now a direct
  replication of 2-Steps' Wan 2.1 pair, not a different method.
- The effect may not exist on Wan2.2 at all: a cheap gate (S4 + T40) comes
  before the decomposition arms.
- Known trade-off: this is evaluation only, with no post-training.

## Still to build

- `physiq_generate.py`: arms T16, T8, T4d, Sh, Sl (LoRA per expert).
- `physiq_analysis.py`: cluster bootstrap on `IQTable`, three-way reading,
  motion ratios, sharpness, figures.
- Re-check prior art just before posting.

## Deviations

- **2026-11-07, smoke judgement (anticipated by the plan):** the 4 T4 smoke
  clips, viewed side by side with S4 (same image, same seed), are blurrier and
  show artifacts in places; S4 is sharper and more coherent. T4 is judged
  degraded, so **C1 (S4 − T4) is not reported as a distillation contrast**; T4
  stays as a point on the step-count curve, read with the sharpness covariate.
  T4d still to be judged on its own smoke clips.
- **2026-11-07, sharpness measure not valid as defined:** variance of the
  Laplacian on the same 4 clips (S4 / T4): 41.9 / 38.9, 72.0 / 74.1, 57.9 / 48.8,
  69.9 / 93.9. It doesn't separate the arms, and T4's artifacts *raise* it (0004),
  so it can't tell detail from noise. It does not confirm the visual judgement
  above, which therefore stays a visual judgement on 4 clips. The covariate needs
  a measure that isn't fooled by artifacts; choose it when writing the analysis
  script, before phase A. Also: on the notebook during generation it took ~5 min
  per clip on CPU, and the T40 smoke clip running at the same time took 3,091 s
  instead of ~900 (0003; 0004 back to 814 s). CPU work on the notebook and block
  offload slow each other badly: **run nothing CPU-heavy on the notebook during
  generation**; analysis runs after generation or elsewhere.
- **2026-11-09, after gate run 1 (inconclusive, +0.66 [−1.53, +2.77]); fixed before
  any run-2 data exists.** Instead of "1 more run, then decide again", **runs 2–4 of
  S4 and T40** (seeds `1000·run + id`), a fixed total of 4 runs per arm whatever
  they show. Reason: the leaderboard's run-to-run SD (0.6–0.9) implies seed noise
  of about ±2 on one run, so one more run would likely stay inconclusive.
  - **Primary (unchanged): C3 on the mean of runs 1–4** (per-clip scores
    averaged over runs, paired bootstrap over 66 setups, 95% CI, same three-way
    reading). Also reported: each arm's Verified mean ± SD over 4 runs.
  - **New confirmatory test, location vs timing.** Run 1 suggested S4 is better on
    Spatial IoU (+4.40) and worse on Spatiotemporal IoU (−4.21). Because run 1
    produced this hypothesis, it is tested **on runs 2–4 only**: it holds if the
    Spatial Verified sub-score difference S4 − T40 is > 0 **and** the
    Spatiotemporal one is < 0, each with its **97.5% CI** (Bonferroni for the two
    tests) excluding 0. Anything else: not confirmed, reported as such. The other
    two sub-scores stay descriptive.
  - Runs on `ml.g6e.12xlarge` (4× L40S), one process per GPU, each run sharded
    4 ways; same code and settings as run 1.
