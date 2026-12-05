# Physics-IQ phase 2: Wan 2.1 replication, motion analysis, benchmark precision (fixed 2026-11-23, before any phase-2 data)

Follows [physics-iq-result-4runs.md](../results/physics-iq-result-4runs.md): on Wan2.2-I2V-A14B the
LightX2V 4-step student scores +0.65 [−1.04, +2.28] against its 40-step teacher
(Verified, 4 runs), and the location-vs-timing pattern was not confirmed on runs
2–4 (Spatial +3.05 [−0.33, +6.44], Spatiotemporal −2.77 [−5.75, +0.01], 97.5%).
Changes after
any phase-2 data go in the dated "Deviations" list at the end.

## 1. Wan 2.1 replication (the pair Physics in 2-Steps used)

[Physics in 2-Steps](https://arxiv.org/html/2606.06361) reports Wan 2.1 14B 20.9 vs
"Wan 2.1 Distilled (LightX2V, 4-step)" 27.7 on original Physics-IQ (one run,
settings not stated).

| Arm | Weights | Sampler |
| --- | --- | --- |
| W21-T40 | `Wan-AI/Wan2.1-I2V-14B-480P` (original format) | LightX2V `bench/wan_i2v.json`: 40 steps, CFG 5, shift 5, Wan negative prompt |
| W21-S4 | `lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v`, `distill_models/distill_model.safetensors` | LightX2V `distill/wan21/wan_i2v_distill_model_4step_cfg.json`: DMD2 [1000, 750, 500, 250], shift 5, no CFG |

Everything else as phase 1: 480p, 81 frames, 16 fps, `torch_sdpa`, block offload,
first 198 take-1 bpp prompts, seed `1000·run + id`. **2 runs per arm, fixed**
(runs 1 and 2), whatever they show. The student is the full distilled model, the
release the "LightX2V, 4-step" name most likely refers to (2-Steps doesn't say
which file); this is a stated assumption.

- **W1 (primary): S4 − T40 on Wan 2.1, Verified, runs 1–2 averaged.** Paired
  bootstrap over the 66 setups, 95%, the same three-way reading (SESOI 2.0).
  Also reported: the Original score for both arms (2-Steps used Original).
  Interpretation set now: a difference ≥ +2 with the CI excluding 0 means the
  student advantage is real for Wan 2.1 on Verified; "no difference" or a CI
  whose upper end is below +6.8 means 2-Steps' +6.8 does not replicate here.
- **W2 (confirmatory, independent data): location vs timing on Wan 2.1.** Holds
  if Spatial S4 − T40 > 0 **and** Spatiotemporal S4 − T40 < 0, each with its
  97.5% CI excluding 0 (Bonferroni for two tests). This is the only test of the
  pattern on data that played no part in suggesting it. Known limitation, stated
  now: with 66 setups the sub-score CIs are about ±3, so an effect of ~3 points
  can be missed; a miss is reported as "not confirmed", not as "absent".

Smoke test first: 2 clips per arm (`--limit 2`), visual check, then the runs.

## 2. Motion analysis (descriptive)

Uses the scorer's own binary motion masks, already saved on the notebook
(`physics-IQ-benchmark-verified/video-masks/{real,generated/<run>}/16FPS/`), for every
scored run: Wan2.2 S4/T40 runs 1–4 and Wan 2.1 S4/T40 runs 1–2. Per clip, against the
real video of the same id:

- **Area ratio:** pixels that move at any time (union over frames) in the
  generated mask ÷ the same in the real mask.
- **Onset:** first frame whose mask covers ≥ 0.1% of the image, generated − real
  (in frames; 16 fps).
- **Duration:** number of frames with ≥ 0.1% coverage, generated − real.
- **Settling:** last frame with ≥ 0.1% coverage, generated − real.

Per arm: medians, and paired per-setup differences S4 − T40 with setup-bootstrap
95% CIs. Stated expectation if the run-1 pattern is real: the student's area ratio
is higher and its motion ends earlier or lasts less. These are descriptions; no
reading is decided by them.

## 3. Benchmark precision (methods)

The Physics-IQ Verified paper's bootstrap resamples only which run each video comes
from (Sec. 4); it never resamples setups, groups the three views of a setup, or puts
an interval on a difference between models, and the leaderboard ± is the SD over 4
runs. Question: **how far apart must two Verified scores be to be told apart?**

Entries with 4 complete public runs (i2v, Verified protocol), plus ours:

| Entry | Source |
| --- | --- |
| Cosmos3-Nano + Prompt Upsampling (i2v) | HF `deepkyu/cosmos3-physicsiq-verified-i2v-prompt-upsampling`, `cosmos3-nano-i2v/run_0..3` |
| Physical Registry (Cosmos 3 Nano 16B) (i2v, bpp) | HF `GrainSack/WPM-PhysicsIQ`, `plain/i2v/run_01..04` |
| Wan2.2-I2V-A14B T40 and S4 | ours, runs 1–4 |
| Wan 2.1 T40 and S4 | ours, runs 1–2 (2 runs) |

Incomplete public sets (Cosmos3-Super run_0 with 193 clips, Kandinsky-WM videos)
are excluded. All are scored with the same scorer version on the notebook.

Reported, per entry: Verified mean over runs, the leaderboard-style run SD, and a
setup-bootstrap 95% CI; the **design effect** (variance of the setup-clustered mean ÷
variance treating 198 clips as independent). Per pair of entries: the paired
setup-bootstrap CI of the difference and the **minimum detectable difference**
(1.96 × the bootstrap SD of the difference). Summary: the typical resolvable gap,
compared with the gaps between neighbouring leaderboard entries.

## Order and cost (1× L40S, `ml.g6e.4xlarge`, $3.76/h)

1. CPU, before any generation (generation and CPU work slow each other): motion
   analysis of the 8 existing runs (~1 h); download the Wan 2.1 weights (~115 GB)
   and the two public entries (~15 GB); score the public entries (~3–4 h).
2. GPU: Wan 2.1 smoke test, then 2 runs × 2 arms (~105 h).
3. CPU, after generation: score the Wan 2.1 runs, motion analysis of them, the
   precision tables.

Estimate: ~115 h ≈ **$430–450**, ~5 days of notebook time. Disk: the Wan 2.1 weights
and public videos need ~130 GB; free space first (the unused Wan2.2-TI2V-5B cache,
~34 GB, and if needed the Wan2.2-A14B weights, 126 GB, re-downloadable).

## Deviations

- **2026-11-24, smoke-test observation (before any run data; not a test):** Wan 2.1
  smoke clips (2 per arm): W21-S4 ~44 s/clip after a 153 s first clip and loads
  `distill_model.safetensors` (log-checked); W21-T40 ~720 s/clip. Visually both are
  coherent; **the teacher zooms the camera out** and shows some artifacts, the
  student is steadier with some odd motions. A camera move changes most pixels, so
  it inflates the scorer's motion masks. Stated now, as an expectation to check
  with part 2 (not a pre-registered test): if W21-T40 zooms often, its moving area
  will be far larger than the real videos', and a student advantage on Wan 2.1
  would come from steadier framing rather than better physics. Settings are not
  changed: the camera behaviour is the model's own.
- **2026-11-24, added before the runs:** a flicker-vs-motion robustness check
  (`physiq_motion.py --active 0.01`, a frame moves only at ≥ 1% coverage), for both
  pairs, because the Wan2.2 motion analysis showed motion continuing to the last
  frame in both arms. Labelled as a robustness check.
- **2026-11-27, sensitivity runs added AFTER seeing the W1 point estimates** (Wan 2.1
  Verified: S4 23.57 vs T40 26.86, −3.29; CIs not yet computed). Reason found on
  re-checking settings, not in the results: the official Wan 2.1 `generate.py` uses
  **sample shift 3.0 for i2v at 480p**; W21-T40 used 5.0 (LightX2V
  `bench/wan_i2v.json`, as this plan stated). Physics in 2-Steps says it used the
  official defaults. Its student file is unstated (the model repo ships a full
  model and a LoRA). Added, fixed before any of their data, and reported as
  **sensitivity analyses**, never as the pre-set test:
  - **W21-T40s3:** W21-T40 with shift 3.0, everything else identical; runs 1–2.
  - **W21-S4L:** the repo's rank-64 LoRA
    (`loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors`) on the
    teacher, LightX2V `distill/wan21/wan_i2v_distill_lora_4step_cfg.json` settings
    (DMD2 [1000, 750, 500, 250], shift 5, no CFG); run 1.
  - **Reported:** S4 − T40s3 (runs 1–2 each) with the same paired setup bootstrap
    and three-way reading; T40s3 − T40 (does the shift matter?); S4L − S4 (does the
    student file matter? 1 run vs 2, descriptive); all Original and Verified
    scores. W1 and W2 stay as defined above and are reported first.
