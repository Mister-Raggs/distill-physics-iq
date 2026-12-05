# Pre-registration record

Each analysis plan was committed before the data it governs. Later changes were added as dated
entries in the plan's "Deviations" list, never by editing the rules above it. The commits were
made in a private repository; their dates are author dates, not independent timestamps.

| Date | Commit | What was fixed |
| --- | --- | --- |
| 2026-11-07 | e1b7528 | Wan2.2 analysis plan: arms, contrasts, statistics (setup bootstrap, smallest effect 2.0, three-way reading) |
| 2026-11-07 | c908ba6 | Revision before any full run: primary contrast student vs 40-step teacher; a two-arm gate first; inconclusive reading; Wan 2.1 replication as the second pair |
| 2026-11-09 | 2558b58 | After the inconclusive first run, before any run-2 data: runs 2–4 for both arms (4 in total, whatever they show); location-vs-timing test on runs 2–4 only, 97.5% CIs |
| 2026-11-23 | 5f5c500 | Phase 2 plan, before its data: Wan 2.1 replication (2 runs per arm), motion analysis, benchmark-precision study |
| 2026-11-23 | ddf1564 | Before the Wan 2.1 runs: smoke-test observation (teacher zooms out), flicker-vs-motion robustness check |
| 2026-11-27 | fee15cf | After seeing the main Wan 2.1 point estimate, before their data: sensitivity arms (teacher at the official shift 3.0; LoRA student) |

Files: `preregistration/physics-iq-paper-plan.md` (Wan2.2) and `preregistration/physics-iq-phase2-plan.md`
(Wan 2.1, motion, precision), in their final state, with every deviation listed at the end.

Redactions in this public copy: internal storage paths and one sentence about the compute budget.
Links to two internal working documents (a pilot plan and prior-art notes) were replaced by plain text.
Nothing else was changed.

Not specified in advance: the run-level sensitivity analysis (`physiq_sensitivity.py`), the 80%-power
figure, the runtime table and the checkpoint hashes, added on 2026-12-05 in response to a pre-submission review.
