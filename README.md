# Same Distillation, Different Physics: code and data

Code, pre-registration documents, per-clip scores and analysis receipts for the paper
*Same Distillation, Different Physics: Teacher–Student Comparisons on Physics-IQ Verified*
(arXiv: TODO).

## What is here

| Path | Contents |
| --- | --- |
| `physiq_generate.py` | Generates the 198 Physics-IQ Verified clips for one arm with LightX2V (Wan2.2 and Wan 2.1 teachers and students) |
| `physiq_analysis.py` | Paired bootstrap over the 66 setups, with the pre-registered three-way reading |
| `physiq_precision.py` | Per-entry setup CIs, design effect, resolvable gap between entries |
| `physiq_motion.py` | Motion statistics from the scorer's binary masks |
| `physiq_motion_curves.py` | Per-frame motion curves (paper Figure 4) |
| `physiq_sensitivity.py` | Two-stage bootstrap over setups and runs (paper Appendix B) |
| `preregistration/` | The analysis plans, each with its dated deviations log (see `PREREGISTRATION.md`) |
| `results/*.md` | Result write-ups per phase |
| `results/scores/` | Official scorer output per run (`<arm>-bpp-run_NN.csv`, `_metrics.json`), 23 runs |
| `results/receipts/` | JSON output of every analysis reported in the paper |
| `SHA256SUMS` | Checksums of every file above |

The scripts are the final versions. Earlier runs used earlier commits of the same files, which differ only by
arms and options added later (checked to leave the existing arms' settings unchanged) and one warning message in
`physiq_analysis.py`; no change affects a reported number.

## Reproducing

Requirements: the official [Physics-IQ benchmark](https://github.com/google-deepmind/physics-IQ-benchmark)
(scorer commit `3aa1141`) and its Verified dataset (gated on Hugging Face:
`Anates-Labs-Research/Physics-IQ-Verified`), [LightX2V](https://github.com/ModelTC/LightX2V) at commit
`58b8e25`, and one 48 GB GPU with about 128 GB of RAM (both 14B experts are kept in CPU memory).

Weights: `Wan-AI/Wan2.2-I2V-A14B`, `lightx2v/Wan2.2-Distill-Loras`
(`wan2.2_i2v_A14b_{high,low}_noise_lora_rank64_lightx2v_4step_1022`), `Wan-AI/Wan2.1-I2V-14B-480P`,
`lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v` (`distill_models/distill_model.safetensors`
and `loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors`).

```bash
# 1. generate (one arm, runs 1-4; finished clips are skipped on rerun)
python physiq_generate.py --arm student4 --dataset <physics-IQ-benchmark-verified> \
    --descriptions <physics-IQ-benchmark>/descriptions/best_practice/descriptions_base.csv \
    --model <Wan2.2-I2V-A14B> --loras <Wan2.2-Distill-Loras> --out generated --run 1 2 3 4
# 2. score with the official scorer (from the physics-IQ-benchmark checkout)
uv run physiq/run_physics_iq.py --input_folders generated/5s/student4-bpp-run_0{1,2,3,4} ... \
    --output_folder scores --descriptions_file descriptions/best_practice/descriptions_base.csv \
    --benchmark_base_folder <folder containing physics-IQ-benchmark-verified>
# 3. analyse (run inside the scorer's environment: the scripts import its IQTable)
uv run python physiq_analysis.py --results scores/physics-IQ-benchmark-verified/results \
    --a student4-bpp-run_0{1,2,3,4} --b teacher40-bpp-run_0{1,2,3,4}
```

Arms: `teacher40`, `student4` (Wan2.2); `w21teacher40`, `w21teacher40s3`, `w21student4`
(`--distill-ckpt`), `w21student4lora` (`--loras`) (Wan 2.1). Seeds are `1000 * run + scenario id`.

The analyses in the paper can be rerun from `results/scores/` alone; the exact command and output of each
are in the matching file under `results/receipts/`.

## License and citation

MIT (see `LICENSE`), covering the code and our score tables and receipts. The Physics-IQ benchmark data and
the model weights keep their own licenses. Citation: TODO once the arXiv entry exists.
