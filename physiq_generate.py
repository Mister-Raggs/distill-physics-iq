#!/usr/bin/env python3
"""Generate Physics-IQ Verified image-to-video clips for one arm (runs on the notebook GPU).

Arms (docs/physics-iq-pilot-plan.md):
  teacher40  Wan2.2-I2V-A14B, 40 steps, CFG 3.5/3.5, shift 5   (LightX2V wan_moe_i2v.json)
  teacher4   the same teacher at 4 steps                        (fewer-steps control)
  student4   + LightX2V 4-step distill LoRAs, no CFG, DMD2 schedule [1000, 750, 500, 250]
  ti2v5b     Wan2.2-TI2V-5B, diffusers, the published leaderboard protocol (harness check)

Phase 2 (docs/physics-iq-phase2-plan.md), the pair Physics in 2-Steps used:
  w21teacher40  Wan2.1-I2V-14B-480P, 40 steps, CFG 5, shift 5     (LightX2V bench/wan_i2v.json)
  w21student4   LightX2V StepDistill-CfgDistill model (--distill-ckpt), DMD2 [1000, 750, 500, 250], no CFG
  w21teacher40s3   the Wan 2.1 teacher at the official 480p i2v shift 3.0 (Wan2.1 generate.py), sensitivity
  w21student4lora  the same student as a rank-64 LoRA on the teacher (--loras), sensitivity

A14B arms run through LightX2V (the students' reference implementation) so all
three share one pipeline; the 5B arm reuses wan_baseline_worker (diffusers).
Inputs are the first 198 take-1 rows of descriptions_base.csv (bpp prompts) and
switch-frames/; each clip is saved under its generated_video_name, then trimmed
to exactly 5 s as the benchmark requires. Every arm uses the same per-scenario
seed. Cases are dealt round-robin to shards and finished clips are skipped.

    python physiq_generate.py --arm student4 --dataset ~/SageMaker/physiq/physics-IQ-benchmark-verified \\
        --descriptions ~/SageMaker/physiq/physics-IQ-benchmark/descriptions/best_practice/descriptions_base.csv \\
        --model ~/SageMaker/models/Wan2.2-I2V-A14B --loras ~/SageMaker/models/Wan2.2-Distill-Loras \\
        --out ~/SageMaker/physiq/generated --run 1

Several runs in one process (`--run 2 3 4`) load the model once.
"""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

EXPECTED = 198
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
            "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
            "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
W21_LORA = "Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors"
LORA_FILES = ("wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
              "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors")
ARMS = {
    "teacher40": {"steps": 40, "guidance": 3.5, "lora": False, "fps": 16, "size": (480, 832), "frames": 81},
    "teacher4": {"steps": 4, "guidance": 3.5, "lora": False, "fps": 16, "size": (480, 832), "frames": 81},
    "student4": {"steps": 4, "guidance": 1.0, "lora": True, "fps": 16, "size": (480, 832), "frames": 81},
    "ti2v5b": {"steps": 50, "guidance": 5.0, "lora": False, "fps": 24, "size": (704, 1248), "frames": 121},
    "w21teacher40": {"steps": 40, "guidance": 5.0, "lora": False, "fps": 16, "size": (480, 832), "frames": 81,
                     "model_cls": "wan2.1"},
    "w21student4": {"steps": 4, "guidance": 1.0, "lora": False, "fps": 16, "size": (480, 832), "frames": 81,
                    "model_cls": "wan2.1", "distill_ckpt": True},
    "w21teacher40s3": {"steps": 40, "guidance": 5.0, "lora": False, "fps": 16, "size": (480, 832), "frames": 81,
                       "model_cls": "wan2.1", "shift": 3.0},
    "w21student4lora": {"steps": 4, "guidance": 1.0, "lora": True, "fps": 16, "size": (480, 832), "frames": 81,
                        "model_cls": "wan2.1"},
}


def load_cases(descriptions: Path, switch_frames: Path, run: int) -> list[dict]:
    """The 198 generation cases: bpp prompt, switch frame and a per-scenario seed shared by all arms."""
    with descriptions.open(newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if "_take-1_" in row["scenario"]][:EXPECTED]
    frames = {path.name[:4]: path for path in switch_frames.glob("*.jpg")}
    cases = []
    for row in rows:
        scenario_id = row["generated_video_name"][:4]
        if scenario_id not in frames:
            raise FileNotFoundError(f"No switch frame for scenario {scenario_id}")
        cases.append({"id": scenario_id, "name": row["generated_video_name"], "prompt": row["description"].strip(),
                      "image": str(frames[scenario_id]), "seed": 1000 * run + int(scenario_id)})
    if len(cases) != EXPECTED or len({c["id"] for c in cases}) != EXPECTED:
        raise ValueError(f"Expected {EXPECTED} distinct take-1 scenarios, got {len(cases)}")
    return cases


def ffmpeg_binary() -> str:
    """ffmpeg on PATH, else the one bundled with imageio-ffmpeg."""
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def trim(raw: Path, final: Path, fps: int) -> None:
    """The benchmark's own trim: exactly 5 s at the submission fps."""
    final.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg_binary(), "-v", "error", "-y", "-i", str(raw), "-t", "5", "-r", str(fps), str(final)],
                   check=True)


def lightx2v_generator(args, arm: dict):
    from lightx2v import LightX2VPipeline

    model_cls = arm.get("model_cls", "wan2.2_moe")
    distilled = arm["lora"] or arm.get("distill_ckpt", False)
    extra = {"distill_method": "dmd2"} if distilled else {}
    if arm.get("distill_ckpt"):
        extra["dit_original_ckpt"] = str(args.distill_ckpt)
    pipe = LightX2VPipeline(model_path=str(args.model), model_cls=model_cls, task="i2v", **extra)
    # block: stream every block from CPU each pass; model: keep the active expert on the GPU and swap experts
    # once at the boundary. Same math either way; only where the weights live changes.
    pipe.enable_offload(cpu_offload=True, offload_granularity=args.offload, text_encoder_offload=True,
                        image_encoder_offload=False, vae_offload=False)
    if arm["lora"] and model_cls == "wan2.2_moe":
        pipe.enable_lora([{"name": name, "path": str(args.loras / file), "strength": 1.0}
                          for name, file in zip(("high_noise_model", "low_noise_model"), LORA_FILES)],
                         lora_dynamic_apply=False)
    elif arm["lora"]:  # one model: LightX2V's distill/wan21/wan_i2v_distill_lora_4step_cfg.json form
        pipe.enable_lora([{"path": str(args.loras / W21_LORA), "strength": 1.0}], lora_dynamic_apply=False)
    # Wan2.2 MoE reads one guidance value per expert when CFG is on (LightX2V's wan_moe_i2v.json: [3.5, 3.5]);
    # a scalar 1 keeps CFG off for the student. Wan 2.1 has one model and takes a scalar.
    per_expert = model_cls == "wan2.2_moe" and arm["guidance"] != 1
    guidance = [arm["guidance"], arm["guidance"]] if per_expert else arm["guidance"]
    pipe.create_generator(attn_mode=args.attn, infer_steps=arm["steps"], size=arm["size"], num_frames=arm["frames"],
                          guidance_scale=guidance, sample_shift=arm.get("shift", 5.0))

    # LightX2V accepts a negative prompt only with CFG (guidance != 1); None leaves it unset.
    negative = NEGATIVE if arm["guidance"] != 1 else None

    def generate(case, raw: Path):
        pipe.generate(seed=case["seed"], image_path=case["image"], prompt=case["prompt"], negative_prompt=negative,
                      save_result_path=str(raw))

    return generate


def diffusers_5b_generator(args, arm: dict):
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from PIL import Image

    import wan_baseline_worker as worker

    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    height, width = arm["size"]
    settings = {"height": height, "width": width, "num_frames": arm["frames"], "num_inference_steps": arm["steps"],
                "guidance_scale": arm["guidance"], "negative_prompt": NEGATIVE, "fps": arm["fps"]}

    def generate(case, raw: Path):
        embeddings = worker.encode_prompts(pipe, [case["prompt"]], NEGATIVE, torch, "cuda")
        image = Image.open(case["image"]).convert("RGB")
        frames, _ = worker.generate_clip(pipe, settings, case, image, embeddings, torch)
        worker.write_mp4(frames, raw, arm["fps"])

    return generate


def run(args) -> None:
    arm = ARMS[args.arm]
    generate = None  # loaded once, on the first run with work to do
    for run_number in args.run:
        generate = run_one(args, arm, run_number, generate)


def run_one(args, arm: dict, run_number: int, generate):
    cases = load_cases(args.descriptions, args.dataset / "switch-frames", run_number)[args.shard::args.num_shards]
    if args.limit:
        cases = cases[:args.limit]
    label = f"{args.arm}-bpp-run_{run_number:02d}"
    raw_dir, final_dir, records = args.out / "raw" / label, args.out / "5s" / label, args.out / "records" / label
    for d in (raw_dir, final_dir, records):
        d.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if not (records / f"{c['id']}.json").exists()]
    print(f"[{label} shard {args.shard}/{args.num_shards}] {len(todo)} of {len(cases)} cases to generate", flush=True)
    if args.dry_run or not todo:
        return generate
    if generate is None:
        generate = (diffusers_5b_generator if args.arm == "ti2v5b" else lightx2v_generator)(args, arm)
    for case in todo:
        raw, final = raw_dir / case["name"], final_dir / case["name"]
        tick = time.monotonic()
        generate(case, raw)
        trim(raw, final, arm["fps"])
        record = {**case, "arm": args.arm, "settings": arm, "wall_seconds": round(time.monotonic() - tick, 1)}
        # Written last: its presence marks the case as finished.
        (records / f"{case['id']}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
        print(f"[{label} shard {args.shard}] {case['id']} {record['wall_seconds']}s", flush=True)
    return generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="physics-IQ-benchmark-verified folder")
    parser.add_argument("--descriptions", type=Path, required=True, help="descriptions_base.csv (bpp)")
    parser.add_argument("--model", type=Path, required=True,
                        help="Wan2.2-I2V-A14B or Wan2.1-I2V-14B-480P (original format), or TI2V-5B")
    parser.add_argument("--loras", type=Path, help="folder with the LightX2V distill LoRAs (student4)")
    parser.add_argument("--distill-ckpt", type=Path, help="LightX2V distilled DiT checkpoint (w21student4)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=int, nargs="+", default=[1], help="one or more run numbers (seed 1000*run + id)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, help="only the first N cases of this shard (smoke test)")
    # torch_sdpa: on SM 8.9 (L40S) LightX2V's sage_attn2 needs SageAttention 2.x (a source build); SDPA is
    # also exact. Keep one kernel for every A14B arm.
    parser.add_argument("--attn", default="torch_sdpa", help="LightX2V attention kernel, identical for all A14B arms")
    parser.add_argument("--offload", choices=["block", "model"], default="block",
                        help="LightX2V offload granularity for the A14B experts (block = stream per pass)")
    parser.add_argument("--dry-run", action="store_true", help="resolve cases and paths only")
    args = parser.parse_args()
    if ARMS[args.arm]["lora"] and args.loras is None:
        parser.error(f"--loras is required for {args.arm}")
    if ARMS[args.arm].get("distill_ckpt") and args.distill_ckpt is None:
        parser.error(f"--distill-ckpt is required for {args.arm}")
    run(args)


if __name__ == "__main__":
    main()
