#!/usr/bin/env python3
"""Check which LoRA tensors have a matching base-model parameter (name and shape), from file headers only.

Reads the safetensors headers of a LoRA file and of a base model's shards over HTTP range requests
(a few hundred KB each; no weights are downloaded) and maps each LoRA tensor to the base parameter it
modifies: `<m>.lora_down.weight` / `<m>.lora_up.weight` -> `<m>.weight` (rank r: down [r, in], up [out, r]),
`<m>.diff_b` -> `<m>.bias`, `<m>.diff` -> `<m>.weight` (same shape). This is a static check; whether an
inference framework applies every matching tensor is a separate question (LightX2V logs it at load time).

    python physiq_lora_keys.py --lora lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v@9bedb7ceaf40:loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors \\
        --base Wan-AI/Wan2.1-I2V-14B-480P@6b73f84e6637:diffusion_pytorch_model.safetensors.index.json \\
        --base Wan-AI/Wan2.2-I2V-A14B@206a9ee1b7bf:low_noise_model/diffusion_pytorch_model.safetensors.index.json
"""

import argparse
import collections
import json
import struct
import urllib.request

SUFFIXES = [(".lora_down.weight", ".weight"), (".lora_up.weight", ".weight"), (".diff_b", ".bias"), (".diff", ".weight")]


def fetch(spec: str, path: str, byte_range: tuple[int, int] | None = None) -> bytes:
    repo, rev = spec.split("@")
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
    request = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{rev}/{path}", headers=headers)
    return urllib.request.urlopen(request, timeout=120).read()


def shapes(spec: str, path: str) -> dict[str, list[int]]:
    """Tensor name -> shape for one .safetensors file, or for every shard listed in an .index.json."""
    if path.endswith(".index.json"):
        folder = path.rsplit("/", 1)[0] + "/" if "/" in path else ""
        shards = sorted(set(json.loads(fetch(spec, path))["weight_map"].values()))
        return {k: v for shard in shards for k, v in shapes(spec, folder + shard).items()}
    size = struct.unpack("<Q", fetch(spec, path, (0, 7)))[0]
    header = json.loads(fetch(spec, path, (8, 7 + size)))
    header.pop("__metadata__", None)
    return {name: info["shape"] for name, info in header.items()}


def target(lora_key: str) -> str:
    key = lora_key.removeprefix("diffusion_model.")
    for suffix, replacement in SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)] + replacement
    raise ValueError(f"unrecognized LoRA key {lora_key}")


def check(lora: dict[str, list[int]], base: dict[str, list[int]]) -> dict:
    matched, no_target, mismatch = [], [], []
    for name, shape in lora.items():
        key = target(name)
        if key not in base:
            no_target.append(name)
            continue
        want = base[key]
        if ".lora_up." in name:
            good = len(shape) == 2 and shape[0] == want[0]
        elif ".lora_down." in name:
            good = len(shape) == 2 and shape[1] == want[-1]
        else:
            good = shape == want
        (matched if good else mismatch).append(name)
    # group unmatched tensors by module, with the block index dropped (blocks.7.cross_attn.k_img -> cross_attn.k_img)
    modules = collections.Counter(target(n).rsplit(".", 1)[0].split(".", 2)[2] if n.startswith("diffusion_model.blocks.")
                                  else target(n).rsplit(".", 1)[0] for n in no_target)
    return {"lora_tensors": len(lora), "matched": len(matched), "no_target": len(no_target),
            "shape_mismatch": mismatch, "no_target_modules": dict(modules)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lora", required=True, help="repo@revision:path")
    parser.add_argument("--base", action="append", required=True, help="repo@revision:path (repeatable)")
    parser.add_argument("--out")
    args = parser.parse_args()
    lora = shapes(*args.lora.split(":", 1))
    kinds = collections.Counter(next(s for s, _ in SUFFIXES if n.endswith(s)) for n in lora)
    print(f"{args.lora}: {len(lora)} tensors {dict(kinds)}")
    summary = {"lora": args.lora, "tensor_kinds": dict(kinds), "bases": {}}
    for spec in args.base:
        result = check(lora, shapes(*spec.split(":", 1)))
        summary["bases"][spec] = result
        print(f"  vs {spec}: matched {result['matched']}, no target {result['no_target']} "
              f"{result['no_target_modules'] or ''}, shape mismatch {len(result['shape_mismatch'])}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
