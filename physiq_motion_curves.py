#!/usr/bin/env python3
"""Per-frame motion curves from the Physics-IQ scorer's masks (paper Figure 4; descriptive).

For the real videos and each listed run: the mean share of the frame that moves, per frame, over the
198 clips, and the share of clips whose mask covers at least 1% of the frame. Reuses physiq_motion's
mask reader, so numbers match its tables.

    python physiq_motion_curves.py --masks .../physics-IQ-benchmark-verified/video-masks \\
        --runs student4-bpp-run_01 teacher40-bpp-run_01 w21student4-bpp-run_01 w21teacher40-bpp-run_01 \\
        --out motion-curves.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from physiq_motion import SETUPS, VIEWS, mask_files, read_mask


def curves(folder: Path) -> dict:
    files = mask_files(folder)
    if sorted(files) != list(range(1, SETUPS * VIEWS + 1)):
        raise ValueError(f"{folder}: expected masks for ids 1..198, found {len(files)}")
    cover = [read_mask(files[i]).mean(axis=(1, 2)) for i in range(1, SETUPS * VIEWS + 1)]
    frames = min(len(c) for c in cover)
    cover = np.stack([c[:frames] for c in cover])
    return {"frames": frames, "mean_cover": cover.mean(axis=0).round(6).tolist(),
            "share_moving_1pct": (cover >= 0.01).mean(axis=0).round(6).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = {"fps": args.fps, "real": curves(args.masks / "real" / f"{args.fps}FPS")}
    for run in args.runs:
        out[run] = curves(args.masks / "generated" / run / f"{args.fps}FPS")
        print(run, "done", flush=True)
    args.out.write_text(json.dumps(out))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
