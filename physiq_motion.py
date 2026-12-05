#!/usr/bin/env python3
"""Motion statistics from the Physics-IQ scorer's own binary motion masks (docs/physics-iq-phase2-plan.md, part 2).

The scorer saves one mask video per clip under
  physics-IQ-benchmark-verified/video-masks/real/<fps>FPS/            (real videos)
  physics-IQ-benchmark-verified/video-masks/generated/<run>/<fps>FPS/ (each scored run)
Per clip, against the real video with the same id (all fractions are of the frame area):
  area      fraction of pixels that move at any time (union over frames)
  onset     first frame whose mask covers >= 0.1% of the frame
  settle    last such frame
  duration  number of such frames
Paired A - B differences per setup (3 views averaged, runs averaged) get a bootstrap
95% CI over the 66 setups. Descriptive only.

    python physiq_motion.py --masks ~/SageMaker/physiq/physics-IQ-benchmark-verified/video-masks \\
        --a student4-bpp-run_0{1,2,3,4} --b teacher40-bpp-run_0{1,2,3,4} --out motion-wan22.json
"""

import argparse
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np

ACTIVE = 0.001  # default: a frame "moves" when its mask covers at least 0.1% of the frame (--active)
STATS = ("area", "onset", "settle", "duration")
SETUPS, VIEWS = 66, 3


def ffmpeg_binary() -> str:
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def read_mask(path: Path, scale: int = 4) -> np.ndarray:
    """Mask video as a boolean array (frames, h, w), downscaled `scale`x for speed."""
    probe = subprocess.run([ffmpeg_binary(), "-nostdin", "-v", "error", "-i", str(path), "-vf",
                            f"scale=trunc(iw/{scale}/2)*2:trunc(ih/{scale}/2)*2:flags=area",
                            "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    size = subprocess.run([ffmpeg_binary(), "-nostdin", "-v", "error", "-i", str(path), "-vf",
                           f"scale=trunc(iw/{scale}/2)*2:trunc(ih/{scale}/2)*2:flags=area", "-frames:v", "1",
                           "-f", "image2pipe", "-vcodec", "pgm", "-"], capture_output=True, check=True).stdout
    width, height = map(int, size.split(b"\n")[1].split())
    return np.frombuffer(probe, np.uint8).reshape(-1, height, width) > 127


def clip_stats(mask: np.ndarray, active_threshold: float = ACTIVE) -> dict:
    coverage = mask.mean(axis=(1, 2))
    active = np.flatnonzero(coverage >= active_threshold)
    return {"area": float(mask.any(axis=0).mean()),
            "onset": float(active[0]) if len(active) else np.nan,
            "settle": float(active[-1]) if len(active) else np.nan,
            "duration": float(len(active))}


def mask_files(folder: Path) -> dict[int, Path]:
    """Mask videos by scenario id (1..198); take-2 real masks (ids 199..396) are ignored."""
    found = {int(p.name[:4]): p for p in folder.glob("*.mp4") if p.name[:4].isdigit()}
    return {i: p for i, p in found.items() if 1 <= i <= SETUPS * VIEWS}


def run_stats(folder: Path, active_threshold: float = ACTIVE) -> np.ndarray:
    """Array (stats, 198) for one run, ordered by scenario id."""
    files = mask_files(folder)
    if sorted(files) != list(range(1, SETUPS * VIEWS + 1)):
        raise ValueError(f"{folder}: expected masks for ids 1..198, found {len(files)}")
    rows = [clip_stats(read_mask(files[i]), active_threshold) for i in range(1, SETUPS * VIEWS + 1)]
    return np.array([[r[s] for r in rows] for s in STATS])


def setup_means(per_clip: np.ndarray) -> np.ndarray:
    """(stats, 198) -> (stats, 66): mean over the 3 views of each setup, ignoring clips without motion."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(per_clip.reshape(len(STATS), SETUPS, VIEWS), axis=2)


def paired_ci(a: np.ndarray, b: np.ndarray, resamples: int, seed: int) -> dict:
    keep = ~(np.isnan(a) | np.isnan(b))
    diff = (a - b)[keep]
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(resamples, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"delta": float(diff.mean()), "ci95": [float(low), float(high)], "setups": int(keep.sum())}


def arm_stats(masks: Path, runs: list[str], fps: int, active_threshold: float = ACTIVE) -> np.ndarray:
    """(stats, 198) averaged over runs (nan-aware for onset/settle of clips without motion)."""
    stacked = np.stack([run_stats(masks / "generated" / run / f"{fps}FPS", active_threshold) for run in runs])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # onset/settle are nan for clips that never move
        return np.nanmean(stacked, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", type=Path, required=True, help=".../physics-IQ-benchmark-verified/video-masks")
    parser.add_argument("--a", nargs="+", required=True, help="run folder names of arm A")
    parser.add_argument("--b", nargs="+", required=True, help="run folder names of arm B")
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--active", type=float, default=ACTIVE,
                        help="share of the frame a mask must cover for a frame to count as moving (default 0.001)")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    real = run_stats(args.masks / "real" / f"{args.fps}FPS", args.active)
    a, b = arm_stats(args.masks, args.a, args.fps, args.active), arm_stats(args.masks, args.b, args.fps, args.active)
    name_a, name_b = args.a[0].rsplit("-run_", 1)[0], args.b[0].rsplit("-run_", 1)[0]
    sa, sb, sr = setup_means(a), setup_means(b), setup_means(real)
    summary = {"a": args.a, "b": args.b, "fps": args.fps, "active_threshold": args.active, "resamples": args.resamples,
               "medians": {name: {s: float(np.nanmedian(x[i])) for i, s in enumerate(STATS)}
                           for name, x in (("real", real), (name_a, a), (name_b, b))},
               "a_minus_b": {s: paired_ci(sa[i], sb[i], args.resamples, args.seed) for i, s in enumerate(STATS)},
               "a_minus_real": {s: paired_ci(sa[i], sr[i], args.resamples, args.seed) for i, s in enumerate(STATS)},
               "b_minus_real": {s: paired_ci(sb[i], sr[i], args.resamples, args.seed) for i, s in enumerate(STATS)}}

    print(f"{'':10s} {'real':>9s} {name_a:>16s} {name_b:>16s}   {name_a} - {name_b} [95% CI over setups]")
    for s in STATS:
        m, c = summary["medians"], summary["a_minus_b"][s]
        scale = 100 if s == "area" else 1
        unit = "% of frame" if s == "area" else "frames"
        print(f"{s:10s} {m['real'][s] * scale:9.2f} {m[name_a][s] * scale:16.2f} {m[name_b][s] * scale:16.2f}   "
              f"{c['delta'] * scale:+.2f} [{c['ci95'][0] * scale:+.2f}, {c['ci95'][1] * scale:+.2f}] {unit}")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
