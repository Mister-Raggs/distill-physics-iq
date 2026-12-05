#!/usr/bin/env python3
"""Two-stage bootstrap: resample setups, then each arm's runs within every resampled setup.

Sensitivity check for physiq_analysis.py, whose bootstrap resamples setups only (each clip's score
averaged over the arm's runs first). Here every resample draws 66 setups with replacement and, for
each drawn setup, draws runs with replacement, so run-to-run variation enters as well. Runs are
seed-matched across arms (run k uses seeds 1000*k + id in every arm), so when both arms have the same
runs the run indices are drawn jointly; otherwise each arm's runs are drawn independently. An arm
with one run gets no run resampling (its run-level spread cannot be estimated).

    python physiq_sensitivity.py --results .../results --a student4-bpp-run_0{1,2,3,4} --b teacher40-bpp-run_0{1,2,3,4}
"""

import argparse
import json
from pathlib import Path

import numpy as np

from physiq_analysis import align, clip_scores


def per_run_setups(results: Path, runs: list[str], reference: dict | None) -> tuple[np.ndarray, dict]:
    """(runs, setups): each run's per-setup Verified score (views averaged), in reference's setup order."""
    loaded = [clip_scores(results / f"{run}.csv") for run in runs]
    reference = reference or loaded[0]
    loaded = [align(reference, run)[1] for run in loaded]
    return np.stack([run["final"].mean(axis=1) for run in loaded]) * 100, reference


def two_stage(a: np.ndarray, b: np.ndarray, resamples: int, seed: int, paired: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = a.shape[1]
    out = np.empty(resamples)
    for k in range(resamples):
        s = rng.integers(0, n, size=n)
        ra = rng.integers(0, a.shape[0], size=(a.shape[0], n))
        rb = ra if paired else rng.integers(0, b.shape[0], size=(b.shape[0], n))
        out[k] = (a[ra, s].mean(axis=0) - b[rb, s].mean(axis=0)).mean()
    return out


def setups_only(a: np.ndarray, b: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    diff = a.mean(axis=0) - b.mean(axis=0)
    rng = np.random.default_rng(seed)
    return diff[rng.integers(0, len(diff), size=(resamples, len(diff)))].mean(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--a", nargs="+", required=True)
    parser.add_argument("--b", nargs="+", required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    a, ref = per_run_setups(args.results, args.a, None)
    b, _ = per_run_setups(args.results, args.b, ref)
    delta = float(a.mean() - b.mean())
    one = setups_only(a, b, args.resamples, args.seed)
    paired = [r.rsplit("-run_", 1)[1] for r in args.a] == [r.rsplit("-run_", 1)[1] for r in args.b]
    two = two_stage(a, b, args.resamples, args.seed, paired)
    summary = {"a": args.a, "b": args.b, "delta": delta, "runs_paired": paired,
               "setups_only": {"ci95": np.percentile(one, [2.5, 97.5]).tolist(), "se": float(one.std())},
               "setups_and_runs": {"ci95": np.percentile(two, [2.5, 97.5]).tolist(), "se": float(two.std())}}
    s1, s2 = summary["setups_only"], summary["setups_and_runs"]
    print(f"{args.a[0]} ({len(args.a)} runs) - {args.b[0]} ({len(args.b)} runs): {delta:+.2f}")
    print(f"  setups only      [{s1['ci95'][0]:+.2f}, {s1['ci95'][1]:+.2f}]  SE {s1['se']:.2f}")
    print(f"  setups and runs  [{s2['ci95'][0]:+.2f}, {s2['ci95'][1]:+.2f}]  SE {s2['se']:.2f}  ({s2['se'] / s1['se']:.2f}x, "
          f"runs {'paired' if paired else 'independent'})")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
