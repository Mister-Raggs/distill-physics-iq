#!/usr/bin/env python3
"""How far apart must two Physics-IQ Verified scores be to be told apart? (docs/physics-iq-phase2-plan.md, part 3)

For each entry (one or more scored runs), from the official scorer's per-run CSVs:
  mean Verified score over runs, the leaderboard-style run SD, a 95% CI from a bootstrap
  over the 66 setups, and the design effect (variance of the setup-clustered mean divided
  by the variance when the 198 clips are treated as independent).
For each pair of entries: the paired setup-bootstrap 95% CI of the difference and the
resolvable gap, 1.96 x the bootstrap SD of the difference (the smallest difference whose
CI excludes 0).

Run in the scorer's environment, after scoring:

    uv run python physiq_precision.py --results .../physics-IQ-benchmark-verified/results \\
        --entry wan22-T40=teacher40-bpp-run_01,teacher40-bpp-run_02,... --entry ... --out precision.json
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from physiq_analysis import load_arm


def bootstrap_means(values: np.ndarray, resamples: int, rng) -> np.ndarray:
    """Means of `values` (n, ...) resampled with replacement along axis 0."""
    idx = rng.integers(0, len(values), size=(resamples, len(values)))
    return values[idx].reshape(resamples, -1).mean(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--entry", action="append", required=True, help="name=run_csv_stem[,run_csv_stem...]")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    entries, reference = {}, None
    for spec in args.entry:
        name, runs = spec.split("=", 1)
        arm, scores = load_arm(args.results, runs.split(","), reference)
        reference = reference or arm
        entries[name] = {"final": arm["final"], "runs": scores}

    out = {"resamples": args.resamples, "seed": args.seed, "entries": {}, "pairs": {}}
    for name, e in entries.items():
        rng = np.random.default_rng(args.seed)
        clustered = bootstrap_means(e["final"], args.resamples, rng) * 100        # resample setups (rows)
        independent = bootstrap_means(e["final"].reshape(-1), args.resamples, rng) * 100  # resample clips
        runs = e["runs"]
        out["entries"][name] = {
            "verified_mean": float(np.mean(runs)), "runs": runs,
            "run_sd": float(np.std(runs, ddof=1)) if len(runs) > 1 else None,
            "ci95_setups": [float(x) for x in np.percentile(clustered, [2.5, 97.5])],
            "se_setups": float(clustered.std()), "se_clips_independent": float(independent.std()),
            "design_effect": float(clustered.var() / independent.var())}
    for (na, a), (nb, b) in itertools.combinations(entries.items(), 2):
        diff = (a["final"].mean(axis=1) - b["final"].mean(axis=1)) * 100
        boot = bootstrap_means(diff, args.resamples, np.random.default_rng(args.seed))
        out["pairs"][f"{na} - {nb}"] = {
            "delta": float(diff.mean()), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "resolvable_gap": float(1.96 * boot.std())}

    print(f"{'entry':24s} {'mean':>6s} {'run SD':>7s} {'95% CI over setups':>20s} {'design effect':>14s}")
    for name, e in out["entries"].items():
        sd = f"{e['run_sd']:.2f}" if e["run_sd"] is not None else "-"
        print(f"{name:24s} {e['verified_mean']:6.2f} {sd:>7s}   [{e['ci95_setups'][0]:6.2f}, {e['ci95_setups'][1]:6.2f}]"
              f" {e['design_effect']:14.2f}")
    print(f"\n{'pair':50s} {'delta':>7s} {'95% CI':>18s} {'resolvable gap':>15s}")
    for name, p in out["pairs"].items():
        print(f"{name:50s} {p['delta']:+7.2f}  [{p['ci95'][0]:+6.2f}, {p['ci95'][1]:+6.2f}] {p['resolvable_gap']:15.2f}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
