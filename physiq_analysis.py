#!/usr/bin/env python3
"""Paired comparison of two arms' Physics-IQ Verified runs (docs/physics-iq-paper-plan.md, "Statistics").

Reads the official scorer's per-run CSVs and recomputes each clip's Verified score
with the scorer's own code (IQTable), checking that the clip mean reproduces the
official score. The 198 clips are 66 setups x 3 camera views, so the confidence
interval comes from a paired bootstrap over setups (CSV rows), not clips. With
several runs per arm, each clip's score is averaged over that arm's runs first.

Each contrast A - B gets one of three readings (smallest effect of interest 2.0 points):
  difference     95% CI excludes 0 and |delta| >= 2.0
  no difference  95% CI inside (-2.0, +2.0)
  inconclusive   anything else

Run inside the scorer's environment, after scoring:

    cd ~/SageMaker/physiq/physics-IQ-benchmark && uv run python ~/SageMaker/clipfork/physiq/physiq_analysis.py \\
        --results ~/SageMaker/physiq/scores/physics-IQ-benchmark-verified/results \\
        --a student4-bpp-run_01 --b teacher40-bpp-run_01 --out ~/SageMaker/physiq/scores/gate.json

Several runs per arm: --a student4-bpp-run_0{1,2,3,4} --b teacher40-bpp-run_0{1,2,3,4}.
The pre-set location-vs-timing test uses runs 2-4 only, with --ci 97.5.
"""

import argparse
import json
from pathlib import Path

import numpy as np

SESOI = 2.0  # points
PUBLISHED_TEACHER = 32.2  # Wan2.2-I2V-A14B on the Verified leaderboard
METRICS = ("spatial", "spatiotemporal", "weighted_spatial", "mse")


def clip_scores(csv: Path) -> dict:
    """Per-clip Verified scores, shape (setups, views), from the scorer's own IQTable."""
    from physiq.calculate_iq_score_stable import VERIFIED_SCORE_KEY, IQTable, clip

    table = IQTable.from_csv(str(csv))
    per_clip = clip(table.compute_scores_scenario_by_view())
    shape = (len(table), len(IQTable.views))
    official = table.get_output_dict()[VERIFIED_SCORE_KEY]
    final = per_clip["final_arithmetic"].to_numpy().reshape(shape)
    if abs(final.mean() - official) > 1e-9:
        raise ValueError(f"{csv.name}: clip mean {final.mean()} != official Verified score {official}")
    keys = {"spatial": table.spatial_iou_key, "spatiotemporal": table.spatiotemporal_iou_key,
            "weighted_spatial": table.weighted_spatial_iou_key, "mse": table.mse_key}
    return {"scenarios": table.df["scenario"].tolist(), "official": official, "final": final,
            **{m: per_clip[keys[m] + "_score"].to_numpy().reshape(shape) for m in METRICS}}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, resamples: int, seed: int, ci: float = 95.0) -> dict:
    """Mean difference a - b in points with a CI, resampling setups (rows) with replacement."""
    diff = (a.mean(axis=1) - b.mean(axis=1)) * 100
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(resamples, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [(100 - ci) / 2, (100 + ci) / 2])
    return {"delta": float(diff.mean()), "ci": [float(low), float(high)], "ci_level": ci,
            "setups_a_better": int((diff > 0).sum()), "setups_b_better": int((diff < 0).sum()),
            "setups": len(diff)}


def reading(delta: float, low: float, high: float) -> str:
    if (low > 0 or high < 0) and abs(delta) >= SESOI:
        return "difference"
    if -SESOI < low and high < SESOI:
        return "no difference"
    return "inconclusive"


def align(a: dict, b: dict) -> tuple[dict, dict]:
    """Reorder b's rows to a's scenario order; both runs must cover the same setups."""
    if sorted(a["scenarios"]) != sorted(b["scenarios"]):
        raise ValueError("The two runs do not cover the same scenarios")
    order = [b["scenarios"].index(s) for s in a["scenarios"]]
    aligned = {k: (v[order] if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    return a, {**aligned, "scenarios": list(a["scenarios"])}


def load_arm(results: Path, runs: list[str], reference: dict | None) -> tuple[dict, list[float]]:
    """One arm's per-clip scores averaged over its runs (rows in reference's scenario order), and each run's score."""
    loaded = [clip_scores(results / f"{run}.csv") for run in runs]
    reference = reference or loaded[0]
    loaded = [align(reference, run)[1] for run in loaded]
    mean = {k: np.mean([run[k] for run in loaded], axis=0) for k in ("final", *METRICS)}
    return {**mean, "scenarios": list(reference["scenarios"])}, [run["official"] * 100 for run in loaded]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="scorer output .../physics-IQ-benchmark-verified/results")
    parser.add_argument("--a", nargs="+", required=True, help="run folder name(s), e.g. student4-bpp-run_01")
    parser.add_argument("--b", nargs="+", required=True, help="run folder name(s), e.g. teacher40-bpp-run_01")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ci", type=float, default=95.0, help="confidence level in percent")
    parser.add_argument("--out", type=Path, help="write the summary as JSON")
    args = parser.parse_args()

    a, a_runs = load_arm(args.results, args.a, None)
    b, b_runs = load_arm(args.results, args.b, a)
    name_a, name_b = args.a[0].rsplit("-run_", 1)[0], args.b[0].rsplit("-run_", 1)[0]
    main_contrast = paired_bootstrap(a["final"], b["final"], args.resamples, args.seed, args.ci)
    main_contrast["reading"] = reading(main_contrast["delta"], *main_contrast["ci"])
    sub = {m: paired_bootstrap(a[m], b[m], args.resamples, args.seed, args.ci) for m in METRICS}
    pattern = sub["spatial"]["ci"][0] > 0 and sub["spatiotemporal"]["ci"][1] < 0
    summary = {
        "a": args.a, "b": args.b, "resamples": args.resamples, "seed": args.seed, "ci_level": args.ci,
        "verified_per_run": {name_a: a_runs, name_b: b_runs},
        "verified_mean_sd": {name: [float(np.mean(r)), float(np.std(r, ddof=1)) if len(r) > 1 else None]
                             for name, r in ((name_a, a_runs), (name_b, b_runs))},
        "contrast": main_contrast,
        # Descriptive, except the pre-set location-vs-timing test (runs 2-4, --ci 97.5).
        "sub_scores": sub,
        "sub_score_means": {m: {name_a: float(a[m].mean() * 100), name_b: float(b[m].mean() * 100)} for m in METRICS},
        "location_better_timing_worse": bool(pattern),
    }

    c = main_contrast
    for name, (m, sd) in summary["verified_mean_sd"].items():
        runs = summary["verified_per_run"][name]
        print(f"Verified {name}: {m:.2f}" + (f" +/- {sd:.2f} over {len(runs)} runs" if sd is not None else "")
              + f"  (runs: {', '.join(f'{r:.2f}' for r in runs)})")
    print(f"{name_a} - {name_b}: {c['delta']:+.2f} points, {args.ci:g}% CI [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] "
          f"over {c['setups']} setups -> {c['reading']}")
    print(f"setups where {name_a} is better / worse: {c['setups_a_better']} / {c['setups_b_better']}")
    for m in METRICS:
        s_m, means = sub[m], summary["sub_score_means"][m]
        print(f"  {m:17s} {means[name_a]:6.2f} vs {means[name_b]:6.2f}  delta {s_m['delta']:+.2f} "
              f"[{s_m['ci'][0]:+.2f}, {s_m['ci'][1]:+.2f}]")
    print(f"spatial > 0 and spatiotemporal < 0, both CIs excluding 0: {'yes' if pattern else 'no'} "
          "(the pre-set test is runs 2-4 at --ci 97.5)")
    for name, (m, _) in summary["verified_mean_sd"].items():
        if name.startswith("teacher40") and m < PUBLISHED_TEACHER - 5:  # the published 32.2 is Wan2.2-I2V-A14B
            print(f"CHECK: {name} is {PUBLISHED_TEACHER - m:.1f} points below the published {PUBLISHED_TEACHER}; "
                  "investigate the setup before interpreting (paper plan).")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
