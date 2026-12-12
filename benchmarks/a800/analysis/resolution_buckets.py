"""Reproduce Table 4 and the Medium–High comparison for matched token counts."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from summarize import METHODS, SEEDS, load_steps, per_seed, summarize


def bucket_medians(rows, updates_per_bucket):
    durations = defaultdict(list)
    for row in rows:
        tokens = int(row["visual_tokens_per_sample"])
        durations[tokens].append(float(row["step_ms"]))
    if any(len(times) != updates_per_bucket for times in durations.values()):
        raise ValueError("Unexpected number of updates in a resolution bucket")
    return {tokens: median(times) for tokens, times in durations.items()}


def main():
    groups = load_steps(Path(__file__).resolve().parents[1] / "results" / "timed_steps.csv.gz")
    # Apply the same run-integrity and sample-order checks as the main tables.
    summarize({key: per_seed(key, rows) for key, rows in groups.items()})
    common_tokens = (50, 221, 392)
    for method in METHODS:
        buckets = {}
        for seed in SEEDS:
            for level, expected in (("medium", 31), ("high", 43)):
                rows = groups["resolution", method, level, seed]
                buckets[level, seed] = bucket_medians(rows, expected)
            common = set(buckets["medium", seed]) & set(buckets["high", seed])
            if common != set(common_tokens):
                raise ValueError("Unexpected shared processor outputs")

        print(method)
        for n in common_tokens:
            high = [buckets["high", seed][n] for seed in SEEDS]
            difference = [buckets["medium", seed][n] - buckets["high", seed][n]
                          for seed in SEEDS]
            print(f"  {n} tokens: High {mean(high):.1f} ms, Medium minus High {mean(difference):+.1f} ms")
        changes = [100 * (buckets["high", seed][392] / buckets["high", seed][50] - 1)
                   for seed in SEEDS]
        differences = [buckets["high", seed][392] - buckets["high", seed][50] for seed in SEEDS]
        print(f"  Paired absolute difference: {mean(differences):.1f} ms")
        print(f"  Paired High-bucket change: {mean(changes):+.1f}% (per seed: {changes})")

    for level in ("medium", "high"):
        runs = [[float(row["step_ms"]) for row in groups["resolution", "bigmac", level, seed]]
                for seed in SEEDS]
        first = [run[0] for run in runs]
        print(f"BigMac {level}: first timed update {min(first)/1000:.2f}–{max(first)/1000:.2f} s")
        for skip in (0, 1):
            avg = mean(mean(run[skip:]) for run in runs)
            print(f"  Skip {skip}: {avg:.1f} ms")


if __name__ == "__main__":
    main()
