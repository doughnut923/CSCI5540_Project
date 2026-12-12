"""Reproduce Table 2 from within-run medians in the High image-count workload."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from summarize import METHODS, SAMPLE_COLUMNS, SEEDS, load_steps, per_seed


def main():
    benchmark = Path(__file__).resolve().parents[1]
    audit = benchmark / "inputs/count/suite/image_count_high/input_audit.json"
    with audit.open(encoding="utf-8") as source:
        samples = json.load(source)["samples"]
    counts = (1, 2, 4, 8)
    image_counts = {sample["sample_id"]: sample["image_count"] for sample in samples}
    if len(samples) != 12 or Counter(image_counts.values()) != {n: 3 for n in counts}:
        raise ValueError("Expected three distinct audited samples for each image count")

    groups = load_steps(benchmark / "results" / "timed_steps.csv.gz")
    medians = defaultdict(list)
    # Step zero was the untimed warm-up in the descending 8, 4, 2, 1 cycle.
    schedule = tuple(reversed(counts))
    for method in METHODS:
        for seed in SEEDS:
            key = ("count", method, "high", seed)
            rows = groups[key]
            per_seed(key, rows)
            by_count = defaultdict(list)
            for step, row in enumerate(rows, 1):
                count = schedule[step % len(schedule)]
                if any(image_counts[row[col]] != count for col in SAMPLE_COLUMNS):
                    raise ValueError(f"Audited image count differs from the schedule at {key}, step {step}")
                by_count[count].append(float(row["step_ms"]))
            for count in counts:
                medians[method, count].append(median(by_count[count]))

    print("images_per_sample," + ",".join(METHODS))
    for count in counts:
        values = [f"{mean(medians[method, count]):.1f}" for method in METHODS]
        print(",".join([str(count), *values]))


if __name__ == "__main__":
    main()
