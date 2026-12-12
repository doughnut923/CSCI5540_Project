"""Rebuild the per-seed and three-seed tables from the measured training steps."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean, median


AXES = ("resolution", "count")
LEVELS = ("low", "medium", "high")
METHODS = ("bigmac", "distrain", "optimus")
SEEDS = (1234, 1235, 1236)
SAMPLE_COLUMNS = ("sample_1", "sample_2", "sample_3", "sample_4")
LEVEL_METRICS = ("mean_step_ms", "samples_per_second", "peak_gib", "sample_weighted_step_ms",
                 "median_step_ms", "mean_after_first_4_ms", "mean_after_first_12_ms")
CHANGE_METRICS = ("mean_step_ms", "sample_weighted_step_ms", "median_step_ms",
                  "mean_after_first_4_ms", "mean_after_first_12_ms")
STEP_FIELDS = ("axis", "method", "level", "seed", "measured_step", *SAMPLE_COLUMNS,
               "visual_tokens_per_sample", "step_ms", "peak_gpu_gib")


def load_steps(path):
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != STEP_FIELDS:
            raise ValueError("Unexpected timing table columns")
        for row in reader:
            key = (row["axis"], row["method"], row["level"], int(row["seed"]))
            groups[key].append(row)
    if set(groups) != set(product(AXES, METHODS, LEVELS, SEEDS)):
        raise ValueError("The timing table must contain all 54 experiment cells")
    return groups


def per_seed(key, rows):
    axis, method, level, seed = key
    budget = {"low": 94, "medium": 186, "high": 129}[level] if axis == "resolution" else 48
    if len(rows) != budget:
        raise ValueError(f"Unexpected number of timed steps for {key}")

    durations, peaks, order, tokens_per_step = [], [], [], []
    tokens_by_sample, times_by_tokens = {}, defaultdict(list)
    for index, row in enumerate(rows, 1):
        if int(row["measured_step"]) != index:
            raise ValueError(f"Missing or out-of-order timed step at {key}, {index}")
        token_count = int(row["visual_tokens_per_sample"])
        ms = float(row["step_ms"])
        gib = float(row["peak_gpu_gib"])
        if token_count <= 0 or not all(math.isfinite(v) and v > 0 for v in (ms, gib)):
            raise ValueError(f"Invalid measurement at {key}, {index}")
        ids = [row[col] for col in SAMPLE_COLUMNS]
        for sample in ids:
            if not sample or tokens_by_sample.setdefault(sample, token_count) != token_count:
                raise ValueError(f"Inconsistent sample/token mapping at {key}, {index}")
        order.append(ids)
        tokens_per_step.append(token_count)
        times_by_tokens[token_count].append(ms)
        durations.append(ms)
        peaks.append(gib)
    if len(tokens_by_sample) != (375 if axis == "resolution" else 12):
        raise ValueError(f"Unexpected number of distinct samples for {key}")
    if axis == "count":
        visits = Counter(sample for step in order for sample in step)
        if set(tokens_per_step) != {576} or set(visits.values()) != {16}:
            raise ValueError(f"Image-count workload changed for {key}")

    # Reweight bucket means by distinct source samples, removing excess bucket visits.
    unique_by_tokens = Counter(tokens_by_sample.values())
    # Preserve the addition order used for the published CSV across Python versions.
    weighted_total = 0.0
    for tokens, sample_count in unique_by_tokens.items():
        weighted_total += mean(times_by_tokens[tokens]) * sample_count
    weighted = weighted_total / len(tokens_by_sample)
    avg = mean(durations)
    order_hash = hashlib.sha256(json.dumps(order).encode("ascii")).hexdigest()
    return dict(axis=axis, method=method, level=level, seed=seed, steps=budget,
                unique_samples=len(tokens_by_sample), sample_visits=budget * len(SAMPLE_COLUMNS),
                mean_step_ms=avg, median_step_ms=median(durations), samples_per_second=4000 / avg,
                peak_gib=max(peaks), visited_mean_visual_tokens=mean(tokens_per_step),
                sample_weighted_step_ms=weighted, mean_after_first_4_ms=mean(durations[4:]),
                mean_after_first_12_ms=mean(durations[12:]), first_timed_ms=durations[0],
                longest_timed_ms=max(durations), visit_order_sha256=order_hash)


def sample_sd(values):
    # Keep the two-pass sample variance used for the published CSVs. Python's
    # statistics.stdev changed its rounding algorithm after those tables were made.
    center = mean(values)
    offsets = [value - center for value in values]
    sum_squares = sum(Fraction(offset ** 2) for offset in offsets)
    residual = sum(Fraction(offset) for offset in offsets)
    corrected = sum_squares - residual ** 2 / len(values)
    return math.sqrt(corrected / (len(values) - 1))


def summarize(cells):
    for axis, level in product(AXES, LEVELS):
        digests = {cells[axis, method, level, seed]["visit_order_sha256"]
                   for method, seed in product(METHODS, SEEDS)}
        if len(digests) != 1:
            raise ValueError(f"Sample order changed between runs for {axis}/{level}")

    summary = []
    for axis, method in product(AXES, METHODS):
        row = dict(axis=axis, method=method)
        for level in LEVELS:
            for metric in LEVEL_METRICS:
                values = [cells[axis, method, level, s][metric] for s in SEEDS]
                row[f"{level}_{metric}"] = mean(values)
                row[f"{level}_{metric}_sd"] = sample_sd(values)
        for metric in CHANGE_METRICS:
            changes = []
            for seed in SEEDS:
                high = cells[axis, method, "high", seed][metric]
                low = cells[axis, method, "low", seed][metric]
                change = 100 * (high / low - 1)
                row[f"{metric}_high_vs_low_pct_{seed}"] = change
                changes.append(change)
            row[f"{metric}_high_vs_low_pct_mean"] = mean(changes)
            row[f"{metric}_high_vs_low_pct_sd"] = sample_sd(changes)
        summary.append(row)
    return summary


def write_csv(path, rows):
    with path.open("w", encoding="ascii", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=Path, required=True, help="Compressed per-step CSV")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination for the two result tables")
    args = parser.parse_args()
    cells = {key: per_seed(key, rows) for key, rows in load_steps(args.steps).items()}
    table = summarize(cells)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_seed.csv", list(cells.values()))
    write_csv(args.output_dir / "three_seed_summary.csv", table)


if __name__ == "__main__":
    main()
