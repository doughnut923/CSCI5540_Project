"""Reproduce Table 3 and sensitivity statistics from the measured optimizer updates."""
from pathlib import Path
from statistics import mean, median

from summarize import SAMPLE_COLUMNS, SEEDS, load_steps, per_seed, summarize


def main():
    groups = load_steps(Path(__file__).resolve().parents[1] / "results" / "timed_steps.csv.gz")
    cells = {key: per_seed(key, rows) for key, rows in groups.items()}
    comparisons = summarize(cells)

    print("axis,method,seed_1234_pct,seed_1235_pct,seed_1236_pct,paired_mean_pct")
    for row in comparisons:
        changes = [row[f"mean_step_ms_high_vs_low_pct_{s}"] for s in (*SEEDS, "mean")]
        print(",".join([row["axis"], row["method"], *(f"{x:+.1f}" for x in changes)]))

    metrics = ("mean_step_ms", "median_step_ms", "mean_after_first_4_ms", "mean_after_first_12_ms")
    print("\naxis,method,all_mean_pct,median_pct,omit_first4_pct,omit_first12_pct")
    for row in comparisons:
        changes = [row[f"{metric}_high_vs_low_pct_mean"] for metric in metrics]
        print(",".join([row["axis"], row["method"], *(f"{x:+.1f}" for x in changes)]))

    print("\nseed,level,first_s,first_pct_of_timed_run,median_ms,mean_after12_ms")
    for seed in SEEDS:
        for level in ("low", "high"):
            values = [float(r["step_ms"]) for r in groups["count", "bigmac", level, seed]]
            print(f"{seed},{level},{values[0]/1000:.3f},{100*values[0]/sum(values):.1f},"
                  f"{median(values):.1f},{mean(values[12:]):.1f}")

    print("\nseed,all_difference_s,first_difference_s,remaining_difference_s,first_share_pct")
    for seed in SEEDS:
        low = [float(r["step_ms"]) for r in groups["count", "bigmac", "low", seed]]
        high = [float(r["step_ms"]) for r in groups["count", "bigmac", "high", seed]]
        total = (sum(high) - sum(low)) / 1000
        first = (high[0] - low[0]) / 1000
        print(f"{seed},{total:.3f},{first:.3f},{total-first:+.3f},{100*first/total:.1f}")

    print("\nlevel,visual_tokens,unique_ids,updates_per_run")
    for level in ("low", "medium", "high"):
        rows = groups["resolution", "bigmac", level, SEEDS[0]]
        for tokens in sorted({int(r["visual_tokens_per_sample"]) for r in rows}):
            bucket = [r for r in rows if int(r["visual_tokens_per_sample"]) == tokens]
            source_ids = {r[c] for r in bucket for c in SAMPLE_COLUMNS}
            print(f"{level},{tokens},{len(source_ids)},{len(bucket)}")


if __name__ == "__main__":
    main()
