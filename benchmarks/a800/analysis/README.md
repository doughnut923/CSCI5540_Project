# Reproduce the summary tables

Run the following from the repository root with Python 3.8 or later. The analysis uses the standard library and can run without a GPU.

```sh
python3 benchmarks/a800/analysis/summarize.py \
    --steps benchmarks/a800/results/timed_steps.csv.gz \
    --output-dir reproduced_tables
```

The public timing table contains 4,977 measured optimizer updates. Each row identifies the workload, method, level, model seed, four sample IDs, visual tokens per sample, elapsed milliseconds and peak memory allocated on any single GPU (GiB). The measurements exclude one warm-up update at the start of each run. The analysis checks every run's step count, sample coverage and sample order.

- **Per-seed metrics.** The mean, median and peak use all measured updates within an experimental condition. Throughput is the number of sample visits divided by total measured seconds. The sample-weighted mean step time weights each visual-token bucket's mean by its share of distinct samples. This accounts for repeated visits to obtain full bucket coverage.
- **Three-seed metrics.** The level columns summarize three independent run means, medians, throughputs or peaks, as indicated by the metric name. Each `_sd` is the sample standard deviation across the three seeds. The High-versus-Low comparison pairs the two levels of the same method, workload and seed. A positive percentage means the High run took longer. The final effect is the arithmetic mean of these three paired percentage changes.
- **Sensitivity to early steps.** The median shows the duration of a typical update. The columns `mean_after_first_4_ms` and `mean_after_first_12_ms` are post-hoc sensitivity analyses that apply the same exclusions to every run. In the image-count experiment, twelve updates span complete bucket cycles for all three levels. The primary means retain every measured update, including unusually slow steps.

The generated files are [per_seed.csv](../results/per_seed.csv) (54 conditions) and [three_seed_summary.csv](../results/three_seed_summary.csv) (six workload/method combinations).

## Reproduce Tables 2–4 and the timing checks

Run these commands from the repository root. Each script uses the released optimizer-update trace and prints its results to standard output.

```sh
python3 benchmarks/a800/analysis/count_buckets.py
python3 benchmarks/a800/analysis/timing_sensitivity.py
python3 benchmarks/a800/analysis/resolution_buckets.py
```

| Report table | What to read in the output |
| --- | --- |
| Table 2. Step time by image count | The first script reports milliseconds for 1, 2, 4 and 8 images per sample. It joins the timed sample IDs to the [processor audit](../inputs/count/suite/image_count_high/input_audit.json), takes the median of 12 updates in each count group per run, then averages the three seed medians. |
| Table 3. First-update timing | In the second script, the block headed `seed,all_difference_s,first_difference_s,remaining_difference_s,first_share_pct` splits each seed's BigMac High-minus-Low time difference into the first update and updates 2–48. The first three difference columns are in seconds. |
| Table 4. Step time by resolution | The third script reports the High-workload median step time for 50, 221 and 392 visual tokens per sample, averaged across seeds. The “Paired High-bucket change” line gives the 392-versus-50 percentage change calculated within each seed and averaged. |

The second script also prints changes under different timing statistics and early-step exclusions. The third compares the Medium and High workloads at the token counts they share.
