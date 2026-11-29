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
