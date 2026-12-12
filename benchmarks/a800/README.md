# Image heterogeneity and training step time

We evaluated three training pipelines on 8 A800 GPUs. Part B varies image resolution while keeping two images per sample. Part C varies the number of images while keeping exactly 576 visual tokens per sample. Each implementation processed the same samples in the same order within a workload. Across three model seeds (1234, 1235 and 1236), the benchmark covers 54 runs and 4,977 timed optimizer updates.

[Step-by-step reproduction guide](../../README.md) · [Measured updates](results/timed_steps.csv.gz) · [Summary tables](results/) · [Analysis for Tables 1–4](analysis/README.md) · [Figures 1–5](figures/README.md)

## Results

Times are milliseconds per optimizer update, reported as the mean ± sample standard deviation of three run means. **High vs. Low compares each method with its own Low workload on the same axis.** We calculate the percentage change within each seed, then average the three percentages. Positive values mean that High took longer.

| Workload | Implementation | Low (ms) | Medium (ms) | High (ms) | High vs. Low |
| --- | --- | ---: | ---: | ---: | ---: |
| B: resolution | BigMac (fused pipeline) | 731.6 ± 6.5 | 780.2 ± 5.3 | 752.9 ± 19.5 | +2.9% |
| B: resolution | DistTrain | 676.3 ± 16.0 | 707.1 ± 4.3 | 711.5 ± 14.2 | +5.3% |
| B: resolution | Optimus-inspired pipeline | 359.5 ± 2.5 | 391.8 ± 2.7 | 392.8 ± 3.8 | +9.3% |
| C: image count | BigMac (fused pipeline) | 746.2 ± 2.9 | 769.3 ± 8.0 | 802.1 ± 42.8 | +7.5% |
| C: image count | DistTrain | 735.2 ± 4.6 | 737.8 ± 6.5 | 748.7 ± 6.2 | +1.8% |
| C: image count | Optimus-inspired pipeline | 380.4 ± 0.5 | 411.4 ± 3.3 | 413.6 ± 1.3 | +8.7% |

The [per-seed measurements](results/per_seed.csv) include throughput in samples per second and peak allocated memory per GPU. The [summary table](results/three_seed_summary.csv) reports variation across seeds.

The Optimus-inspired implementation had the lowest mean step time at every level on both axes. On Part B, BigMac had the smallest average High-over-Low increase. Its paired changes were +6.1%, −0.5% and +3.1% across the three seeds.

On Part C, BigMac's High workload increased the mean step time by 7.5%, while the median step increased by just 0.5%. One early timed update took 5.8 seconds. In a post-hoc check, omitting the first 12 timed updates from every run gave a 0.6% increase for BigMac on Part C. Twelve updates span whole cycles of each image-count mix. The main table includes every timed update. The records do not establish the cause of the slow steps.

## Workloads and timing

| | Part B: resolution | Part C: image count |
| --- | --- | --- |
| Low | All images have a side length of 256 pixels | One image per sample |
| Medium | A mix of 128, 256 and 384 pixels | A mix of 1, 2 and 3 images per sample |
| High | A mix of 128 and 384 pixels | A mix of 1, 2, 4 and 8 images per sample |
| Coverage per run | 375 distinct sample IDs per level. 94, 186 and 129 measured updates | 12 prepared samples per level, drawn from eight photos. 48 measured updates and 16 visits per sample |
| Visual tokens per sample | The original mixes averaged about 162, 163 and 164. The samples actually timed averaged 162, 201 and 221 because the length buckets repeat samples at different rates. | Exactly 576 across all images. An update contains samples of one image count. The count can change between updates. |

All runs used the same Qwen2-VL configuration, 28 language layers, 32 vision layers, BF16, full-model AdamW and four samples per optimizer update. Timing begins after input preparation and covers forward propagation, backpropagation, communication and the optimizer update. Each run has one untimed warm-up update. Image preprocessing and one-time planning are outside the timer.

The implementations differ in encoder placement, pipeline layout and gradient clipping. The BigMac code exercises the fused pipeline implementation. These results cannot isolate the effect of nested vision scheduling. Compare changes within each axis when interpreting the two workloads together. The axes use different sample pools, visual budgets and run lengths.

## Reproduction

The [analysis instructions](analysis/) explain how to rebuild the tables from the [released measurements](results/) without training. To rerun training, follow the [input preparation](inputs/), [runtime setup](runtime/) and [training instructions](training/).
