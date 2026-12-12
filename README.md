# CSCI5540 Group 8 — Multimodal training under heterogeneous image workloads

We compared the team's BigMac fused pipeline, DistTrain, and Optimus-inspired pipeline on 8 A800 GPUs. The final benchmark varies image resolution at two images per sample, or image count at 576 visual tokens per sample. Each implementation saw the same ordered samples within each workload. The [benchmark report](benchmarks/a800/README.md) gives the workload definitions, measurement boundaries and results across three model seeds.

## Rebuild the report tables on CPU

Run the following with Git and Python 3.8 or later. The script uses the Python standard library and the published per-step measurements.

```sh
git clone https://github.com/doughnut923/CSCI5540_Project.git
cd CSCI5540_Project
python3 benchmarks/a800/analysis/summarize.py \
    --steps benchmarks/a800/results/timed_steps.csv.gz \
    --output-dir reproduced_tables
cmp reproduced_tables/per_seed.csv benchmarks/a800/results/per_seed.csv
cmp reproduced_tables/three_seed_summary.csv benchmarks/a800/results/three_seed_summary.csv
```

The two `cmp` commands exit successfully without output when both generated files match the release. `per_seed.csv` has 54 run summaries. `three_seed_summary.csv` has six method/workload rows with step time, throughput, peak allocated memory and paired High-to-Low changes. The [analysis notes](benchmarks/a800/analysis/README.md) explain the columns and the checks on all 4,977 timed updates.

## Rerun the three training methods

1. [Prepare and verify the inputs](benchmarks/a800/inputs/README.md). From the repository root, set `WORK` to a fresh absolute path outside the checkout. Rebuild the resolution inputs, verify their checksums, and audit the image-count inputs with the pinned processor.
2. [Build and verify the runtime](benchmarks/a800/runtime/README.md). Use the listed Linux, Python, CUDA and library versions. The build downloads pinned sources, checks their hashes, applies the model patches and runs an import check.
3. [Run both workload axes and repeat the seeds](benchmarks/a800/training/README.md). Prepare the pinned method checkouts, run the resolution and image-count launchers for seed 1234, then run the repeat driver for seeds 1235 and 1236. The first two launchers each start with a Low smoke test of two measured updates per method. Each completed axis produces `full_verified.json` with nine method/level combinations.

**DistTrain is included in the same launchers** as BigMac and the Optimus-inspired pipeline. The runners load the [pinned DistTrain implementation](https://github.com/doughnut923/CSCI5540_Project/blob/7f7aee2aac02a9caf6c02724373cd8fbfd083d84/track_b_cluster/bridge/disagg_units.py), assign one GPU to the vision encoder and seven to the language pipeline, and collect the same whole-update timing and memory metrics. For the exact launch arguments, see the [resolution runner](benchmarks/a800/training/resolution/run.py) and [image-count runner](benchmarks/a800/training/count/run.py).
