# How Image Resolution and Image Count Affect Multimodal Training Pipelines

Research code and measurements for the CSCI5540 Group 8 final report. We compare three Qwen2-VL training pipelines on **8 A800 GPUs**. In one experiment, each sample contains two images and their resolution varies. In the other, the number of images varies while each sample has exactly 576 visual tokens. Each method receives the same ordered inputs within a workload. The benchmark covers three model seeds, 54 runs and 4,977 timed optimizer updates.

[Benchmark results and interpretation](benchmarks/a800/README.md) · [Per-seed measurements](benchmarks/a800/results/per_seed.csv) · [Three-seed summary](benchmarks/a800/results/three_seed_summary.csv)

## Reproduce the paper on CPU

To rebuild the summary used in Table 1, run these commands in a macOS or Linux terminal with Git and Python 3.8 or later. The script uses the Python standard library and the published per-step measurements.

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

For **Tables 2–4**, run the three [analysis scripts](benchmarks/a800/analysis/README.md) from the repository root. They print the image-count bucket medians, the contribution of the first measured update, and the resolution bucket medians.

```sh
python3 benchmarks/a800/analysis/count_buckets.py
python3 benchmarks/a800/analysis/timing_sensitivity.py
python3 benchmarks/a800/analysis/resolution_buckets.py
```

For **Figures 1–5**, follow the [figure reproduction guide](benchmarks/a800/figures/README.md) to install the plotting dependencies and generate all five PDF figures from the measured data and the pipeline layout.

## Rerun the three training methods

1. [Prepare and verify the inputs](benchmarks/a800/inputs/README.md). From the repository root, set `WORK` to a fresh absolute path outside the checkout. Rebuild the resolution inputs, verify their checksums, and audit the image-count inputs with the pinned processor.
2. [Build and verify the runtime](benchmarks/a800/runtime/README.md). Use the listed Linux, Python, CUDA and library versions. The build downloads pinned sources, checks their hashes, applies the model patches and runs an import check.
3. [Run both workload axes and repeat the seeds](benchmarks/a800/training/README.md). Prepare the pinned method checkouts, run the resolution and image-count launchers for seed 1234, then run the repeat driver for seeds 1235 and 1236. The first two launchers each start with a Low smoke test of two measured updates per method. Each completed axis produces `full_verified.json` with nine method/level combinations.

The [resolution](benchmarks/a800/training/resolution/run.py) and [image-count](benchmarks/a800/training/count/run.py) launchers each run **all three methods**, including DistTrain. The training guide checks out the exact source revision for each. You can also inspect the measured implementations directly.

| Implementation | How it runs the vision encoder | Pinned training source |
| --- | --- | --- |
| BigMac (fused pipeline) | The first language stage also runs the encoder. | [Fused pipeline](https://github.com/doughnut923/CSCI5540_Project/blob/87d14c5f9ea67431addef920d083ac4485fd36e8/track_b_cluster/bridge/pp2_equivalence.py) |
| DistTrain | One GPU runs the encoder and passes its output to seven language stages. | [Disaggregated pipeline](https://github.com/doughnut923/CSCI5540_Project/blob/7f7aee2aac02a9caf6c02724373cd8fbfd083d84/track_b_cluster/bridge/disagg_units.py) |
| Optimus-inspired | Each pipeline stage holds an encoder replica. Four replicas process the four microbatches per update. | [Replicated encoder pipeline](https://github.com/doughnut923/CSCI5540_Project/blob/69f84ffdb7fa33775b18743bae1f3aaa9fcd8c23/track_b_cluster/bridge/optimus_qwen.py) |

## Repository layout

| Directory | Contents |
| --- | --- |
| [benchmarks/a800/inputs](benchmarks/a800/inputs/) | Workload definitions, input reconstruction and checksum verification |
| [benchmarks/a800/runtime](benchmarks/a800/runtime/) | Runtime build script and model compatibility patches |
| [benchmarks/a800/training](benchmarks/a800/training/) | Training launchers, seed repeats and allocation checks |
| [benchmarks/a800/results](benchmarks/a800/results/) | Recorded per-step timings and published summary tables |
| [benchmarks/a800/analysis](benchmarks/a800/analysis/) | CPU scripts for Tables 1–4 and the timing checks in the discussion |
| [benchmarks/a800/figures](benchmarks/a800/figures/) | Reproducible plotting code for Figures 1–5 |
| [pilots/image-resolution](pilots/image-resolution/) and [pilots/image-count](pilots/image-count/) | Earlier data preparation and processor checks from the midterm |
