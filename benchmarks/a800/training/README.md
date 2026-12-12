# Running the training benchmarks

The resolution and image-count benchmarks run the group's three implementations on 8 A800 GPUs. Each method uses four single-sample microbatches per optimizer update. The timer covers the forward pass, backward pass, communication and GPU AdamW update. It excludes input preparation and the one-time planning and calibration performed by the Optimus-inspired implementation.

## Prepare the inputs and software

Follow the [input preparation instructions](../inputs/README.md) and [runtime build instructions](../runtime/README.md). Set `BENCH` to the absolute path of the `benchmarks/a800` directory and `WORK` to your working directory. The commands below assume the prepared resolution suite is in `$WORK/resolution-suite`. Use the Python 3.12 training environment from the runtime build.

The training scripts apply timing hooks to temporary copies of the pinned team bridges. Clone the group repository into each location below and check out the specified commit. The resolution images and original eight photographs belong under the BigMac checkout, as described in the input instructions.

| Implementation | Checkout | Commit |
| --- | --- | --- |
| BigMac fused pipeline | `$WORK/sources/bigmac` | `87d14c5f9ea67431addef920d083ac4485fd36e8` |
| DistTrain | `$WORK/sources/distrain` | `7f7aee2aac02a9caf6c02724373cd8fbfd083d84` |
| Optimus-inspired pipeline | `$WORK/sources/optimus` | `69f84ffdb7fa33775b18743bae1f3aaa9fcd8c23` |

The input preparation procedure creates the BigMac checkout. From the group repository root, prepare the remaining two checkouts in the same directory:

```bash
repo=https://github.com/doughnut923/CSCI5540_Project.git
git clone "$repo" "$WORK/sources/distrain"
git -C "$WORK/sources/distrain" checkout --detach 7f7aee2aac02a9caf6c02724373cd8fbfd083d84
git clone "$repo" "$WORK/sources/optimus"
git -C "$WORK/sources/optimus" checkout --detach 69f84ffdb7fa33775b18743bae1f3aaa9fcd8c23
```

## Run seed 1234

Run these commands in Bash after activating the training environment. Each axis first performs one warm-up and two measured updates on Low for all three methods. Formal training starts after those checks pass. Each formal run excludes its first warm-up update from the reported timing.

```bash
source "$WORK/runtime/runtime_env.sh"
export PARTB_PYTHON="${PARTB_PYTHON:-$(command -v python)}"
"$PARTB_PYTHON" - <<'PYTHON'
import torch

names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(names)
if len(names) != 8 or any("A800" not in name for name in names):
    raise SystemExit("Select one node with eight visible A800 GPUs for the formal benchmark.")
PYTHON
common=(--sources "$WORK/sources" --images-root "$WORK/sources/bigmac"
        --model "$WORK/runtime/model" --bigmac "$WORK/runtime/BigMac")

"$PARTB_PYTHON" "$BENCH/training/resolution/run.py" "${common[@]}" \
    --suite "$WORK/resolution-suite" --output "$WORK/results/1234/resolution"

"$PARTB_PYTHON" "$BENCH/training/count/run.py" "${common[@]}" \
    --suite "$BENCH/inputs/count/suite" --output "$WORK/results/1234/count"
```

For resolution, Low, Medium and High use 94, 186 and 129 measured updates to cover all 375 input samples in each workload. For image count, each workload uses 48 measured updates. Each of its 12 samples appears 16 times. The runners verify the sample sequence on every rank.

## Repeat both axes with seeds 1235 and 1236

Run one command per seed on 8 A800 GPUs. Within each seed, the resolution and image-count runs share the same devices. The repeat driver checks the original training settings, sets the Megatron model seed for each implementation, and records a fingerprint of sampled initial parameters before timing.

```bash
(
set -e
for seed in 1235 1236; do
    "$PARTB_PYTHON" "$BENCH/training/repeat.py" "${common[@]}" \
        --seed "$seed" \
        --base-b "$BENCH/training/resolution" --base-c "$BENCH/training/count" \
        --b-suite "$WORK/resolution-suite" --c-suite "$BENCH/inputs/count/suite" \
        --output "$WORK/results/$seed"
done
)
```

A completed axis writes `full_verified.json` with nine rows and a CSV with the same metrics. The repeat driver also writes a combined `comparison.csv` for the two axes. Existing completed cells can be verified and reused on their original allocation. An interrupted, incomplete cell requires a fresh output directory. Retain the private allocation-check file with working outputs to resume a run. The [release results](../results/) contain the curated measurements for sharing.
