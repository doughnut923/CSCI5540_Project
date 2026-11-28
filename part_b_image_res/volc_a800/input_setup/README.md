# Reproduce the Part B inputs

The three methods use the same ordered two-image samples within each of Low, Medium and High. The public BigMac checkout contains the original resolution schedules and suite builder. This directory supplies the missing PNG reconstruction step and the hashes from the A800 experiment.

## Recreate the 750 PNGs

Set `TASK_ROOT` to the absolute path of your local experiment directory and `SETUP` to the absolute path of this input_setup directory. Stage the team's BigMac checkout in `$TASK_ROOT/sources/bigmac` at commit `87d14c5f9ea67431addef920d083ac4485fd36e8` from [the group repository](https://github.com/doughnut923/CSCI5540_Project/tree/87d14c5f9ea67431addef920d083ac4485fd36e8). Use a Python environment with Pillow 11.3.0 and pyarrow 18.1.0.

```bash
REPO="$TASK_ROOT/sources/bigmac"
SHARD="$TASK_ROOT/train-00000-of-00014.parquet"
REV=f004a913f9170e5ff39e63f6172ee3ae918197c9
curl --fail --location --output "$SHARD" \
  "https://huggingface.co/datasets/mrm8488/ImageNet1K-val/resolve/$REV/data/train-00000-of-00014.parquet"
python "$SETUP/rebuild_images.py" "$SHARD" "$REPO"
```

The reconstruction checks the entire shard before reading it. In original row order it takes the first 250 eligible images at each of 128, 256 and 384 pixels, center-crops each image, converts the crop to RGB and encodes it as PNG. The last selected row is 594, counting from zero. The same original photo can supply crops at multiple sizes. Each PNG must match its stored SHA-256 digest. Existing files are checked before reuse. The reference Pillow build reports zlib-ng 1.3.1.zlib-ng and libjpeg-turbo 3.1.1. If a different encoder build gives a different digest, use matching codec builds or copy the verified files from the experiment.

## Build and verify the three suites

The original team's builder pairs consecutive records from its checked-in Low, Medium and High schedules. It records image paths relative to the BigMac checkout and audits every pair with the Qwen processor. Use absolute paths for `TASK_ROOT`, `SETUP` and `REPO`. The output directory `$TASK_ROOT/suite` must be new. The reference environment used Transformers 4.49.0, PyTorch 2.6.0, torchvision 0.21.0 and Pillow 11.3.0. Only processor files are needed for this step.

```bash
MODEL_DIR="$TASK_ROOT/partb-processor"
mkdir -p "$MODEL_DIR"
REV=895c3a49bc3fa70a340399125c650a463535e71c
for item in chat_template.json config.json merges.txt preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json; do
  curl --fail --location --output "$MODEL_DIR/$item" \
    "https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/resolve/$REV/$item" || exit 1
done
python "$REPO/track_b_cluster/scripts/build_part_b_suite.py" \
  --output-dir "$TASK_ROOT/suite" --model-dir "$MODEL_DIR" --images-per-sample 2
(cd "$REPO" && sha256sum -c "$SETUP/images.sha256" --quiet)
(cd "$TASK_ROOT/suite" && sha256sum -c "$SETUP/suite.sha256")
```

On macOS, use `shasum -a 256 -c` in place of `sha256sum -c` and omit `--quiet`. The checks cover all 750 PNGs, the three manifests, their three processor audits and the suite index. Each manifest contains 375 sample pairs. Across the unique samples, the audited mean visual tokens per pair are 162, 163 and 164 for Low, Medium and High respectively. The measured bucket schedule can repeat samples, so these means describe the input data.
