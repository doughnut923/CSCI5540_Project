# Benchmark inputs

The resolution suite (B) uses 375 pairs of images at each level. The image-count suite (C) uses 12 samples per level drawn from eight source photos, with 576 visual tokens per sample. All methods read the same manifests in each condition.

Start in the repository root on Linux, in a Bash shell with Git, curl, GNU `sha256sum` and Python 3.12 with venv support. The commands share shell variables. They use a new directory under your home directory by default. Set `WORK` to another absolute path if needed.

```bash
BENCH="$PWD/benchmarks/a800"
WORK="${WORK:-$HOME/csci5540-runs}"
mkdir -p "$WORK/sources"
SOURCE="$WORK/sources/bigmac"
if [ ! -d "$SOURCE" ]; then
  git clone https://github.com/doughnut923/CSCI5540_Project.git "$SOURCE"
  git -C "$SOURCE" checkout --detach 87d14c5f9ea67431addef920d083ac4485fd36e8
fi
test "$(git -C "$SOURCE" rev-parse HEAD)" = 87d14c5f9ea67431addef920d083ac4485fd36e8
```

## Install the CPU input tools

Use a dedicated environment for preprocessing. The benchmark training stack uses a different PyTorch version. The explicit interpreter path below lets both environments coexist in one shell.

```bash
python3.12 -m venv "$WORK/input-venv"
INPUT_PYTHON="$WORK/input-venv/bin/python"
"$INPUT_PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0 torchvision==0.21.0
"$INPUT_PYTHON" -m pip install --only-binary=:all: \
    Pillow==11.3.0 pyarrow==18.1.0 transformers==4.49.0
```

## Processor and tokenizer

Both suites use Qwen2-VL-2B-Instruct at revision `895c3a49bc3fa70a340399125c650a463535e71c`. The following files are sufficient for preprocessing and seeded model initialization. [Model snapshot](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/tree/895c3a49bc3fa70a340399125c650a463535e71c)

```bash
MODEL="$WORK/model"
mkdir -p "$MODEL"
REV=895c3a49bc3fa70a340399125c650a463535e71c
for name in chat_template.json config.json merges.txt preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json; do
  curl --fail --location --output "$MODEL/$name" \
    "https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/resolve/$REV/$name" || exit 1
done
```

## B. Rebuild the resolution suite

Use Pillow 11.3.0 and PyArrow 18.1.0 for the reconstruction. The script verifies the original Parquet shard and each output PNG by SHA-256. PNG output depends on the Pillow codecs. The reference build used libjpeg-turbo 3.1.1 and zlib-ng 1.3.1. [Dataset snapshot](https://huggingface.co/datasets/mrm8488/ImageNet1K-val/tree/f004a913f9170e5ff39e63f6172ee3ae918197c9)

```bash
SHARD="$WORK/train-00000-of-00014.parquet"
REV=f004a913f9170e5ff39e63f6172ee3ae918197c9
curl --fail --location --output "$SHARD" \
  "https://huggingface.co/datasets/mrm8488/ImageNet1K-val/resolve/$REV/data/train-00000-of-00014.parquet"
"$INPUT_PYTHON" "$BENCH/inputs/resolution/rebuild_images.py" "$SHARD" "$SOURCE"
(cd "$SOURCE" && sha256sum --quiet -c "$BENCH/inputs/resolution/images.sha256")
```

The reconstruction selects the first 250 eligible source images for each square crop size (128, 256 and 384 pixels). The pinned builder then uses the group's checked-in resolution schedules to pair consecutive records. Use a fresh output directory for the suite. The recorded input audits used Transformers 4.49.0, PyTorch 2.6.0, torchvision 0.21.0 and Pillow 11.3.0.

```bash
"$INPUT_PYTHON" "$SOURCE/track_b_cluster/scripts/build_part_b_suite.py" \
  --output-dir "$WORK/resolution-suite" --model-dir "$MODEL" --images-per-sample 2
(cd "$WORK/resolution-suite" && sha256sum -c "$BENCH/inputs/resolution/suite.sha256")
```

The seven digests cover the suite index, three sample manifests and three processor audits. Use `$WORK/resolution-suite` as the resolution suite and `$SOURCE` as the image root for training.

## C. Verify the image-count suite

The [checked-in C suite](count/suite/suite.json) records the image selection, processor bounds and target text for each sample. The source JPEGs live in the pinned team checkout under `part_c_image_count/real_photo_pilot/photos`. The audit reads the actual photos, checks their hashes in the shared loader, and verifies each processed sample against the published records.

```bash
"$INPUT_PYTHON" "$BENCH/inputs/count/audit.py" --suite "$BENCH/inputs/count/suite" \
  --sources "$SOURCE" --model "$MODEL"
```

Each of the 36 samples must have 576 visual tokens and six supervised tokens. Total sequence lengths range from 607 tokens for one image to 621 for eight. Use `$BENCH/inputs/count/suite` as the count suite and the same `$SOURCE` as the image root.
