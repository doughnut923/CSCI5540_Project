#!/usr/bin/env bash
# Build only in a new directory. Use an existing Qwen snapshot for the processor.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 <new-runtime-dir> <Qwen2-VL-2B-Instruct-snapshot>" >&2
    exit 2
fi
if [[ -e $1 ]]; then
    echo "Choose a new directory to keep the existing runtime intact." >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
model=$(cd "$2" && pwd)
for f in config.json preprocessor_config.json tokenizer.json tokenizer_config.json; do
    test -s "$model/$f" || { echo "Missing model file: $f" >&2; exit 2; }
done
mkdir -p "$1"
runtime=$(cd "$1" && pwd)
mkdir -p "$runtime"/{archives,deps,cache}
python_bin=${PARTB_PYTHON:-python3}

stage() {
    local repo=$1 commit=$2 destination=$3 digest=$4
    local archive="$runtime/archives/$destination.tar.gz"
    curl --fail --location --retry 3 --output "$archive" "https://codeload.github.com/$repo/tar.gz/$commit"
    printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -
    mkdir "$runtime/$destination"
    tar -xzf "$archive" -C "$runtime/$destination" --strip-components=1
}
stage Dots-Infra/BigMac 2fa6da2fd3979448e89a56e734cbc3c490990d81 BigMac 5cd8c0d0569ceed379b44a7d4375aad5a3acfca78b9a7515a3359c972dd0878d
stage Dots-Infra/BigMac-Pai-Megatron-Patch 3413f297e9666aa75c681bb588a7a61d92a33e5b pmp 086296c8726dd05c5f95720b352644a163d650e0be4d2ca4d13743a82020e85d
stage Dots-Infra/BigMac-Megatron-Core 2220aa0d4a63dd6bb221d438152f05c2dd7e9a9e mcore a0cd207455a8abf8cd16546562e79f3a058458794c212c0932ffd1e9c56a56b9
git -C "$runtime/pmp" apply "$here/pai-megatron-patch-mcore017.patch"
git -C "$runtime/mcore" apply "$here/bigmac-mcore-250624-te2.patch"
git -C "$runtime/pmp" apply "$here/full-vision-and-manifest.patch"
git -C "$runtime/pmp" apply "$here/qwen-attention-context.patch"
rmdir "$runtime/BigMac/third_party/Pai-Megatron-Patch" "$runtime/pmp/backends/megatron/Megatron-LM-250624"
ln -s ../../pmp "$runtime/BigMac/third_party/Pai-Megatron-Patch"
ln -s ../../../mcore "$runtime/pmp/backends/megatron/Megatron-LM-250624"

"$python_bin" -m pip install --no-deps --only-binary=:all: --target "$runtime/deps" \
    transformers==4.49.0 tokenizers==0.21.4 huggingface-hub==0.30.2 webdataset==1.0.2 braceexpand==0.1.7
ln -s "$model" "$runtime/model"
cp "$here/runtime_env.sh" "$runtime/runtime_env.sh"
. "$runtime/runtime_env.sh"
CUDA_VISIBLE_DEVICES="" "$python_bin" "$here/verify.py" | tee "$runtime/cpu-check.log"
