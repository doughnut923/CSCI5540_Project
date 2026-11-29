#!/usr/bin/env bash
# Source from the built runtime directory.
export PARTB_RUNTIME
PARTB_RUNTIME=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MODEL_DIR="$PARTB_RUNTIME/model"
export QWEN2VL_HF_DIR="$MODEL_DIR"
export PYTHONPATH="$PARTB_RUNTIME/mcore:$PARTB_RUNTIME/pmp/examples:$PARTB_RUNTIME/pmp/examples/qwen2_vl:$PARTB_RUNTIME/pmp:$PARTB_RUNTIME/BigMac:$PARTB_RUNTIME/deps${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PARTB_RUNTIME/cache/torch_extensions"
export MPLCONFIGDIR="$PARTB_RUNTIME/cache/matplotlib"
