# Training runtime

All comparison methods use the same patched Qwen2-VL model and Megatron libraries. Hardware for the experiment was 8 A800 GPUs. Model weights are initialized from the model seed. The Qwen snapshot provides the configuration, tokenizer and image processor.

## Prepare a Linux training environment

Set `BENCH`, `WORK` and `MODEL` in the same Bash shell as the [input preparation](../inputs/README.md). The recorded training stack used Python 3.12, PyTorch 2.10.0+cu128, Transformer Engine 2.16.0, FlashAttention 2.8.3, NVIDIA Apex and qwen-vl-utils 0.0.14. An existing environment with these components can proceed to the import check below.

For a fresh build, start on Linux x86-64 with a CUDA 12.8-compatible driver, the CUDA 12.8 development toolkit (`nvcc`), cuDNN 9.3 or later with headers, a compatible C++ compiler, Make and Git. The following recipe uses published packages and builds the PyTorch extensions locally. The experiment records omit the Apex revision, so the recipe selects the public 25.09 tag for repeatable builds. [PyTorch CUDA packages](https://pytorch.org/get-started/previous-versions/#v2100), [Transformer Engine 2.16 installation](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.16/user-guide/installation.html), [FlashAttention 2.8.3 installation](https://github.com/Dao-AILab/flash-attention/tree/v2.8.3#installation-and-features), [Apex 25.09 build options](https://github.com/NVIDIA/apex/blob/25.09/setup.py).

```bash
python3.12 -m venv "$WORK/training-venv"
source "$WORK/training-venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install 'setuptools<80' wheel packaging ninja cmake pybind11 psutil
python -m pip install torch==2.10.0 torchvision==0.25.0 \
    --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'numpy<2' Pillow==11.3.0 transformers==4.49.0 \
    qwen-vl-utils==0.0.14 einops matplotlib sentencepiece tensorstore pyyaml
export MAX_JOBS=4
python -m pip install --no-build-isolation 'transformer_engine[pytorch]==2.16.0'
python -m pip install --no-build-isolation flash-attn==2.8.3
git clone --branch 25.09 --depth 1 https://github.com/NVIDIA/apex.git "$WORK/sources/apex"
APEX_CPP_EXT=1 APEX_CUDA_EXT=1 python -m pip install --no-build-isolation "$WORK/sources/apex"
```

## Build and check

With the training environment active, verify that Python can load the GPU extensions and build the benchmark in a fresh runtime directory.

```bash
export PARTB_PYTHON="$(command -v python)"
"$PARTB_PYTHON" - <<'PYTHON'
import sys
import torch
import transformer_engine.pytorch, apex_C, amp_C, flash_attn, qwen_vl_utils

print(sys.version.split()[0], torch.__version__, torch.version.cuda)
PYTHON
bash "$BENCH/runtime/build.sh" "$WORK/runtime" "$MODEL"
source "$WORK/runtime/runtime_env.sh"
```

The build checks three pinned source archives by SHA-256, applies the compatibility patches, and installs the listed Python packages inside the runtime directory. Set `PARTB_PYTHON` to choose the Python interpreter. Its import check exercises the shared model provider, fused pipeline executor, multimodal tokenizer and two-image position indices. The training runners then check distributed execution with actual optimizer updates.

## Implementation details

The original two compatibility patches are from the [pinned team implementation](https://github.com/doughnut923/CSCI5540_Project/tree/87d14c5f9ea67431addef920d083ac4485fd36e8). The additional patches preserve the complete vision encoder when the language layers are unevenly split across stages, make the optional Energon data loader conditional, and adapt the attention interface to the pinned Megatron-Core version. All three methods use the same multimodal tokenizer.

The BigMac arm measures the team's fused language pipeline executor. The separate nested vision executor requires hooks outside this model bridge. The two Megatron-backed schedules use individual point-to-point requests and initialize their pipeline groups before timing. The Optimus-inspired implementation provides its own transport.
