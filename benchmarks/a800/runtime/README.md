# Training runtime

All comparison methods use the same patched Qwen2-VL model and Megatron libraries. Hardware for the experiment was 8 A800 GPUs. Model weights are initialized from the model seed. The Qwen snapshot provides the configuration, tokenizer and image processor.

## Build and check

Start from a Linux environment with Bash, Git, curl, tar, sha256sum, Python 3.12, PyTorch 2.10.0+cu128, Transformer Engine 2.16.0, Apex, qwen-vl-utils 0.0.14 and FlashAttention 2.8.3. Initialize `BENCH`, `WORK` and `MODEL` as described in the [input preparation instructions](../inputs/README.md). Use a fresh output directory.

```bash
bash "$BENCH/runtime/build.sh" "$WORK/runtime" "$MODEL"
source "$WORK/runtime/runtime_env.sh"
```

The build checks three pinned source archives by SHA-256, applies the compatibility patches, and installs the listed Python packages inside the runtime directory. Set `PARTB_PYTHON` to choose the Python interpreter. Its import check exercises the shared model provider, fused pipeline executor, multimodal tokenizer and two-image position indices. The training runners then check distributed execution with actual optimizer updates.

## Implementation details

The original two compatibility patches are from the [pinned team implementation](https://github.com/doughnut923/CSCI5540_Project/tree/87d14c5f9ea67431addef920d083ac4485fd36e8). The additional patches preserve the complete vision encoder when the language layers are unevenly split across stages, make the optional Energon data loader conditional, and adapt the attention interface to the pinned Megatron-Core version. All three methods use the same multimodal tokenizer.

The BigMac arm measures the team's fused language pipeline executor. The separate nested vision executor requires hooks outside this model bridge. The two Megatron-backed schedules use individual point-to-point requests and initialize their pipeline groups before timing. The Optimus-inspired implementation provides its own transport.
