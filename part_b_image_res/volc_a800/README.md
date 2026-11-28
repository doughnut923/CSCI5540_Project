# Part B resolution experiment on eight A800s

[Benchmark results and timings](Results.md)

The adapter starts all three team implementations directly with torchrun in one Linux training container. Each method trains on the same eight physical A800s, from the same model configuration, with 28 language layers, 32 vision layers, BF16, seed 1234, four one-sample microbatches per step, and GPU-resident AdamW. The timer includes the training forward pass, gradients, communications and the parameter update. It excludes image preprocessing, the Optimus shape-calibration pass and its plan generation, as well as post-step diagnostics. The eight processes share one monotonic start time after all inputs are ready. The slowest synchronized GPU determines when a step completes.

| Method | Team revision | GPU layout |
| --- | --- | --- |
| Fused BigMac | 87d14c5 | Language stages 2/4/4/4/4/4/4/2 with the vision encoder on stage 0 |
| DistTrain | 7f7aee2 | One encoder GPU and seven language GPUs with four layers each |
| Optimus-inspired PP | 69f84ff | Language stages 2/4/4/4/4/4/4/2, replicated encoders with round-robin assignment |

The BigMac runner exercises the fused PP executor. Its source lists the nested vision executor as unmeasured. The team implementations differ in encoder placement, gradient handling, clipping scope, and layout-dependent initialization. The comparison describes these implementations and training configurations.

## Run

Stage each team's pinned checkout under `sources/{bigmac,distrain,optimus}`. The runner checks the source files against the recorded revisions, copies each bridge into a temporary directory and installs identical timing and sample-evidence hooks. Supply the team's prebuilt Part B suite with processor audits, the corresponding source image tree, local Qwen processor/configuration files, and the compatible BigMac/Pai-Megatron-Patch/Megatron runtime. The runtime needs NVIDIA Transformer Engine and the cloud fixes for the school provider, including isolating the full 32-layer vision configuration from the uneven decoder split. The image-data root must contain `part_b_image_res/image_sets`.

```bash
python part_b_image_res/volc_a800/run.py --phase auto \
    --sources "$TASK_ROOT/sources" --suite "$TASK_ROOT/suite" \
    --images-root "$TASK_ROOT/sources/bigmac" --model "$MODEL_DIR" \
    --bigmac "$TASK_ROOT/runtime/BigMac" --output "$TASK_ROOT/results"
```

The auto phase runs one warm-up update and two timed Low updates with each method. All three must pass before the full Low, Medium and High sweeps start. Each formal run has one warm-up followed by 94, 186 or 129 measured updates. The runner checks each rank's actual sample IDs and optimizer-update count against the shared plan, model layout, finite losses and gradient norms, and all 375 unique samples per formal distribution. It supports rerunning on the same allocation when completed evidence is present. It does not silently overwrite incomplete evidence. Retain the original attempt before retrying in a fresh output directory.

`part_b_comparison.csv` reports measured mean and median step time, sample throughput and the largest per-GPU training allocation. The native length-bucket schedule repeats samples in smaller buckets to reach every sample. Thus the measured workload can have a different mean visual-token count from the original 375-sample distribution. The sample-weighted step time weights each observed bucket mean by that bucket's fraction of unique input samples. It is an estimate for the original mix; the reported measured throughput uses actual timed visits. Keep both columns when comparing Low, Medium and High.

Part B keeps the image count fixed at two per sample and varies resolution. The earlier two-A800 Part C keeps the visual-token budget fixed and varies image count, under a different update regime. Use within-experiment Low-to-High trends when discussing them together.
