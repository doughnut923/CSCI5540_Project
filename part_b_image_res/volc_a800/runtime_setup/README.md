# Part B runtime

This recipe reconstructs the runtime for the single-node, eight-A800 comparison. Use the group runner for the full model with seed 1234. It reads configuration, tokenizer and image-processor files from the Qwen/Qwen2-VL-2B-Instruct snapshot at revision `895c3a49bc3fa70a340399125c650a463535e71c`. It initializes training weights from the seed.

The development image used Python 3.12, PyTorch 2.10.0+cu128, Transformer Engine 2.16.0, Apex, qwen-vl-utils 0.0.14 and FlashAttention 2.8.3. The CPU check exercises the actual model and executor imports, the group’s Qwen2VLTokenizer, and the visual position indices for a two-image sample. The two-step accelerator run separately checks the eight-rank execution. The original group setup used NGC 25.03 with a different PyTorch and Transformer Engine pair.

Run on Linux with Bash, curl, Git, tar, sha256sum, a matching base Python and access to the model snapshot. Use `PARTB_PYTHON` to select the image Python. If using a package mirror, set `PIP_INDEX_URL`. The script installs Python packages only in the new runtime.

```bash
PARTB_PYTHON=/usr/local/bin/python bash build.sh /path/to/new/runtime /path/to/qwen-snapshot
source /path/to/new/runtime/runtime_env.sh
```

All three methods use the same patched Qwen2-VL provider and underlying libraries. The build script verifies SHA-256 for each upstream archive. The original two compatibility patches are copied from the course group's `bigmac-fused-bc` revision `87d14c5f9ea67431addef920d083ac4485fd36e8`. The extra `full-vision-and-manifest.patch` clears the language pipeline's first/last stage layer counts on the whole vision encoder and loads the optional Energon data helper only when its separate training dataset API is called. The text and vision attention modules accept the pinned Megatron-Core caller’s renamed `inference_context` keyword. All timed runs use the common image manifests. The benchmark adapter selects Optimus’s multimodal tokenizer for the BigMac and DistTrain bridges as well. The group’s text-only tokenizer setting in those two branches lacks the image token ID required by the shared position-index routine. The smoke runner should validate all 32 vision layers.

The BigMac row uses the group's fused LLMPPExecutor. The separate nested vision-executor path requires dedicated encoder hooks that this model bridge does not implement.

The benchmark uses independent point-to-point requests in both Megatron-backed schedulers (`batch_p2p_comm=False`) and initializes each nontrivial pipeline group before timing. On this cloud image the coalesced request path stalled at the first bidirectional BigMac exchange with eight stages and four microbatches. Optimus uses its own point-to-point transport. Opt-in `PARTB_SMOKE_DEBUG=1` writes a periodically sampled Python stack per worker for the two-step smoke only.
