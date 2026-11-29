"""Exercise the imports and schedule registration without allocating a GPU."""
from importlib.metadata import version
from inspect import signature
import os
from pathlib import Path

import torch
import transformer_engine.pytorch
from megatron.training.initialize import initialize_megatron
from megatron.core.pipeline_parallel import schedules
from qwen2_vl.pretrain_qwen import get_ltor_masks_and_position_ids, model_provider
from pp_executor.llm_pp_executor import LLMPPExecutor
from pp_executor.mcore_patch import install
from transformers import AutoProcessor

for package in ("torch", "transformer-engine", "transformers", "tokenizers", "qwen-vl-utils"):
    print(package, version(package))
root = Path(os.environ["PARTB_RUNTIME"]).resolve()
assert Path(schedules.__file__).resolve().is_relative_to(root / "mcore")
assert (root / "BigMac/third_party/Pai-Megatron-Patch").resolve() == root / "pmp"
assert (root / "pmp/backends/megatron/Megatron-LM-250624").resolve() == root / "mcore"
from megatron_patch.model.qwen2_vl import attention, attention_vision
for module in (attention, attention_vision):
    signature(module.Attention.forward).bind(None, None, attention_mask=None, inference_context=None,
                                             packed_seq_params=None, sequence_len_offset=None)
install()
assert schedules.get_forward_backward_func._pp_executor_patched
processor = AutoProcessor.from_pretrained(os.environ["MODEL_DIR"], local_files_only=True)
assert type(processor).__name__ == "Qwen2VLProcessor"
print("Loaded the distributed Qwen model provider, BigMac executor and Qwen2VLProcessor.")

# Recreate the actual rank-local tokenizer and two-image position-ID call on CPU.
# The default text-only wrapper fails here even when AutoProcessor imports.
from types import SimpleNamespace
from unittest.mock import patch
from megatron_patch.tokenizer import build_tokenizer, get_tokenizer
from qwen2_vl import pretrain_qwen

args = SimpleNamespace(rank=0, load=os.environ["MODEL_DIR"], extra_vocab_size=293,
                       padded_vocab_size=0, patch_tokenizer_type="Qwen2VLTokenizer",
                       spatial_merge_size=2)
build_tokenizer(args)
tokenizer = get_tokenizer()
ids = [tokenizer.vision_start_token_id, tokenizer.image_token_id, tokenizer.vision_end_token_id]
assert ids == processor.tokenizer.convert_tokens_to_ids(["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"])
assert tokenizer.video_token_id == processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
inputs = torch.tensor([ids + ids + [tokenizer.eos_token_id]])
image_grids = torch.tensor([[1, 2, 2], [1, 2, 2]])
with patch.object(pretrain_qwen, "get_args", return_value=args):
    _, mask, positions = get_ltor_masks_and_position_ids(
        inputs, image_grids, torch.empty(0, 3, dtype=torch.long), inputs.clone(), 0, -100)
assert mask.shape == inputs.shape and positions.shape == (3, 1, inputs.shape[1])
print("Two-image position IDs:", positions.shape, "image token:", tokenizer.image_token_id)
