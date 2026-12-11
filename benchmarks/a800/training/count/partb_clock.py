"""Single-host wall clock for all eight ranks including split DistTrain groups."""
from datetime import timedelta
import faulthandler
import json
import os
from pathlib import Path
import time

import torch
from torch.distributed import FileStore

_store = None
_debug_file = None
_evidence = Path(os.environ.get("PARTB_EVIDENCE", "."))
if os.environ.get("PARTB_SMOKE_DEBUG") == "1" and "smoke" in _evidence.parts:
    _physical_rank = int(os.environ["RANK"]) + int(os.environ.get("PARTB_RANK_OFFSET", 0))
    _debug_file = (_evidence / f"diagnostic-rank{_physical_rank}.log").open("a", buffering=1)
    faulthandler.dump_traceback_later(75, repeat=True, file=_debug_file)


def _stage(name):
    if _debug_file is not None:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name}", file=_debug_file, flush=True)


_stage("rank imported its timing module")


def begin(step):
    global _store
    _stage(f"step {step}: entered timing barrier")
    if _store is None:
        _store = FileStore(os.environ["PARTB_RENDEZVOUS"], -1)
        _store.set_timeout(timedelta(minutes=30))
    rank = int(os.environ["RANK"]) + int(os.environ.get("PARTB_RANK_OFFSET", 0))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    key = "step-%d/" % step
    _store.set(key + str(rank), b"1")
    if rank == 0:
        _store.wait([key + str(i) for i in range(8)])
        _store.set(key + "start", str(time.monotonic_ns()).encode())
    started = int(_store.get(key + "start"))
    _stage(f"step {step}: passed timing barrier, starting model work")
    return rank, started


def finish(stamp, step, data, updates, stats):
    _stage(f"step {step}: model and optimizer returned, synchronizing GPU")
    torch.cuda.synchronize()
    stopped = time.monotonic_ns()
    rank, started = stamp
    metrics = {
        "rank": rank, "step": step, "start_ns": started, "end_ns": stopped,
        "updates": updates, "grad_norm": stats["grad_norm"], "lr": stats["lr"],
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "sample_ids": [item["sample_id"] for item in data],
        "inputs": [item["input_observation"] for item in data],
    }
    path = Path(os.environ["PARTB_EVIDENCE"]) / ("rank%d.jsonl" % rank)
    with path.open("a") as out:
        out.write(json.dumps(metrics, allow_nan=False) + "\n")


def validate_model(model, rank, split, vision_layers):
    """Check actual modules before timing. DistTrain's standalone tower has no decoder."""
    # Use MCore's independently posted, rank-ordered point-to-point backend.
    # The coalesced bidirectional variant stalls on the eight-stage BigMac schedule.
    from megatron.core.parallel_state import get_pipeline_model_parallel_group
    from megatron.core.utils import get_model_config
    get_model_config(model).batch_p2p_comm = False
    group = get_pipeline_model_parallel_group()
    size = torch.distributed.get_world_size(group)
    if size > 1:
        token = torch.ones(1, device=torch.device("cuda", torch.cuda.current_device()),
                           dtype=torch.int32)
        _stage("initializing the pipeline process group")
        torch.distributed.all_reduce(token, group=group)
        if token.item() != size:
            raise RuntimeError("Pipeline group initialization returned an unexpected rank count")
        _stage("pipeline process group ready")
    _stage("constructed local model, checking layers")
    language = getattr(model, "language_model", None)
    tower = getattr(model, "vision_model", None)
    decoder_ids = [x.layer_number for x in language.decoder.layers] if language is not None else []
    vision_ids = [x.layer_number for x in tower.decoder.layers] if tower is not None else []
    first = 1 + sum(split[:rank])
    expected_decoder = list(range(first, first + split[rank]))
    if decoder_ids != expected_decoder or vision_ids != list(range(1, 1 + vision_layers)):
        raise RuntimeError(f"Unexpected module layout on rank {rank}: decoder={decoder_ids}, vision={vision_ids}")
    device_rank = int(os.environ["RANK"]) + int(os.environ.get("PARTB_RANK_OFFSET", 0))
    target = Path(os.environ["PARTB_EVIDENCE"]) / f"layers-rank{device_rank}.json"
    from megatron.training import get_args
    target.write_text(json.dumps({"decoder": decoder_ids, "vision": vision_ids, "model_seed": get_args().seed}) + "\n")
