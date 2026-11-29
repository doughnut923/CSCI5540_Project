"""Repeat the pinned B and C benchmarking protocols with one new Megatron seed."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


BASE_HASHES = {
    "resolution": {
        "run.py": "92051f24e3eb7592fcdec9c00109c79790359f9b4845f18eedf08c711368e214",
        "partb_clock.py": "92b28f54678f8dfa39a801a0129d5f02e2ce86b122801d11ff7c2d552b1b2df3",
    },
    "count": {
        "run.py": "e6d1e13fd8101a9c210c9f8da6e01bccdf17a32325c62dd1f739fb8a45b34880",
        "partb_clock.py": "f601a2a34ed63e5e901ae585b246c735d9a8a031e6a40629cbbb777c5923c998",
    },
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one pinned source anchor: {old}")
    return source.replace(old, new)


def set_megatron_seed(bridge, method, seed):
    # Optimus calls pp2_equivalence.mcore_argv through optimus_config.model_arguments.
    name = "disagg_units.py" if method == "distrain" else "pp2_equivalence.py"
    path = bridge / name
    source = replace_once(path.read_text(), '"--seed", "1234"', f'"--seed", "{seed}"')
    path.write_text(source)


def record_model(model, rank, folder):
    import torch
    from megatron.training import get_args
    evidence = hashlib.sha256()
    matrices = 0
    for name, p in model.named_parameters():
        if p.ndim < 2 or not p.requires_grad:
            continue
        # Only small slices cross devices. This runs before any measured step.
        sample = p.detach().reshape(-1)[:64].float().cpu().contiguous().numpy()
        evidence.update(name.encode() + b"\0" + str(tuple(p.shape)).encode() + b"\0")
        evidence.update(sample.tobytes())
        matrices += 1
        if matrices == 12:
            break
    if matrices == 0:
        raise ValueError(f"Rank {rank} has no trainable matrices")
    record = dict(rank=rank, effective_seed=int(get_args().seed), torch_initial_seed=torch.initial_seed(),
                  sampled_matrices=matrices, initial_weight_sample_sha256=evidence.hexdigest())
    (folder / f"model-rank{rank}.json").write_text(json.dumps(record) + "\n")


def verify_model(folder, seed):
    hashes = []
    for rank in range(8):
        rec = json.loads((folder / f"model-rank{rank}.json").read_text())
        digest = rec["initial_weight_sample_sha256"]
        if (rec["rank"] != rank or rec["effective_seed"] != seed
                or rec["sampled_matrices"] < 1 or len(bytes.fromhex(digest)) != 32):
            raise ValueError(f"Rank {rank} did not produce the requested initialized model")
        hashes.append(digest)
    return hashlib.sha256(json.dumps(hashes).encode()).hexdigest()


def stage(base, dest, axis, seed):
    if seed not in (1235, 1236):
        raise ValueError("This extension uses model seeds 1235 and 1236")
    for name, expected in BASE_HASHES[axis].items():
        if file_hash(base / name) != expected:
            raise ValueError(f"{axis}: wrong base version of {name}")
    dest.mkdir()
    shared_check = Path(__file__).resolve().parent / "allocation.py"
    shutil.copyfile(shared_check, dest.parent / "allocation.py")
    shutil.copyfile(Path(__file__).resolve(), dest / "repeat_protocol.py")
    run = (base / "run.py").read_text()
    run = replace_once(run, "import argparse\n", "import argparse\nimport repeat_protocol\n")
    run = replace_once(run, '    codepath.write_text(code)\n', f'''    codepath.write_text(code)
    repeat_protocol.set_megatron_seed(output, method, {seed})
    shutil.copyfile(HERE / "repeat_protocol.py", output / "repeat_protocol.py")
''')
    run = replace_once(run, "    all_ranks = [jsonlines", f"""    repeat_protocol.verify_model(folder, {seed})
    all_ranks = [jsonlines""")
    run = replace_once(run, 'fingerprint = dict(gpus=gpu,',
                       f'fingerprint = dict(gpus=gpu, repeat_seed={seed}, repeat_protocol_sha256=sha(HERE / "repeat_protocol.py"),')
    if axis == "count":
        run = replace_once(run, 'MODEL_SEED = 1234', f'MODEL_SEED = {seed}')
    (dest / "run.py").write_text(run)
    clock = (base / "partb_clock.py").read_text()
    anchor = '    target = Path(os.environ["PARTB_EVIDENCE"]) / f"layers-rank{device_rank}.json"'
    clock = replace_once(clock, anchor, anchor +
                         '\n    from repeat_protocol import record_model\n    record_model(model, device_rank, target.parent)')
    (dest / "partb_clock.py").write_text(clock)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def combined_rows(result, axis, seed):
    rows = json.loads((result / "full_verified.json").read_text())
    expected = {(m, level) for m in ("bigmac", "optimus", "distrain") for level in ("low", "medium", "high")}
    orders = {}
    starts = {}
    combined = []
    for record in rows:
        row = dict(record)
        level = row.pop("resolution_variance") if axis == "resolution" else row["level"]
        method = row["method"]
        expected.remove((method, level))
        n = {"low":94, "medium":186, "high":129}[level] if axis == "resolution" else 48
        if row["steps"] != n or row["sample_visits"] != n * 4 or row["unique_samples"] != (375 if axis == "resolution" else 12):
            raise ValueError(f"Incorrect benchmark workload: {axis}/{method}/{level}")
        folder = result / "full" / level / method
        params = verify_model(folder, seed)
        if starts.setdefault(method, params) != params:
            raise ValueError(f"{method}: initial weight fingerprint changed between conditions")
        with (folder / "rank0.jsonl").open() as f:
            updates = [json.loads(line) for line in f if line.strip()][1:]
        order = hashlib.sha256(json.dumps([u["sample_ids"] for u in updates]).encode()).hexdigest()
        if (order != row.get("visit_order_sha256", order) or orders.setdefault(level, order) != order):
            raise ValueError(f"{axis}/{level}: methods disagreed on sample order")
        combined.append(dict(axis=axis, level=level, method=method, seed=seed, **{
            k:v for k,v in row.items() if k not in ("axis","level","method","seed","visit_order_sha256")
        }, visit_order_sha256=order, initial_parameter_sha256=params))
    if expected:
        raise ValueError(f"Missing cells: {expected}")
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(1235, 1236), required=True)
    for name in ("base-b", "base-c", "b-suite", "c-suite", "sources", "images-root", "model", "bigmac", "output"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (out / ".repeat_lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="paired-repeat-") as work:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        specs = (("resolution", args.base_b, args.b_suite), ("count", args.base_c, args.c_suite))
        adapters = {}
        for axis, base, _ in specs:
            adapters[axis] = Path(work) / axis
            stage(base, adapters[axis], axis, args.seed)
        records = []
        for axis, _, suite in specs:
            result = out / axis
            subprocess.run([sys.executable, str(adapters[axis] / "run.py"), "--sources", str(args.sources),
                            "--suite", str(suite), "--images-root", str(args.images_root), "--model", str(args.model),
                            "--bigmac", str(args.bigmac), "--output", str(result), "--phase", "auto"], check=True,
                           env={**os.environ, "BENCHMARK_ALLOCATION_SCOPE": str(out)})
            meta = json.loads((result / "experiment.json").read_text())
            if meta["repeat_seed"] != args.seed:
                raise ValueError("Axes used different model seeds")
            records.extend(combined_rows(result, axis, args.seed))
            write_json(out / "verified_progress.json", records)
        write_json(out / "full_verified.json", records)
        tmp = out / "comparison.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(out / "comparison.csv")


if __name__ == "__main__":
    main()
