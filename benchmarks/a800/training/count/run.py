"""Run the image-count workloads on 8 A800 GPUs."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from allocation import verify_allocation
METHODS = {
    "bigmac": ("87d14c5f9ea67431addef920d083ac4485fd36e8", "pp2_equivalence.py",
               "a270f2a4677d101515d34b443940aed4006d0b331e64465ecbc57166149a67b7"),
    "distrain": ("7f7aee2aac02a9caf6c02724373cd8fbfd083d84", "disagg_units.py",
                 "f1cd077cf3c3e2e41985c82d766081938c764b46a11ad32efe8e48df0a24c995"),
    "optimus": ("69f84ffdb7fa33775b18743bae1f3aaa9fcd8c23", "optimus_qwen.py",
                "9a4b5f9c569f7f4705aa0c73c8d0e96c7faa12f74fad8af5157d27d3fde834b5"),
}
LEVELS = ("low", "medium", "high")
COUNT_MIXES = {"low": {1: 12}, "medium": {1: 4, 2: 4, 3: 4}, "high": {1: 3, 2: 3, 4: 3, 8: 3}}
TIMED_STEPS = 48
BATCH = 4
MODEL_SEED = 1234


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def insert(s, anchor, addition, after=False):
    check(s.count(anchor) == 1, "Pinned source anchor missing or ambiguous: " + anchor)
    return s.replace(anchor, anchor + addition if after else addition + anchor)


def instrument(bridge, output, method):
    commit, name, expected = METHODS[method]
    blobs = []
    for file in sorted(bridge.glob("*.py")):
        content = file.read_bytes()
        oid = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        blobs.append(f"{oid} {file.name}\n")
    check(hashlib.sha256("".join(blobs).encode()).hexdigest() == expected,
          f"{method}: bridge sources must match commit {commit}")
    shutil.copytree(bridge, output)
    codepath = output / name
    code = insert(codepath.read_text(), "import torch\n", "import partb_clock\n")
    if method in ("bigmac", "distrain"):
        # Match the group's Optimus multimodal tokenizer for visual position IDs.
        original = '"--patch-tokenizer-type", "Qwen2Tokenizer"'
        check(code.count(original) == 1, f"{method}: unexpected tokenizer arguments")
        code = code.replace(original, '"--patch-tokenizer-type", "Qwen2VLTokenizer"')
    if method == "bigmac":
        code = insert(code, "    model = model.to(device)\n",
                      "    partb_clock.validate_model(model, pp_rank, [2,4,4,4,4,4,4,2], 32 if pp_rank == 0 else 0)\n")
        code = insert(code, "        busy_events.clear()\n", "        clock = partb_clock.begin(step_idx)\n")
        code = insert(code, "            last_opt_stats = step_opt.step()\n",
                      "            partb_clock.finish(clock, step_idx, step_data, step_opt.steps, last_opt_stats)\n", True)
    elif method == "distrain":
        code = insert(code, "    step_opt = MainGradAdamW(model, args, warmup_steps + bench_steps)\n",
                      "    partb_clock.validate_model(model, rank, [0] if role == 'enc' else [4]*7, 32 if role == 'enc' else 0)\n")
        code = insert(code, "        # llm rank 0 publishes", "        clock = partb_clock.begin(it)\n")
        code = insert(code, "                opt_stats, t_opt = timed(_update)\n",
                      "                partb_clock.finish(clock, it, step_data, step_opt.steps, opt_stats)\n", True)
        code = insert(code, "            opt_stats, t_opt = timed(step_opt.step)\n",
                      "            partb_clock.finish(clock, it, step_data, step_opt.steps, opt_stats)\n", True)
    else:
        code = insert(code, "    transport = Transport(world, device)\n",
                      "    partb_clock.validate_model(model, rank, [2,4,4,4,4,4,4,2], 32)\n")
        # Exclude shape calibration and planning, matching upstream's steady-state scope.
        code = insert(code, "        zero_grads(model)\n        torch.cuda.reset_peak_memory_stats()",
                      "        clock = partb_clock.begin(step)\n")
        code = insert(code, "            stats = optimizer.step(global_grad_norm=norm, profiler=profiler)\n",
                      "        partb_clock.finish(clock, step, data, optimizer.steps, stats)\n", True)
    codepath.write_text(code)
    shutil.copyfile(HERE / "partb_clock.py", output / "partb_clock.py")
    return codepath


def inventory(output):
    import torch
    check(torch.cuda.device_count() == 8, "Need exactly eight visible GPUs on one node")
    props = [torch.cuda.get_device_properties(i) for i in range(8)]
    check(all("A800" in p.name for p in props), "Every visible GPU must be an A800")
    check(len({(p.name, p.total_memory) for p in props}) == 1, "Eight GPUs must match")
    ids = [str(p.uuid) for p in props]
    check(len(set(ids)) == 8, "GPU identities are not distinct")
    scope = Path(os.environ.get("BENCHMARK_ALLOCATION_SCOPE", output))
    previous = (output / "experiment.json").exists() or (scope / "resolution/experiment.json").exists()
    verify_allocation(scope, ids, existing_evidence=previous)
    return {"hardware": "8 A800 GPUs", "torch": str(torch.__version__), "cuda": torch.version.cuda}


def dataset(args):
    suite = read(args.suite / "suite.json")
    cases = {}
    file_hashes = {}
    for case in suite["cases"]:
        level = case["level"]
        check(level in LEVELS and level not in cases, "Unexpected image-count case")
        path = args.suite / case["manifest"]
        check(sha(path) == case["sha256"], "Manifest mismatch")
        samples = read(path)["samples"]
        ids = [s["sample_id"] for s in samples]
        check(len(ids) == len(set(ids)) == 12, f"{level}: require 12 unique sample IDs")
        audit = read(path.parent / "input_audit.json")
        check(audit["passed"] and len(audit["samples"]) == len(ids) and
              {s["sample_id"] for s in audit["samples"]} == set(ids), "Processor audit mismatch")
        by_id = {s["sample_id"]: s for s in audit["samples"]}
        expected_counts = Counter(len(s["images"]) for s in samples)
        check(expected_counts == Counter(COUNT_MIXES[level]), f"{level}: unexpected workload composition")
        buckets = defaultdict(list)
        for s in samples:
            sid = s["sample_id"]
            n = len(s["images"])
            row = by_id[sid]
            check(s["expected_visual_tokens"] == row["visual_tokens_total"] == 576 and
                  row["image_count"] == n and row["visual_tokens_per_image"] == [576 // n] * n and
                  0 < row["sequence_length"] <= 1024 and row["supervised_tokens"] > 0,
                  "Processor audit inconsistent with the fixed-budget workload")
            buckets[(576, n)].append(sid)
            for img in s["images"]:
                check(img["preparation"] == {"type": "part_c_padded_control", "image_count": n},
                      "Expected the original team's padded image preprocessing")
                rel = Path(img["path_relative_to_repo_root"])
                check(not rel.is_absolute() and ".." not in rel.parts, "Invalid input path")
                image = args.images_root / rel
                if image not in file_hashes:
                    file_hashes[image] = sha(image)
                check(file_hashes[image] == img["sha256"], "Image content mismatch: " + str(image))
        # Reproduce all three native ManifestBatches bucket selectors independently.
        groups = [g for _, g in sorted(buckets.items(), key=lambda item: (-len(item[1]), -item[0][0], -item[0][1]))]
        plan = []
        for step in range(1 + TIMED_STEPS):
            g = groups[step % len(groups)]
            base = (step // len(groups)) * BATCH
            plan.append([g[(base + mb) % len(g)] for mb in range(BATCH)])
        counts = Counter(sid for update in plan[1:] for sid in update)
        check(counts == Counter({sid: 16 for sid in ids}), "Unequal timed exposure to the 12 inputs")
        cases[level] = dict(manifest=str(path), hash=sha(path), plan=plan, observations=by_id,
                            tokens={sid: 576 for sid in ids})
    check(set(cases) == set(LEVELS), "Need low, medium and high image-count manifests")
    return cases


def smoke_order(value):
    order = value.split(",")
    if len(order) != len(METHODS) or set(order) != set(METHODS):
        raise argparse.ArgumentTypeError("Smoke order must include bigmac,distrain,optimus exactly once each")
    return order


def traceback_error(log, pending):
    # Match an actual exception paired with the same rank's traceback header.
    while True:
        pos = log.tell()
        line = log.readline()
        if not line.endswith(b"\n"):
            log.seek(pos)
            return None
        msg = line.decode("utf-8", errors="replace").rstrip("\r\n")
        rank = re.match(r"^(?:\[rank([0-9]+)\]:\s*)+", msg)
        key = rank.group(1) if rank else ""
        body = msg[rank.end():] if rank else msg
        if body == "Traceback (most recent call last):":
            pending.add(key)
        elif key in pending and re.match(r"^[\w.]*?(?:Error|Exception):(?: |$)", body):
            return body


def stop_processes(procs):
    # torchrun may create separate sessions for its worker ranks.
    tree = subprocess.check_output(["ps", "-eo", "pid=,ppid=,pgid="], text=True)
    relations = [tuple(map(int, line.split())) for line in tree.splitlines() if line.strip()]
    owned = {p.pid for p in procs}
    while True:
        expanded = owned | {pid for pid, parent, _ in relations if parent in owned}
        if expanded == owned:
            break
        owned = expanded
    groups = {p.pid for p in procs} | {pg for pid, _, pg in relations if pid in owned and pg in owned}

    def send(sig):
        for group in list(groups):
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                groups.discard(group)

    send(signal.SIGTERM)
    until = time.monotonic() + 10
    while groups and time.monotonic() < until:
        for p in procs:
            p.poll()
        send(0)
        if groups:
            time.sleep(0.25)
    send(signal.SIGKILL)
    for p in procs:
        p.wait()


def start_processes(specs, folder, env, timeout=0):
    procs = []
    readers = []
    deadline = time.monotonic() + timeout if timeout else None
    first_error = None
    with ExitStack() as files:
        try:
            for label, n, argv, overrides in specs:
                path = folder / (label + ".log")
                log = files.enter_context(path.open("x"))
                readers.append((files.enter_context(path.open("rb")), set(), label))
                cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                       f"--nproc-per-node={n}", *map(str, argv)]
                procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                              env={**env, **overrides}, start_new_session=True))
            while True:
                states = [p.poll() for p in procs]
                if any(s not in (None, 0) for s in states):
                    raise RuntimeError(f"{folder}: runner exited {states}; see per-method logs")
                if all(s == 0 for s in states):
                    return
                now = time.monotonic()
                if first_error is None:
                    for log, pending, label in readers:
                        error = traceback_error(log, pending)
                        if error:
                            first_error = (now, f"{label}: {error}")
                            break
                elif now - first_error[0] >= 10:
                    raise RuntimeError(f"{folder}: rank failed and did not shut down: {first_error[1]}")
                if deadline is not None and now >= deadline:
                    raise RuntimeError(f"{folder}: smoke arm exceeded {timeout} seconds")
                time.sleep(1)
        except BaseException:
            stop_processes(procs)
            raise


def train(args, paths, case, level, phase, method, steps, tempdir):
    folder = args.output / phase / level / method
    folder.mkdir(parents=True, exist_ok=False)
    pmp = args.bigmac / "third_party/Pai-Megatron-Patch"
    backend = pmp / "backends/megatron/Megatron-LM-250624"
    require = [backend / "megatron", pmp / "examples/qwen2_vl", args.bigmac / "pp_executor"]
    check(all(p.is_dir() for p in require), "Missing BigMac, PMP or patched Megatron source")
    entry = paths[method]
    tmp = Path(tempdir)
    model = str(args.model)
    env = dict(os.environ)
    # CUDA_VISIBLE_DEVICES may already be remapped to a container-specific UUID list.
    env.pop("BENCHMARK_ALLOCATION_SCOPE", None)
    devices = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if devices == [""]:
        devices = list(map(str, range(8)))
    check(len(devices) == 8, "Unexpected CUDA_VISIBLE_DEVICES")
    for key in ("PP_FIRST_LAYERS", "PP_LAST_LAYERS", "ROLE"):
        env.pop(key, None)
    lib = [args.images_root, backend, pmp / "examples", pmp / "examples/qwen2_vl", pmp, args.bigmac]
    env.update(PYTHONPATH=os.pathsep.join([*map(str, lib), env.get("PYTHONPATH", "")]),
               PROJ_ROOT=str(args.images_root), MANIFEST=case["manifest"], QWEN2VL_HF_DIR=model,
               WARMUP_STEPS="1", BENCH_STEPS=str(steps), FULL_COVERAGE="0", TRAIN_STEP="1",
               NUM_LAYERS="28", SEQ_LENGTH="1024", NUM_MICROBATCHES="4", PP_SIZE="8",
               MANIFEST_BATCHING="bucket", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
               SOURCE_COMMIT=METHODS[method][0], PLAN_ONLY="0", PARTB_RANK_OFFSET="0",
               ENC_GRAD_SYNC="1", USE_PP_EXECUTOR="0", MEGATRON_USE_PP_EXECUTOR="0",
               PARTB_RENDEZVOUS=str(tmp / "clock"), PARTB_EVIDENCE=str(folder))
    if method == "bigmac":
        overrides = dict(PP_FIRST_LAYERS="2", PP_LAST_LAYERS="2", USE_PP_EXECUTOR="1", MEGATRON_USE_PP_EXECUTOR="1")
        specs = [("fused", 8, [entry, folder / "metrics.json"], overrides)]
    elif method == "optimus":
        opts = [entry, "--manifest", case["manifest"], "--model-dir", model, "--output-dir", folder / "optimus",
                "--layers", "28", "--seq-length", "1024", "--microbatches", "4", "--warmup-steps", "1",
                "--steps", str(steps), "--batching", "bucket", "--optimizer-device", "cuda",
                "--encoder-placement", "round-robin", "--schedule", "optimus-pp"]
        specs = [("optimus", 8, opts, {})]
    else:
        shm = tmp / "payloads"
        shm.mkdir()
        env.update(DISAGG_SHM=str(shm), ENC_GPUS="1", LLM_PP="7", OUT_DIR=str(folder), TAG="partb")
        specs = [("encoder", 1, [entry], dict(ROLE="enc", CUDA_VISIBLE_DEVICES=devices[0])),
                 ("language", 7, [entry], dict(ROLE="llm", CUDA_VISIBLE_DEVICES=",".join(devices[1:]),
                                               PARTB_RANK_OFFSET="1"))]
    timeout = int(env.get("PARTB_SMOKE_TIMEOUT_SECONDS", "0")) if phase == "smoke" else 0
    check(timeout >= 0, "Smoke timeout cannot be negative")
    start_processes(specs, folder, env, timeout)


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify(folder, method, case, steps, full):
    if method == "bigmac":
        result = read(folder / "metrics.json")
        check(result["finite"] and result["optimizer_stepped"] and result["mode"] == "pp_executor",
              "Fused backend did not complete training")
        native = jsonlines(folder / "metrics.jsonl")
    elif method == "distrain":
        native = jsonlines(folder / "disagg_m4_partb.jsonl")
    else:
        status = read(folder / "optimus/status.json")
        check(status == {"status": "completed", "steps": steps + 1}, "Optimus did not complete")
        native = [r for r in jsonlines(folder / "optimus/metrics.jsonl") if not r["warmup"]]
    check(len(native) == steps, f"{method}: incorrect measured step count")
    all_ranks = [jsonlines(folder / f"rank{i}.jsonl") for i in range(8)]
    check(all(len(rows) == steps + 1 for rows in all_ranks), "Missing rank evidence")
    for rank in range(8):
        model_info = read(folder / f"layers-rank{rank}.json")
        check(model_info["model_seed"] == MODEL_SEED, "Megatron model seed differs from Part B")
    times = []
    peaks = []
    by_bucket = defaultdict(list)
    visit_counts = Counter()
    for i in range(steps + 1):
        ids = case["plan"][i]
        clocks = [rank[i] for rank in all_ranks]
        for rank, rec in enumerate(clocks):
            check(rec["step"] == i and rec["rank"] == rank and rec["sample_ids"] == ids,
                  "Actual rank/step/sample order differs from shared input plan")
            for sid, measured in zip(ids, rec["inputs"], strict=True):
                ref = case["observations"][sid]
                fields = ("image_count", "visual_tokens_per_image", "visual_tokens_total", "image_grid_thw",
                          "sequence_length", "supervised_tokens")
                check(all(measured[k] == ref[k] for k in fields), "Native input disagrees with processor audit")
            check(rec["updates"] == i + 1 and math.isfinite(rec["grad_norm"]) and
                  math.isfinite(rec["lr"]) and rec["lr"] > 0, "Optimizer did not complete a valid update")
        start = {r["start_ns"] for r in clocks}
        check(len(start) == 1, "Ranks did not share a step start")
        duration = (max(r["end_ns"] for r in clocks) - start.pop()) / 1e9
        check(duration > 0, "Invalid duration")
        if i == 0:
            continue
        n = native[i - 1]
        check(math.isfinite(n["loss"]) and not n["nan_or_inf"] and not n["skipped"], "Invalid native metric")
        if method != "bigmac":
            check(n["sample_ids"] == ids, "Native record disagrees with input plan")
        if method == "distrain":
            check(n["enc_world"] == 1 and n["pp_size"] == 7, "Unexpected placement")
        tokens = {case["tokens"][s] for s in ids}
        check(len(tokens) == 1, "Mixed-length bucket")
        by_bucket[tokens.pop()].append(duration)
        times.append(duration)
        peaks.append(max(r["peak_bytes"] for r in clocks))
        visit_counts.update(ids)
    unique = Counter(case["tokens"].values())
    if full:
        check(visit_counts == Counter({sid: 16 for sid in case["tokens"]}), "Expected 16 visits per sample")
    weighted = (sum(statistics.mean(t) * unique[k] for k, t in by_bucket.items()) / sum(unique.values())
                if full else None)
    return dict(visit_order_sha256=hashlib.sha256(json.dumps(case["plan"][1:1+steps]).encode()).hexdigest(),
                steps=steps, unique_samples=len(visit_counts), sample_visits=sum(visit_counts.values()),
                mean_step_ms=1000 * statistics.mean(times), median_step_ms=1000 * statistics.median(times),
                samples_per_second=sum(visit_counts.values()) / sum(times), peak_gib=max(peaks) / 2**30,
                sample_weighted_step_ms=1000 * weighted if full else None,
                visited_mean_visual_tokens=sum(case["tokens"][s] * k for s, k in visit_counts.items()) /
                                           sum(visit_counts.values()))


def json_write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "suite", "images-root", "model", "bigmac", "output"):
        ap.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=True)
    ap.add_argument("--phase", choices=("auto", "smoke", "full"), default="auto")
    ap.add_argument("--smoke-order", "--method-order", type=smoke_order,
                    default=os.environ.get("PARTB_SMOKE_ORDER", ",".join(METHODS)))
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    # Refuse concurrent writers even after an abnormal termination (OS releases the lock).
    import fcntl
    with (a.output / ".lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="partb-node-") as temp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases = dataset(a)
        pmp = a.bigmac / "third_party/Pai-Megatron-Patch"
        mcore = pmp / "backends/megatron/Megatron-LM-250624"
        tmp = Path(temp)
        paths = {m: instrument(a.sources / m / "track_b_cluster/bridge", tmp / m, m) for m in METHODS}
        gpu = inventory(a.output)
        model_files = ("config.json", "preprocessor_config.json", "tokenizer_config.json",
                       "merges.txt", "vocab.json")
        fingerprint = dict(gpus=gpu, seed=MODEL_SEED, warmup_steps=1, timed_steps=TIMED_STEPS, batch_size=BATCH,
                           manifests={k: v["hash"] for k, v in cases.items()},
                           commits={k: v[0] for k, v in METHODS.items()},
                           model_assets={s: sha(a.model / s) for s in model_files},
                           adapter={name: sha(HERE / name) for name in ("run.py", "partb_clock.py")},
                           runtime={name: sha(p) for name, p in {
                               "pmp_model":pmp / "megatron_patch/model/qwen2_vl/model.py",
                               "mcore_schedule":mcore / "megatron/core/pipeline_parallel/schedules.py",
                               "executor_patch":a.bigmac / "pp_executor/mcore_patch.py"}.items()})
        meta = a.output / "experiment.json"
        if meta.exists():
            check(read(meta) == fingerprint, "Existing evidence belongs to a different experiment or GPU set")
        else:
            json_write(meta, fingerprint)
        for phase in ("smoke", "full"):
            if phase == "full" and a.phase == "smoke":
                break
            rows = []
            failures = {}
            for level in (("low",) if phase == "smoke" else ("high", "medium", "low")):
                case = cases[level]
                steps = 2 if phase == "smoke" else len(case["plan"]) - 1
                for method in (a.smoke_order if phase == "smoke" else METHODS):
                    directory = a.output / phase / level / method
                    try:
                        if not directory.exists():
                            check(a.phase != "full" or phase != "smoke", "Run Low smoke for every method first")
                            print(f"Starting {phase}: {method}/{level}, {steps} measured updates", flush=True)
                            with tempfile.TemporaryDirectory(prefix="case-", dir=tmp) as scratch:
                                train(a, paths, case, level, phase, method, steps, scratch)
                        result = verify(directory, method, case, steps, full=phase == "full")
                        rows.append({"axis":"count", "method":method, "level":level, "seed":MODEL_SEED, **result})
                        print(f"Verified {method}/{level}: {result}", flush=True)
                    except Exception as exc:
                        if phase != "smoke":
                            raise
                        failures[method] = f"{type(exc).__name__}: {exc}"
                        json_write(a.output / "smoke_failures.json", failures)
                        print(f"Smoke failure in {method}: {exc}", file=sys.stderr, flush=True)
            if failures:
                raise RuntimeError("Low smoke failed: " + ", ".join(failures))
            json_write(a.output / (phase + "_verified.json"), rows)
            if phase == "full":
                with (a.output / "comparison.csv").open("w", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)


if __name__ == "__main__":
    main()
