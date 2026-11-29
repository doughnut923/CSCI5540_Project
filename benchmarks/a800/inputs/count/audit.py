"""Verify the original image-count manifests with the shared Qwen2-VL processor."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

CASE_HASHES = {
    "low": "2c0560253ce45ffb1776c90ed312260674746d8505392cf7a4e5cdb39b1066c4",
    "medium": "bf61cc9c17a73fbdf52ae0d5aa2e4893f2511c7f7c8b98e9033703243d62ce67",
    "high": "bd58357cb313dc3da892849d802a0f5e004fd8b94ea57e13bd498ab23600e1d1",
}
COUNTS = {"low": {1:12}, "medium": {1:4, 2:4, 3:4}, "high": {1:3, 2:3, 4:3, 8:3}}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def save_or_verify(path, data, write):
    if write:
        path.write_text(json.dumps(data, indent=2) + "\n")
    else:
        check(json.loads(path.read_text()) == data, f"Mismatch in fresh audit of {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=Path(__file__).resolve().parent / "suite")
    parser.add_argument("--sources", type=Path, required=True, help="The pinned BigMac checkout with original photos")
    parser.add_argument("--model", type=Path, required=True, help="The Qwen2-VL-2B-Instruct processor directory")
    parser.add_argument("--write", action="store_true", help="Regenerate audits in the existing suite")
    args = parser.parse_args()
    sys.path[:0] = [str(args.sources.resolve() / "track_b_cluster/bridge"), str(args.sources.resolve())]
    from manifest_data import build_sample, load_processor
    processor = load_processor(str(args.model))
    cases, photo_hashes = [], set()
    for level, expected_hash in CASE_HASHES.items():
        name = "image_count_" + level
        parent = args.suite / name
        manifest = parent / "manifest.json"
        check(hashlib.sha256(manifest.read_bytes()).hexdigest() == expected_hash,
              f"Manifest does not match the original C run: {level}")
        samples = json.loads(manifest.read_text())["samples"]
        check(len({s["sample_id"] for s in samples}) == len(samples) == 12, "Case must have twelve unique sample IDs")
        check(Counter(len(s["images"]) for s in samples) == COUNTS[level], f"Unexpected counts for {level}")
        rows = []
        for s in samples:
            n = len(s["images"])
            photo_hashes.update(i["sha256"] for i in s["images"])
            b = build_sample(processor, s, args.sources)
            o = b["input_observation"]
            check(o["image_count"] == n and o["visual_tokens_per_image"] == [576 // n]*n
                  and o["visual_tokens_total"] == int(b["image_mask"].sum()) == 576
                  and o["supervised_tokens"] == 6 and o["sequence_length"] == 605 + 2*n,
                  f"Unexpected processor output for {s['sample_id']}")
            rows.append(dict(o, sample_id=s["sample_id"]))
        audit = dict(case=name, passed=True, samples=rows, visual_tokens_mean=576,
                     visual_tokens_population_variance=0, sequence_lengths=sorted({r["sequence_length"] for r in rows}),
                     image_counts=sorted(COUNTS[level]), encoder_runtime_measured=False)
        save_or_verify(parent / "input_audit.json", audit, args.write)
        cases.append(dict(name=name, axis="count", level=level, manifest=name+"/manifest.json", samples=len(samples), sha256=expected_hash))
        print(name, "verified", len(rows), "original samples", flush=True)
    check(len(photo_hashes) == 8, "Expected the original eight distinct source photos")
    save_or_verify(args.suite/"suite.json", dict(scope="Original Part C image-count mixes", batching="bucket", cases=cases), args.write)


if __name__ == "__main__":
    main()
