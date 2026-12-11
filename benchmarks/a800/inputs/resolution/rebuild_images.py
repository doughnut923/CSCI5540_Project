"""Recreate the PNGs used by Part B from the pinned, original-order Parquet shard."""

import argparse
import hashlib
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


SHARD_SHA256 = "912d097722f4051d22e212c19c88767b1a2ad4b5cb4c3f45fa748f7208c3ceff"
SIZES = (128, 256, 384)
COUNT = 250


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rebuild(shard, repo):
    if file_hash(shard) != SHARD_SHA256:
        raise ValueError("The Parquet file does not match the pinned first shard.")
    checksums = Path(__file__).with_name("images.sha256").read_text().splitlines()
    expected = {}
    for line in checksums:
        digest, name = line.split("  ", 1)
        expected[name] = digest
    counts = dict.fromkeys(SIZES, 0)
    verified = set()
    data = pq.ParquetFile(shard)
    for batch in data.iter_batches(batch_size=32, columns=["image"]):
        for record in batch.column(0).to_pylist():
            with Image.open(io.BytesIO(record["bytes"])) as image:
                width, height = image.size
                for size in SIZES:
                    if counts[size] == COUNT or min(width, height) < size:
                        continue
                    logical_path = f"part_b_image_res/image_sets/{size}/{counts[size]:04d}.png"
                    path = repo / logical_path
                    digest = expected[logical_path]
                    if path.exists():
                        if file_hash(path) != digest:
                            raise ValueError(f"Existing file has a different SHA-256: {path}")
                    else:
                        left = (width - size) // 2
                        top = (height - size) // 2
                        crop = image.crop((left, top, left + size, top + size)).convert("RGB")
                        out = io.BytesIO()
                        crop.save(out, format="PNG")
                        if hashlib.sha256(out.getvalue()).hexdigest() != digest:
                            raise ValueError(f"PNG hash differs for {logical_path}. Check Pillow and its bundled codecs.")
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(out.getvalue())
                    counts[size] += 1
                    verified.add(logical_path)
            if all(count == COUNT for count in counts.values()):
                if verified != set(expected):
                    raise ValueError("The expected path list differs from the selected PNGs.")
                print(f"Verified {len(verified)} Part B images.")
                return
    raise ValueError(f"First shard ended early; recovered counts: {counts}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("repo", type=Path, help="Root of the pinned BigMac team checkout")
    args = parser.parse_args()
    rebuild(args.shard, args.repo)
