"""Fetch public checkpoint byte ranges with verifiable resumes and final LFS SHA-256."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path


def fetch(spec, root, workers):
    filename = Path(spec["path"]).name
    dest = root / filename
    url = "https://huggingface.co/{repo}/resolve/{revision}/{path}".format(**spec)
    if dest.is_file():
        if digest(dest) != spec["sha256"]:
            raise ValueError("Existing checkpoint digest mismatch: " + str(dest))
        return
    prefix = dest.with_suffix(".partial")
    prefix_size = prefix.stat().st_size if prefix.exists() else 0
    parts = root / (filename + ".ranges")
    parts.mkdir(exist_ok=True)
    size = spec["size"]
    bounds = [
        (a, min(a + 32 * 1024**2, size)) for a in range(prefix_size, size, 32 * 1024**2)
    ]

    def one(bound):
        start, end = bound
        path = parts / f"{start}-{end}"
        if path.exists() and path.stat().st_size == end - start:
            return path
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url + f"?chunk={start}",
                    headers={"Range": f"bytes={start}-{end - 1}"},
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    if (
                        r.headers.get("Content-Range")
                        != f"bytes {start}-{end - 1}/{size}"
                    ):
                        raise ValueError("Incorrect HTTP range")
                    tmp = path.with_suffix(".tmp")
                    with tmp.open("wb") as out:
                        while data := r.read(1024**2):
                            out.write(data)
                    if tmp.stat().st_size != end - start:
                        raise ValueError("Incorrect range length")
                    tmp.rename(path)
                    return path
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        fragments = list(pool.map(one, bounds))
    combined = dest.with_suffix(".assembling")
    with combined.open("wb") as out:
        for part in ([prefix] if prefix_size else []) + fragments:
            with part.open("rb") as src:
                while data := src.read(2**20):
                    out.write(data)
    if combined.stat().st_size != size or digest(combined) != spec["sha256"]:
        raise ValueError("Checkpoint verification failed")
    os.replace(combined, dest)
    # Clean only transfer fragments produced by this fetch after verification.
    for fragment in fragments:
        fragment.unlink()
    print("verified", dest, spec["sha256"], flush=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(2**20):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("weights"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    for asset in json.loads((args.root / "upstream.json").read_text()):
        fetch(asset, args.root, args.workers)
