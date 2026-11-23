"""Parallel, digest-verified fetch of the official ROS image for the offline compiler."""

import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import time
import urllib.request

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
session = json.load(
    urllib.request.urlopen(
        "https://auth.docker.io/token?service=registry.docker.io&scope=repository:library/ros:pull"
    )
)["token"]
base = "https://registry-1.docker.io/v2/library/ros/"


def request(path, headers=None):
    return urllib.request.Request(
        base + path, headers={"Authorization": "Bearer " + session, **(headers or {})}
    )


def manifest(tag):
    req = request(
        "manifests/" + tag,
        {
            "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json"
        },
    )
    return urllib.request.urlopen(req, timeout=40).read()


index = json.loads(manifest("noetic-perception"))
desc = next(
    it
    for it in index["manifests"]
    if it["platform"]["architecture"] == "amd64" and it["platform"]["os"] == "linux"
)
raw = manifest(desc["digest"])
assert hashlib.sha256(raw).hexdigest() == desc["digest"][7:]
manifest_data = json.loads(raw)
data = [manifest_data["config"]] + manifest_data["layers"]
block = 5 * 1024**2


def obtain(job):
    item, a, b = job
    h = item["digest"][7:]
    dst = out / f"{h}.{a}"
    if dst.exists() and dst.stat().st_size == b - a:
        return dst
    for attempt in range(4):
        try:
            req = request("blobs/" + item["digest"], {"Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=45) as res:
                if (a or b != item["size"]) and res.headers.get(
                    "Content-Range"
                ) != f"bytes {a}-{b - 1}/{item['size']}":
                    raise ValueError(
                        ("range unsupported", res.headers.get("Content-Range"))
                    )
                val = res.read(b - a + 1)
            if len(val) != b - a:
                raise ValueError("incomplete layer fragment")
            tmp = dst.with_suffix(dst.suffix + ".part")
            tmp.write_bytes(val)
            tmp.replace(dst)
            return dst
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


jobs = [
    (item, a, min(item["size"], a + block))
    for item in data
    for a in range(0, item["size"], block)
]
with concurrent.futures.ThreadPoolExecutor(32) as pool:
    for i, v in enumerate(
        concurrent.futures.as_completed([pool.submit(obtain, j) for j in jobs])
    ):
        v.result()
        if i % 20 == 0:
            print("parts", i + 1, "/", len(jobs), flush=True)


def add_entry(tar, name, contents):
    info = tarfile.TarInfo(name)
    info.size = len(contents)
    tar.addfile(info, io.BytesIO(contents))


with tarfile.open(out / "ros.partial", "w") as tar:
    for obj in data:
        h = obj["digest"][7:]
        dest = out / h
        check = hashlib.sha256()
        with dest.open("wb") as f:
            for a in range(0, obj["size"], block):
                chunk = (out / f"{h}.{a}").read_bytes()
                check.update(chunk)
                f.write(chunk)
        assert check.hexdigest() == h
        tar.add(dest, arcname="blobs/sha256/" + h, recursive=False)
    add_entry(tar, "blobs/sha256/" + desc["digest"][7:], raw)
    desc["annotations"] = {
        "io.containerd.image.name": "docker.io/library/ros:noetic-perception",
        "org.opencontainers.image.ref.name": "noetic-perception",
    }
    add_entry(
        tar, "index.json", json.dumps(dict(schemaVersion=2, manifests=[desc])).encode()
    )
    add_entry(tar, "oci-layout", b'{"imageLayoutVersion":"1.0.0"}')
    add_entry(
        tar,
        "manifest.json",
        json.dumps(
            [
                dict(
                    Config="blobs/sha256/" + data[0]["digest"][7:],
                    RepoTags=["ros:noetic-perception"],
                    Layers=[
                        "blobs/sha256/" + layer["digest"][7:] for layer in data[1:]
                    ],
                )
            ]
        ).encode(),
    )
(out / "ros.partial").replace(out / "ros.tar")
print("verified", desc["digest"])
