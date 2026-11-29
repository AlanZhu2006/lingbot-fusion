"""Deterministic weight-free source tar with inner member and outer transport digests."""

import ast
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "runs/token-field-gate-m1v3/bundle"
ABOT = Path(
    "/home/asus/Research/Nav-graph-blind/.workspace-assets/third_party/ABot-Recon"
)
SITE = Path("/home/asus/miniconda3/envs/pi3x/lib/python3.10/site-packages")


def files():
    for base, package in [(ABOT, "abot_recon"), (SITE, "omegaconf"), (SITE, "antlr4")]:
        if not (base / package / "__init__.py").is_file():
            raise FileNotFoundError(base / package)
        for f in sorted((base / package).rglob("*.py")):
            if "curope" not in f.parts:
                yield f.relative_to(base).as_posix(), f
    for name in ("LICENSE", "MODEL_LICENSE.md", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        yield "licenses/abot/" + name, ABOT / name
    yield (
        "licenses/omegaconf/LICENSE",
        SITE / "omegaconf-2.3.1.dist-info/licenses/LICENSE",
    )
    for f in sorted([*HERE.glob("*.py"), HERE / "run_m1v3.sbatch"]):
        yield "token_field/m1v3/" + f.name, f


def digest(data):
    return hashlib.sha256(data).hexdigest()


def publish(path, data):
    # An identical rebuild reuses the existing inode. Different releases need a new destination.
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"immutable release differs at {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        tmp = Path(f.name)
    try:
        tmp.chmod(0o444)
        os.link(tmp, path)
    finally:
        tmp.unlink()


def build(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    members = {"token_field/__init__.py": b""}
    for name, path in files():
        data = path.read_bytes()
        if name.endswith(".py"):
            ast.parse(data, name)
        members[name] = data
    members["SOURCE_BUNDLE.sha256"] = "".join(
        digest(v) + "  " + k + "\n" for k, v in members.items()
    ).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o444
            tar.addfile(info, io.BytesIO(data))
    data = buf.getvalue()

    receipt = f"{digest(data)}  m1v3_source.tar\n"
    publish(out / "m1v3_source.tar", data)
    publish(out / "SOURCE_BUNDLE.sha256", receipt.encode())


def verify(out=OUT):
    subprocess.run(["sha256sum", "-c", "SOURCE_BUNDLE.sha256"], cwd=out, check=True)
    with tarfile.open(out / "m1v3_source.tar") as tar:
        names = tar.getnames()
        manifest = tar.extractfile("SOURCE_BUNDLE.sha256").read().decode().splitlines()
        assert len(names) == len(set(names)) == len(manifest) + 1
        assert {s.split("  ")[1] for s in manifest} == set(names) - {
            "SOURCE_BUNDLE.sha256"
        }
        for row in manifest:
            expected, name = row.split("  ")
            assert (
                "__pycache__" not in name
                and digest(tar.extractfile(name).read()) == expected
            )
    return {
        k: dict(bytes=(out / k).stat().st_size, sha256=digest((out / k).read_bytes()))
        for k in ("m1v3_source.tar", "SOURCE_BUNDLE.sha256")
    } | {"source_members": len(manifest)}


if __name__ == "__main__":
    build()
    print(verify())
