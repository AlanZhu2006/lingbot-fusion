"""Publish a deterministic, create-only source tar and SHA-256 sidecar."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "runs/token-field-sota-bench/bundle"
CACHE = Path("/home/alan/.cache/sota_bench_repos")
PACKAGES = {
    "mapanything": CACHE / "map-anything",
    "omnivggt": CACHE / "OmniVGGT-official",
    "mdm": CACHE / "lingbot-depth",
    "lingbot_map": ROOT / "third_party/lingbot-map",
}
BENCH_FILES = {"__init__.py", "eval_sota_oq01.py", "verify_bench_cpu.py", "build_sota_bundle.py",
               "stage_torch_cache.sh", "run_sota_oq01.sbatch"}
EXCLUDE = {".git", "__pycache__", "assets", "example", "examples"}


def source_files():
    for expected in BENCH_FILES:
        if not (ROOT / "token_field/bench" / expected).is_file():
            raise FileNotFoundError(expected)
    for name, root in {"token_field": ROOT, **PACKAGES}.items():
        base = root / name
        if not base.is_dir():
            raise FileNotFoundError(base)
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(root)
            if rel.parts[:2] == ("token_field", "bench") and str(rel.relative_to("token_field/bench")) not in BENCH_FILES:
                continue
            if any(p in EXCLUDE or p.startswith(".") for p in rel.parts):
                continue
            if path.is_file() and not path.is_symlink() and path.suffix in {
                ".py", ".yaml", ".yml", ".json", ".sh", ".sbatch", ".hpp", ".cu", ".cpp"
            }:
                yield str(rel), path.read_bytes()
        for license_name in ("LICENSE", "LEGAL.md"):
            path = root / license_name
            if name != "token_field" and path.is_file():
                yield f"licenses/{name}/{license_name}", path.read_bytes()
        if name == "lingbot_map":
            # The local sparse checkout includes the package, with LICENSE.txt in Git.
            license_text = subprocess.check_output(
                ["git", "-c", f"safe.directory={root}", "-C", str(root), "show", "HEAD:LICENSE.txt"]
            )
            yield "licenses/lingbot_map/LICENSE.txt", license_text


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fchmod(tmp.fileno(), 0o444)
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise FileExistsError(f"Immutable artifact differs at {path}. Use a new --out_dir.")


def build(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for name, data in source_files():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o755 if Path(name).suffix in (".sh", ".sbatch") else 0o644
            tar.addfile(member, io.BytesIO(data))
    data = stream.getvalue()
    if len(data) >= 5_000_000:
        raise ValueError(f"Source tar exceeds size budget: {len(data)} bytes")
    dest = out_dir / "sota_bench_source.tar"
    digest = hashlib.sha256(data).hexdigest()
    publish(dest, data)
    publish(out_dir / "SOURCE_BUNDLE.sha256", f"{digest}  {dest.name}\n".encode())
    print(f"{dest}  {len(data)} bytes  sha256={digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, default=OUTPUT)
    build(parser.parse_args().out_dir)
