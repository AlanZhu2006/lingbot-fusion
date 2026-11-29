"""Package immutable Stage 0 Track A bundle (lingbot_map2 + stage0 evaluator + extra packets) with SHA-256."""

import hashlib
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[2]
LINGBOT_REF = Path("/home/asus/Research/lingbot-map-v2-ref/lingbot_map2")
EXTRA_DIR = ROOT / "runs/token-field-sota-bench/extra_packets"
OUT_DIR = ROOT / "runs/stage0-lingbot-v2-bundle"


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tar_filter(info):
    if "__pycache__" in info.name or info.name.endswith((".pyc", ".pyo")):
        return None
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    info.mtime = 1700000000
    return info


def build_bundle(out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Immutable source tar (no __pycache__, minimal empty token_field/__init__.py)
    src_tar = out_dir / "stage0_source.tar"
    with tarfile.open(src_tar, "w") as tf:
        tf.add(LINGBOT_REF, arcname="lingbot_map2", filter=_tar_filter)
        import io
        empty_init = tarfile.TarInfo("token_field/__init__.py")
        empty_init.size = 0
        empty_init.mtime = 1700000000
        empty_init.mode = 0o644
        tf.addfile(empty_init, io.BytesIO(b""))
        tf.add(ROOT / "token_field/m1v3/__init__.py", arcname="token_field/m1v3/__init__.py", filter=_tar_filter)
        tf.add(ROOT / "token_field/m1v3/raster_codec.py", arcname="token_field/m1v3/raster_codec.py", filter=_tar_filter)
        tf.add(ROOT / "token_field/stage0_lingbot_v2", arcname="token_field/stage0_lingbot_v2", filter=_tar_filter)

    # 2) Copy sbatch script + extra packets into bundle dir
    sbatch_src = ROOT / "token_field/stage0_lingbot_v2/run_stage0_lingbot_v2.sbatch"
    shutil.copy2(sbatch_src, out_dir / "run_stage0_lingbot_v2.sbatch")

    extra_out = out_dir / "extra_packets"
    extra_out.mkdir()
    for fname in ("hilti_f6_run1.tar", "oxford_blenheim02.tar", "oxford_bodleian02.tar", "packets_manifest.json"):
        shutil.copy2(EXTRA_DIR / fname, extra_out / fname)

    # 3) Write relative SOURCE_BUNDLE.sha256
    entries = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SOURCE_BUNDLE.sha256")
    lines = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in entries]
    (out_dir / "SOURCE_BUNDLE.sha256").write_text("\n".join(lines) + "\n")
    return out_dir, lines


if __name__ == "__main__":
    out, lines = build_bundle()
    print(f"Built Stage 0 Track A bundle at {out} ({len(lines)} files):")
    for l in lines:
        print(" ", l)
