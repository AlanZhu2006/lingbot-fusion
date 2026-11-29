"""Verify the copied source, protected regular-file manifests, and symlink paths."""
from hashlib import sha256
import os
from pathlib import Path
import tarfile

from .assets import OUT, ROOT, RUN
from .run_stage1 import write


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    source = ROOT/"token_field"
    roots = [*source.glob("stage0_*"), *source.glob("m1*"), source/"stage1_operator1",
             *(p for p in RUN.iterdir() if p != OUT)]
    files, links = [], []
    mark = (OUT/"snapshot.sha256").stat().st_mtime_ns
    for root in roots:
        for parent, dirs, names in os.walk(root, followlinks=False):
            p = Path(parent)
            assert p.stat().st_ctime_ns <= mark, p
            for name in dirs + names:
                f = p/name
                if f.is_symlink():
                    assert f.lstat().st_ctime_ns <= mark, f
                    links.append(f"{f.relative_to(ROOT)}\t{os.readlink(f)}\n")
                elif f.is_file():
                    files.append(f.relative_to(ROOT))
    after = OUT/"protected-after.sha256"
    with after.open("w") as f:
        for path in sorted(files, key=str):
            f.write(f"{digest(ROOT/path)}  {path}\n")
    assert after.read_bytes() == (OUT/"protected-before.sha256").read_bytes()
    assert "".join(sorted(links)) == (OUT/"protected-links.sha256-input").read_text()
    expected = {name.removeprefix("./"): value for value,name in (
        line.split("  ",1) for line in (OUT/"snapshot.sha256").read_text().splitlines())}
    for archive in (OUT/"snapshot.tar.gz", RUN/"stage1-operator1-cpu-v2/v2-source.tar.gz"):
        with tarfile.open(archive) as tf:
            actual={Path(m.name).name:sha256(tf.extractfile(m).read()).hexdigest()
                    for m in tf if m.isfile()}
        assert actual==expected
    write(OUT/"integrity.json",dict(
        regular_files=len(files), symlinks=len(links), before_after_digest=digest(after),
        protected_file_names_and_content_identical=True,
        directory_and_symlink_ctimes_predate_start=True,
        source_snapshot_and_archived_v2_identical=True,
        snapshot_files=len(expected),
        protected_roots=sorted(str(p.relative_to(ROOT)) for p in roots)))


if __name__=="__main__":
    main()
