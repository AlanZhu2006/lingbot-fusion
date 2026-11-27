"""Freeze the token_field Python/Slurm source closure at a new destination."""
import argparse
import ast
import hashlib
import shutil
import subprocess
from pathlib import Path


def build(dest):
    source = Path(__file__).resolve().parents[1]
    dest = dest.resolve()
    if dest.is_relative_to(source):
        raise ValueError('Bundle must be outside the source tree')
    files = sorted(p for p in source.rglob('*') if p.suffix in {'.py','.sbatch'})
    for p in files:
        if p.is_symlink() or not p.resolve().is_relative_to(source):
            raise ValueError(f'External or symbolic source: {p}')
        if p.suffix == '.py':
            ast.parse(p.read_bytes(), str(p))
        else:
            subprocess.run(['bash','-n',p],check=True)
    dest.mkdir(parents=True, exist_ok=False)
    receipt = []
    for p in files:
        rel = p.relative_to(source.parent)
        target = dest/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target)
        receipt.append(hashlib.sha256(target.read_bytes()).hexdigest()+'  '+rel.as_posix())
    manifest = dest/'SOURCE_BUNDLE.sha256'
    manifest.write_text('\n'.join(receipt)+'\n')
    subprocess.run(['sha256sum','-c',manifest.name],cwd=dest,check=True)
    for p in dest.rglob('*'):
        p.chmod(0o555 if p.is_dir() else 0o444)
    dest.chmod(0o555)
    print(hashlib.sha256(manifest.read_bytes()).hexdigest(), manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    build(parser.parse_args().destination)
