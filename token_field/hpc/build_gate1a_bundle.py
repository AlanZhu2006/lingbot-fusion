"""Seal the Gate 1A source and create a tar transport without packaging old experiments."""
import argparse
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
FILES = ('dinov2.py', 'gate1a_pack.py', 'gate1a_eval.py',
         'hpc/slurm_gate1a.sbatch', 'hpc/build_gate1a_bundle.py')


def build(output):
    bundle = output/'bundle'
    bundle.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        dest = bundle/'token_field'/name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(SOURCE/name,dest)
    # Standalone package: Gate 1A has no dependency on the earlier mapping stack.
    (bundle/'token_field/__init__.py').touch()
    receipt = bundle/'SOURCE_BUNDLE.sha256'
    sources = sorted(p for p in bundle.rglob('*') if p.is_file())
    receipt.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(bundle))+'\n'
                               for p in sources))
    subprocess.run(['chmod','-R','a-w',str(bundle)],check=True)
    subprocess.run(['sha256sum','-c',receipt.name],cwd=bundle,check=True)
    with tarfile.open(output/'gate1a_source.tar','w') as archive:
        archive.add(bundle,arcname='bundle')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    build(parser.parse_args().output)
