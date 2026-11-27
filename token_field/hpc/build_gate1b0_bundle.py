"""Seal just the Gate 1B-0 source closure for node-local extraction."""
import argparse
import ast
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile

SOURCE = Path(__file__).resolve().parents[1]
FILES = ('__init__.py', 'field.py', 'metric_gca.py', 'fusion.py', 'pggo.py', 'se3.py', 'ttt.py',
         'dinov2.py', 'gate1a_eval.py', 'gate1a_pack.py', 'gate1b0_pack.py', 'gate1b0_eval.py',
         'xview_ttt.py', 'verify_gate1b0.py', 'hpc/build_gate1b0_bundle.py', 'hpc/slurm_gate1b0.sbatch')


def build(destination):
    destination.mkdir(parents=True, exist_ok=True)
    final = destination/'gate1b0_source.tar'
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        path = Path(scratch)/final.name
        receipt = []
        with tarfile.open(path, 'w') as tar:
            def add(name, data):
                member = tarfile.TarInfo(name)
                member.mode = 0o444
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
            for rel in FILES:
                source = SOURCE/rel
                data = source.read_bytes()
                if source.suffix == '.py':
                    ast.parse(data, filename=rel)
                else:
                    subprocess.run(['bash','-n',source],check=True)
                name = 'token_field/'+rel
                add(name,data)
                receipt.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
            manifest = ''.join(receipt).encode()
            add('SOURCE_BUNDLE.sha256',manifest)
        with tarfile.open(path) as tar:
            for line in receipt:
                digest,name = line.strip().split('  ')
                assert hashlib.sha256(tar.extractfile(name).read()).hexdigest() == digest
        path.replace(final)
    print(hashlib.sha256(manifest).hexdigest(), ' SOURCE_BUNDLE.sha256')
    print(hashlib.sha256(final.read_bytes()).hexdigest(), ' '+str(final))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    build(cli.parse_args().output)
