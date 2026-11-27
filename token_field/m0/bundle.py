"""Build a weight-free inference archive from the audited read-only source trees."""
import ast
import hashlib
import io
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'runs/token-field-gate-m0'
ABOT=Path('/home/asus/Research/Nav-graph-blind/.workspace-assets/third_party/ABot-Recon')
PI=Path('/home/asus/Research/Pi3')
SITE=Path('/home/asus/miniconda3/envs/pi3x/lib/python3.10/site-packages')


def source_files():
    for base,package in ((ABOT,'abot_recon'),(PI,'pi3'),(SITE,'omegaconf'),(SITE,'antlr4')):
        for f in sorted((base/package).rglob('*.py')):
            if 'curope' not in f.relative_to(base).parts:
                yield str(f.relative_to(base)),f
    for f in ('eval_m0.py','metrics.py','pack_m0.py','bundle.py','preflight.py','run.sbatch'):
        yield f,HERE/f
    for base,label in ((ABOT,'abot'),(PI,'pi3')):
        yield 'licenses/'+label+'.txt',base/'LICENSE'


def main():
    lines=[]
    with tarfile.open(OUT/'m0_source.tar','w') as tar:
        def add(name,data):
            h=tarfile.TarInfo(name)
            h.size=len(data)
            h.mode=0o444
            tar.addfile(h,io.BytesIO(data))
        for name,path in source_files():
            data=path.read_bytes()
            if name.endswith('.py'):
                ast.parse(data,filename=name)
            add(name,data)
            lines.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
        receipt=''.join(lines).encode()
        add('SOURCE_BUNDLE.sha256',receipt)
        (OUT/'SOURCE_BUNDLE.sha256').write_bytes(receipt)
    with tarfile.open(OUT/'m0_source.tar') as tar:
        for line in lines:
            digest,name=line.rstrip().split('  ')
            assert hashlib.sha256(tar.extractfile(name).read()).hexdigest()==digest


if __name__=='__main__':
    main()
