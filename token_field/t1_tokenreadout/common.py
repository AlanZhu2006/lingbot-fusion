from pathlib import Path
import hashlib
import json
import time
import signal
from token_field.t0_tokenmap.common import H, RINGS, SEED, transform, save_json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/t1-tokenreadout-20261129'
DATA=Path('/data/abot_reproduction_readonly_20261005/native_public_data_001')
SEEDS=(1701,2901)
ARMS=('G','T','S')
TRAIN=('AbandonedFactory','House','43896344','48458561')
VAL=('Office','41126550')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):
            h.update(buf)
    return h.hexdigest()

def load(path):
    return json.loads(path.read_text())

def budget(start=False):
    path=OUT/'training_clock.json'
    if start and not path.exists():
        save_json(path,dict(start_unix=time.time(),limit_seconds=10800))
    record=load(path)
    remaining=record['start_unix']+record['limit_seconds']-time.time()
    if remaining<=0:
        raise TimeoutError('training wall budget exhausted')
    def expired(*_):
        raise TimeoutError('training wall budget exhausted')
    signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,remaining)
    return remaining

def verify_prereg():
    assert digest(OUT/'preregistration.md')==(OUT/'preregistration.sha256').read_text().split()[0]
