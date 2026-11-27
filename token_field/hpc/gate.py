"""Run all GPU stages under one allocation and verify the persisted results."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from token_field.train_bilevel import jsonfile
from token_field.phase1 import ARMS
from token_field.eval_forks import summarize
from token_field.episodes import TEST


def run(module,*args):
    subprocess.run([sys.executable,'-m',module,*map(str,args)],check=True)


def main(out):
    phase0 = out/'phase0_gpu.json'
    run('token_field.hpc.verify_gpu',phase0)
    run('token_field.train_bilevel','--device','cuda','--steps','120','--resume','--output',out)
    run('token_field.eval_forks','--device','cuda','--checkpoint',out/'checkpoint_best.pt',
        '--output',out)
    tests = json.loads(phase0.read_bytes())['tests']
    records = [json.loads(line) for line in (out/'train_log.jsonl').read_text().splitlines()]
    scenes = json.loads((out/'eval_scenes.json').read_bytes())['scenes']
    summary = json.loads((out/'eval_summary.json').read_bytes())
    assert len(tests)==7 and [r['step'] for r in records]==list(range(1,121))
    assert [s['scene_id'] for s in scenes]==list(TEST)
    assert all(set(s['arms'])==set(ARMS) for s in scenes)
    reproduced = summarize(scenes)
    assert all(summary[k]==v for k,v in reproduced.items())
    checkpoint = out/'checkpoint_best.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==summary['checkpoint_sha256']
    files = ['phase0_gpu.json','gpu.csv','checkpoint_latest.pt','checkpoint_best.pt',
             'train_log.jsonl','eval_scenes.json','eval_summary.json']
    receipt = out/'OUTPUTS.sha256'
    receipt.write_text(''.join(hashlib.sha256((out/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files))
    subprocess.run(['sha256sum','-c',receipt.name],cwd=out,check=True)
    jsonfile(out/'completion.json',dict(verified=True,job_id=os.environ['SLURM_JOB_ID'],
            source_sha256=os.environ['SOURCE_SHA256'],outputs_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
            phase0_tests=len(tests),steps=len(records),scenes=len(scenes),arms=len(ARMS),
            peak_train_vram_bytes=max(r['peak_vram_bytes'] for r in records),verdict=summary['verdict']))
    with (out/'completion.sha256').open('w') as fp:
        subprocess.run(['sha256sum','completion.json'],cwd=out,stdout=fp,check=True)
    subprocess.run(['sha256sum','-c','completion.sha256'],cwd=out,check=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
