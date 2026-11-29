"""Measure the aggregate RSS of the experiment process tree, including the driver."""
import argparse
import os
from pathlib import Path
import subprocess
import time
import psutil
from .common import OUT, save_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase')
    p.add_argument('cmd',nargs='+')
    args=p.parse_args()
    start=time.monotonic()
    proc=subprocess.Popen(args.cmd)
    root=psutil.Process()
    peak=0
    processes=0
    samples=0
    while True:
        procs=[root]+root.children(recursive=True)
        rss=0
        for pr in procs:
            try:
                rss+=pr.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        peak=max(peak,rss)
        processes=max(processes,len(procs))
        samples+=1
        if proc.poll() is not None:
            break
        time.sleep(.05)
    save_json(OUT/(args.phase+'_resources.json'),dict(command=args.cmd,exit=proc.returncode,
        elapsed_s=time.monotonic()-start,peak_sampled_process_tree_rss_bytes=peak,
        max_simultaneous_processes=processes,samples=samples,sampling_interval_s=.05))
    raise SystemExit(proc.returncode)

if __name__=='__main__':
    main()
