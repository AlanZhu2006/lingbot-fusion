"""S3-2 CPU entry point for inventory, control and five causal replays."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"runs/s32-pgo-20261129"
sys.path.insert(0,str(ROOT))
from token_field.stage3_loop import integrity
from token_field.stage3_loop import worker as d2


def inventory(phase):
    integrity.ROOTS=integrity.ROOTS+[integrity.OUT]
    integrity.EXTRA=integrity.EXTRA+[Path(__file__).with_name(n) for n in
        ("worker.py","pnp.py","report.py","integrity.py","loop_graph.py","test_factor.py")]
    integrity.OUT=OUT
    integrity.inventory(phase)


def run(arm,rings):
    label=f"oq01_A1_{rings}r"
    dest=OUT/arm
    dest.mkdir(exist_ok=True)
    assert (OUT/"protected-before.sha256").is_file() and (OUT/"predeclared_reading.md").is_file()
    d2.assets.packet=d2.round2.clock_only
    d2.event_graph_map.development=d2.round2.frozen_calibration
    graph=d2.vce_graph.VarianceGraph
    if arm=="control":
        assert rings==8
    else:
        gate=json.loads((OUT/"bitwise_control.json").read_text())
        assert gate["all_arrays_bitwise"] and gate["window_log_bitwise"]
        from token_field.stage3_loop.s32_graph import ReanchorGraph
        graph=partial(ReanchorGraph,destination=dest,label=label)
        from token_field.stage3_loop.s32_pgo import invT
        import numpy as np
        native_replay=d2.run_stage1.replay
        def output_charts(*args):
            outputs,summary=native_replay(*args)
            # Native replay exports spin poses straight from local optimizer
            # states. Apply the same public chart used for navigation releases.
            rec=json.loads((dest/(label+".graph.json")).read_text())
            chart=outputs["camera0_from_initial_chart"]
            Q=chart@rec["Q"]@invT(chart)
            spins=outputs["spin_body_R_flat_p"]
            active=outputs["spin_end"]>outputs["t"][300]
            spins[active,:9]=(Q[:3,:3]@spins[active,:9].reshape(-1,3,3)).reshape(-1,9)
            spins[active,9:]=spins[active,9:]@Q[:3,:3].T+Q[:3,3]
            outputs["map_release_t"]=np.maximum(outputs["t"],outputs["t"][300])
            return outputs,summary
        d2.run_stage1.replay=output_charts
    d2.replay.EventGraphMAP=partial(graph,path=dest/(label+".windows.jsonl"))
    tic=time.monotonic()
    d2.run_stage1.run(("oq01",1,rings,False),dest)
    if arm=="control":
        d2.OUT=OUT
        d2.check_control(dest,label)
    print(label,arm,round(time.monotonic()-tic,3),"s",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=["before","after","control","reanchor"])
    ap.add_argument("rings",type=int,nargs="?",default=8,choices=[64,16,8,4,0])
    args=ap.parse_args()
    if args.phase in ("before","after"):
        inventory(args.phase)
    else:
        run(args.phase,args.rings)
