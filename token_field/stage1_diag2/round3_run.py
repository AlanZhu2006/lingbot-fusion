"""Run one baseline control or one predeclared spin-common-mode case."""
import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import round2
from token_field.stage1_diag import assets, event_graph_map, field, replay, run_stage1, vce_graph

OUT = round2.OUT / "round3"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("control","D8"))
    p.add_argument("rings",type=int,choices=(4,8,16,64))
    p.add_argument("budget",type=int,choices=(1536,6144))
    a=p.parse_args()
    case=("oq01",1,a.rings,False)
    label=run_stage1.label(case)
    assets.packet=round2.clock_only
    event_graph_map.development=round2.frozen_calibration
    if a.mode=="control":
        assert (a.rings,a.budget)==(8,1536)
        dest=OUT/"control"
        graph=vce_graph.VarianceGraph
    else:
        assert json.loads((OUT/"control/control_check.json").read_text())["permitted"]
        assert a.budget==1536 or a.rings in (16,64)
        from spin_common_mode import install
        dest=OUT/"D8"/str(a.budget)
        graph=install()
    dest.mkdir(parents=True,exist_ok=True)
    cfg=replace(assets.CFG,sampled_returns=a.budget)
    for mod in (assets,event_graph_map,field,replay):
        mod.CFG=cfg
    make_graph=partial(graph,path=dest/f"{label}.windows.jsonl")
    replay.EventGraphMAP=make_graph
    start=perf_counter()
    _,result=run_stage1.run(case,dest)
    result.update(wall_s=perf_counter()-start,executable=sys.executable,numpy=np.__version__,
                  numpy_path=np.__file__,sampled_returns=cfg.sampled_returns,field_h=cfg.field_h)
    run_stage1.write(dest/f"{label}.json",result)
    if a.mode=="control":
        round2.control_check(dest,result)


if __name__=="__main__":
    main()
