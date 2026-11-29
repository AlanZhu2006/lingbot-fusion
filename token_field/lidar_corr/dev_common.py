"""Frozen dev D2 adapters. Import this module via the direct-file CPU entry points."""
import functools
import io
import json
import os
import shutil
import sys
import types
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
# Bypass the package UI's eager neural frontend imports; only CPU geometry is used.
if "token_field" not in sys.modules:
    pkg=types.ModuleType("token_field")
    pkg.__path__=[str(ROOT/"token_field")]
    sys.modules["token_field"]=pkg
import numpy as np
from token_field.stage1_diag import assets, event_graph_map as eg, field, replay, vce_graph as vg
from token_field.stage0_implicit import oq01_io as raw
from token_field.stage3_loop.verify_inputs import STAGES, d2_path

RUN=ROOT/"runs"
PA=RUN/"s35-lidarcorr-dev-20261129"
PB=RUN/"s35-v1m3-dev-20261129"
CAL=RUN/"stage1-diag2-20261128/inputs"
def guard():
    if shutil.disk_usage(RUN).free<5_000_000_000:
        raise OSError("dev disk stop below 5 GB")
    assert sys.dont_write_bytecode and sys.executable=="/home/asus/miniconda3/envs/lingbot-map/bin/python"
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="" and all(os.environ.get(k)=="1" for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"))
def configure(session,ring):
    guard()
    path=d2_path(session,ring)
    with np.load(path) as z:
        ids,t=z["cam0_id"].tolist(),z["t"]
    root=STAGES[session]
    assets.packet=lambda name:(ids,t)
    assets.ART=CAL if session=="oq01" else RUN/"oq02-heldout-20261129/artifacts"
    assets.load_oq01_imu=functools.partial(raw.load_oq01_imu,root)
    assets.load_oq01_calib=functools.partial(raw.load_oq01_calib,root)
    replay.OQ01SpinReader=functools.partial(raw.OQ01SpinReader,root)
    replay.load_oq01_calib=assets.load_oq01_calib
    d=assets.observations(session,1)
    if session=="oq02":
        d.update(ci=assets.load_oq01_calib()["T_ci"],imu=assets.load_oq01_imu())
    cal=json.loads((CAL/"visual_calibration.json").read_text())
    eg.development=lambda:(np.asarray(cal["visual_joint_second_moment"]),cal["depth_log_sd"],cal["calibration_clips"])
    lib=field.OUT/"first_return.so"
    assert lib.stat().st_mtime>=Path(field.__file__).with_name("first_return.cpp").stat().st_mtime
    field.build_cast=lambda:lib
    return path,d
class Trace(io.StringIO):
    """Compare every dev solver record at creation; no temporary workspace writes."""
    def __init__(self,path):
        super().__init__()
        self.ref=path.with_suffix(".windows.jsonl").open()
        self.count=0
    def open(self,*args,**kwargs):
        return self
    def write(self,s):
        if s=="\n":
            row=self.getvalue()+"\n"
            if row!=self.ref.readline():
                raise ArithmeticError(f"dev D2 trace mismatch at solve {self.count}")
            self.count+=1
            self.seek(0)
            self.truncate()
            return 1
        return super().write(s)
    def complete(self):
        assert not self.ref.readline()
def save(path,obj):
    guard()
    with path.open("x") as f:
        json.dump(obj,f,indent=1,allow_nan=False)
        f.write("\n")
