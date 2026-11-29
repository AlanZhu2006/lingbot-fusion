"""Query the native D2 field at keyframe retirement with the frozen full-ray BF."""
from functools import partial
from pathlib import Path
import ctypes
import json
import subprocess
import sys
import numpy as np

from token_field.stage0_implicit import oq01_io
from token_field.stage0_implicit.full_ray_mixture import full_ray_log_bayes_factor
from token_field.stage1_diag import assets, event_graph_map, field, replay, vce_graph
from .verify_inputs import ART, OUT, ROOT, RUN, STAGES, candidates, cpu, d2_path, save


def build():
    # The D2 C++ kernel shares the native Track-B grid. Supply an origin for
    # each physical firing. Its bisection count is an existing kernel argument.
    source = Path(field.__file__).with_name("first_return.cpp").read_text()
    assert source.count("origin[j]") == 1
    target = OUT/"dev_cast.so"
    assert not target.exists()
    subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared","-x","c++","-","-o",str(target)],
                   input=source.replace("origin[j]", "origin[3*k+j]"), text=True, check=True)


class RayField:
    """Read-only adapter. The original Python caster is checked for every spin."""
    def __init__(self, native):
        self.native = native
        self.h = native.h
        self.eval_value_and_grad = native.eval_value_and_grad
        self._lib = ctypes.CDLL(str(OUT/"dev_cast.so"))
        self._cast = self._lib.cast
        self._cast.argtypes = native.cast_fn.argtypes
        self._cast.restype = None

    def cast_rays(self, origins, dirs, *, r_min, r_max):
        o,d = (np.ascontiguousarray(v,dtype=float) for v in (origins,dirs))
        f = self.native
        keys = np.fromiter(f._tiles, np.int64)
        ids = np.fromiter(f._tiles.values(), np.int64)
        slabs = np.array([a.ctypes.data for a in f._slabs], dtype=np.uintp)
        out = np.full(len(d),np.nan)
        # Three bisections are the frozen SharedScalarField.cast_rays default.
        self._cast(len(d),o.ctypes.data,d.ctypes.data,self.h,r_min,r_max,len(keys),
                   keys.ctypes.data,ids.ctypes.data,slabs.ctypes.data,out.ctypes.data,3)
        check = np.unique(np.linspace(0,len(d)-1,8,dtype=int))
        ref = f.cast_rays(o[check],d[check],r_min=r_min,r_max=r_max)
        np.testing.assert_array_equal(out[check],ref)
        return out


def query_rays(rows, ring):
    """Deskew every in-range retained-ring firing using released D2 poses."""
    result = {}
    for session in {e["query_session"] for e in rows}:
        root = STAGES[session]
        rig = oq01_io.load_oq01_calib(root)
        path = d2_path(session,ring)
        with np.load(path) as f:
            t,live,spin_t,state = (f[k] for k in ("t","live","spin_end","spin_body_R_flat_p"))
        spin_body = np.tile(np.eye(4), (len(spin_t),1,1))
        spin_body[:,:3,:3] = state[:,:9].reshape(-1,3,3)
        spin_body[:,:3,3] = state[:,9:]
        # Camera-time knots use the same released D2 chart as the scan ends.
        knot_t = np.r_[spin_t,t]
        idx = np.argsort(knot_t,kind="stable")
        knot_t = knot_t[idx]
        body = np.concatenate([spin_body,live@rig["T_ci"]])[idx]
        assert np.all(np.diff(knot_t)>0)
        scales = {}
        with path.with_suffix(".windows.jsonl").open() as fp:
            for line in fp:
                rec = json.loads(line)
                scales[rec["time"]] = rec["used"][2]
        src = oq01_io.OQ01SpinReader(root)
        try:
            assert np.array_equal(spin_t,src.index[:,1])
            for e in (e for e in rows if e["query_session"]==session):
                q=e["query"]
                j=int(np.searchsorted(spin_t,t[q],side="right")-1)
                raw=src.read_spin(j,rings=ring,r_min=.7,r_max=30.)
                firing=raw["t"]
                cut=np.searchsorted(knot_t,t[q],side="right")
                assert knot_t[0]<=firing.min()<=firing.max()<=spin_t[j]<=t[q]
                W=oq01_io.interp_se3(knot_t[:cut],body[:cut],firing)@rig["T_il"]
                C=np.linalg.inv(live[q])@W
                rho=raw["range"]
                dirs=np.einsum("nij,nj->ni",C[:,:3,:3],raw["pts"]/rho[:,None])
                s=float(scales[spin_t[j]])
                result[e["id"]]=(C[:,:3,3],dirs,rho,dict(scan=j,spin_end=spin_t[j],query_time=t[q],
                                                      s_lidar=s,sigma_rho_m=.05*np.sqrt(s)))
        finally:
            src.close()
    return result


class SealsComplete(Exception):
    pass


def run(session,ring):
    cpu()
    rows=[e for e in candidates(ring) if e["old_session"]==session]
    rays=query_rays(rows,ring)
    path=d2_path(session,ring)
    with np.load(path) as f:
        ids,t=f["cam0_id"].tolist(),f["t"]
        chart,old_pose,release=(f[k] for k in ("camera0_from_initial_chart","map","map_release_t"))
    root=STAGES[session]
    assets.packet=lambda name:(ids,t)
    assets.ART=ART[session]
    assets.load_oq01_imu=partial(oq01_io.load_oq01_imu,root)
    assets.load_oq01_calib=partial(oq01_io.load_oq01_calib,root)
    replay.OQ01SpinReader=partial(oq01_io.OQ01SpinReader,root)
    replay.load_oq01_calib=assets.load_oq01_calib
    d=assets.observations(session,1)
    if session=="oq02":
        d.update(ci=assets.load_oq01_calib()["T_ci"],imu=assets.load_oq01_imu())
    cal=json.loads((RUN/"stage1-diag2-20261128/inputs/visual_calibration.json").read_text())
    event_graph_map.development=lambda:(np.array(cal["visual_joint_second_moment"]),cal["depth_log_sd"],cal["calibration_clips"])
    assert (field.OUT/"first_return.so").stat().st_mtime>=Path(field.__file__).with_name("first_return.cpp").stat().st_mtime
    windows=OUT/f"dev_{session}_{ring}r.windows.jsonl"
    records=[]
    class SealedField(vce_graph.VarianceGraph):
        def retire(self,flush=False):
            departing=self.cams[0][0] if len(self.cams)>assets.CFG.cameras_in_lag else None
            super().retire(flush)
            selected=[e for e in rows if e["old"]==departing]
            for e in selected:
                i=e["old"]
                assert self.last_time==release[i]
                np.testing.assert_allclose(chart@self.mapped[i],old_pose[i],atol=1e-12,rtol=0)
                T=self.mapped[i]@np.array(e["T"])
                o,dirs,ranges,meta=rays[e["id"]]
                result=full_ray_log_bayes_factor(RayField(self.field),o@T[:3,:3].T+T[:3,3],
                                        dirs@T[:3,:3].T,ranges,sigma_rho=meta["sigma_rho_m"])
                assert result["n_rays"]==len(ranges)
                records.append(dict(study="dev",id=e["id"],ring=ring,field_session=session,old=i,
                              query_session=e["query_session"],query=e["query"],field_seal_t=self.last_time,
                              field_vertices=int(self.field.num_vertices),**meta,**result,accept=result["total_log_bf"]>0))
                print("dev",e["id"],"processed",flush=True)
            if len(records)==len(rows):
                self.logfile.close()
                raise SealsComplete
    replay.EventGraphMAP=partial(SealedField,path=windows)
    try:
        replay.replay("oq01",1,ring,False,inputs=d)
    except SealsComplete:
        pass
    assert len(records)==len(rows)
    # The full read-only callback must leave the D2 state and VCE trace intact.
    with windows.open("rb") as got,path.with_suffix(".windows.jsonl").open("rb") as ref:
        assert all(line==ref.readline() for line in got)
    save(OUT/f"v1_dev_{session}_{ring}r.json", records)


if __name__=="__main__":
    cpu()
    if sys.argv[1]=="build": build()
    else: run(sys.argv[1],int(sys.argv[2]))
