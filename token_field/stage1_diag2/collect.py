"""Per-case scoring, D3 gauge checks, and the declared decision rules."""
import hashlib
import json
from pathlib import Path
import numpy as np
from round2 import D2, OUT, run_stage1
from token_field.m1.oq_metrics import trajectory

RINGS = ("64r","16r","8r","4r","8r-burst")
OFFSETS = (-20,-10,-5,0,5,10,20)


def load(p):
    return json.loads(p.read_text())


def checksum(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def case_row(arm,case,truth,mask):
    folder = D2 if arm=="D2" else OUT/arm
    row=load(folder/f"{case}.json")
    windows=(folder/f"{case}.windows.jsonl").read_text().splitlines()
    last=json.loads(windows[-1])
    if arm=="D3":
        for line in windows:
            w=json.loads(line)
            assert w["redundancy"][3]==w["energy"][3]==0 and w["scale"][3]==1
    summary=dict(case=case,arm=arm,live=row["live"],map=row["map"],final_s=last["scale"],final_s_used=last["used"],
                 final_redundancy=last["redundancy"],factor_rows=row["factor_rows"],
                 field_vertices=row["field_vertices"],spins=row["spins"],frames=row["exposures"],
                 windows=len(windows),replay_s=row["elapsed_s"],wall_s=row.get("wall_s",row["elapsed_s"]))
    if arm!="D2":
        status=load(folder/f"{case}.status.json")
        assert status["exit"]==0 and row["executable"]=="/home/asus/miniconda3/envs/lingbot-map/bin/python" and row["numpy"]=="2.2.6"
        summary["process_wall_s"]=status["process_wall_s"]
        summary["imu_timestamp_offset_ms"]=row["imu_timestamp_offset_ms"]
        deltas=[]
        with np.load(folder/f"{case}.npz") as f:
            assert np.array_equal(mask,f["score_valid"]) and len(f["t"])==352 and len(f["spin_end"])==2893
            for s in ("live","map"):
                metrics=trajectory(f[s][mask],truth[mask])
                deltas.append(abs(metrics["rigid_ate_m"]-row[s]["rigid_ate_m"]))
                for unit in ("m","deg"):
                    deltas.append(abs(metrics["rpe10"][unit]-row[s]["rpe10"][unit]))
        summary["max_abs_rescore_difference"]=max(deltas)
        assert max(deltas)<1e-8
    return summary


def compare_d3(r):
    dest=OUT/"D3"
    ca,cb=[f"oq01_A{a}_{r}" for a in (1,8)]
    ans={"variance_log_identical":checksum(dest/f"{ca}.windows.jsonl")==checksum(dest/f"{cb}.windows.jsonl")}
    with np.load(dest/f"{ca}.npz") as a,np.load(dest/f"{cb}.npz") as b:
        for k in ("live","map","release_t","map_release_t","imu_whitened","camera0_from_initial_chart"):
            ans[k+"_bitwise"]=a[k].tobytes()==b[k].tobytes()
        # Undo the independently frozen first-live-camera chart. A8 publishes
        # frames 0..7 at frame 7 while A1 publishes each on arrival.
        for stream in ("live","map"):
            ca0=np.linalg.inv(a["camera0_from_initial_chart"])@a[stream]
            cb0=np.linalg.inv(b["camera0_from_initial_chart"])@b[stream]
            for k,sl in (("all",slice(None)),("frames7_on",slice(7,None))):
                d=ca0[sl]-cb0[sl]
                ans[f"{stream}_{k}_max_position_delta_m"]=float(np.linalg.norm(d[:,:3,3],axis=1).max())
                ans[f"{stream}_{k}_max_rotation_element_delta"]=float(np.abs(d[:,:3,:3]).max())
        ans["max_abs_prior_only_eta"]=max(float(np.abs(z[k]).max()) for z in (a,b) for k in ("live_eta","map_eta"))
        for z in (a,b):
            assert np.all(z["camera_factor_rows"][:,:2]==0)
    return ans


def collect():
    truth,mask=run_stage1.truth("oq01")
    result={}
    baseline={}
    for a in (1,8):
        for r in RINGS:
            k=f"oq01_A{a}_{r}"
            baseline[k]=case_row("D2",k,truth,mask)
    result["D2"]=baseline
    rows=[]
    for k,ref in baseline.items():
        x=case_row("D3",k,truth,mask)
        assert x["factor_rows"]["depth"]==x["factor_rows"]["visual_pose"]==0
        assert x["final_redundancy"][3]==0 and x["final_s"][3]==1
        delta=x["live"]["rigid_ate_m"]/ref["live"]["rigid_ate_m"]-1
        x.update(d2_live_ate=ref["live"]["rigid_ate_m"],relative_live_ate_change=delta,
                 branch=("vision contributes" if delta>=.05 else "within 5%" if delta>=-.05
                         else "lower without vision; outside stated branches"))
        rows.append(x)
    result["D3"]=rows
    result["D3_pairs"]={r:compare_d3(r) for r in RINGS}
    for arm in ("D4-a","D4-b"):
        result[arm]=[]
        for r in RINGS[:3]:
            k=f"oq01_A1_{r}"
            x=case_row(arm,k,truth,mask)
            x["d2_live_ate"]=baseline[k]["live"]["rigid_ate_m"]
            if arm=="D4-a":
                counts=np.array(load(OUT/arm/f"{k}.available.json"))
                assert len(counts)==x["spins"] and np.minimum(counts,6144).sum()==x["factor_rows"]["physical_returns"]
                x["available"]=dict(n=len(counts),min=int(counts.min()),median=float(np.median(counts)),max=int(counts.max()),
                                    below_budget=int(np.sum(counts<6144)))
            result[arm].append(x)
    rows=[]
    k="oq01_A1_64r"
    for d in OFFSETS:
        x=case_row(f"D5/{d:+d}ms",k,truth,mask) if d else baseline[k].copy()
        x.update(dt_ms=d,variance_reduction_factor=baseline[k]["final_s"][0]/x["final_s"][0])
        rows.append(x)
    result["D5"]=rows
    return result
