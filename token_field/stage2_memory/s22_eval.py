"""Session-qualified Hilti oracle, fixed first-session gauge, and S2-2 readout."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from . import probe, score
from .s21_memory import centres, eligible, retrieval
from .s22_inputs import ARMS, EVENTS, READING, SESSIONS

PAIRS = ["E1/Jul","E2/Dec1","E3/Dec2","E4/Dec2"]
# Report the named five and both possible sixes before any outcome is selected.
EVENT_SETS = {
    "six_excluding_shared_July_prefix": (PAIRS+["E5/Dec1","E5/Dec2"],5),
    "literal_named_five": (PAIRS+["E5/Dec2"],4),
    "six_including_shared_July_prefix": (PAIRS+["E5/Jul","E5/Dec2"],5),
}


def session_truth(s, meta):
    date,run=SESSIONS[s]
    table=np.loadtxt(probe.HILTI/f"groundtruth_all/floor_6_{date}_run_{run}.txt")
    times=np.asarray(meta[s]["stamps_ns"],dtype=np.float64)/1e9
    valid=(times>=table[0,0])&(times<=table[-1,0])
    now=times[valid]
    calib,rect=probe.calibration()
    extrinsic=np.array(calib["cam0"]["T_cam_imu"]) @ np.linalg.inv(calib["cam1"]["T_cam_imu"])
    rect_inv=np.eye(4); rect_inv[:3,:3]=rect.T
    world=np.tile(np.eye(4),(len(now),1,1))
    world[:,:3,:3]=Slerp(table[:,0],Rotation.from_quat(table[:,4:8]))(now).as_matrix()
    world[:,:3,3]=np.stack([np.interp(now,table[:,0],table[:,i]) for i in (1,2,3)],axis=1)
    result=np.full((len(times),4,4),np.nan)
    result[valid]=world @ extrinsic @ rect_inv
    return result


def reference(sessions,meta):
    return np.concatenate([session_truth(s,meta) for s in sessions])


def oracle_ids(sessions,meta):
    # The only GT-derived object crossing into inference goes exclusively to O.
    return retrieval(reference(sessions,meta),oracle=True)[0]


def scoring(p,g,labels,local,sessions):
    valid=np.isfinite(g).all(axis=(1,2))
    first=(labels==sessions[0])&valid
    gauge=score.fit(p[first],g[first]); aligned=score.apply(p,gauge)
    values={}
    for s in sessions[1:]:
        mask=(labels==s)&valid
        values[s]={}
        for name,cond in (("all",mask),("after64",mask&(local>=64))):
            values[s][name]=score.segment(aligned[cond],g[cond])
    return dict(gauge=gauge,alignment_session=sessions[0],alignment_pose_count=int(first.sum()),scored=values)


def verdict(events):
    decisions={}
    for key,(names,minimum) in EVENT_SETS.items():
        decisions[key]={"events":names,"win_requirement":minimum}
        for arm in ("R-merge72","O"):
            delta=[]
            for name in names:
                e,s=name.split("/")
                values=events[e]["arms"]
                base=values["D"]["scored"][s]["all"]["rmse_m"]
                value=values[arm]["scored"][s]["all"]["rmse_m"]
                delta.append(float(100*(base-value)/base))
            wins=sum(d>0 for d in delta); median=float(np.median(delta))
            decisions[key][arm]=dict(reductions_pct=delta,wins=wins,median_reduction_pct=median,
                                     replicates=wins>=minimum and median>=5.)
    return decisions


def evaluate_event(out,stage,e,meta):
    sessions=EVENTS[e]; truth=reference(sessions,meta)
    labels=np.repeat(list(sessions),[meta[s]["frames"] for s in sessions])
    local=np.concatenate([np.arange(meta[s]["frames"]) for s in sessions])
    xyz=truth[:,:3,3]
    gc=centres(xyz,eligible(len(truth)-1))
    arms={}
    for a in ARMS:
        with np.load(out/f"{e}_{a}.npz") as f:
            p=f["poses"]; choice=f["selection"]
        if a=="D":
            assert np.all(choice==-1)
            base=p; ids,dc=retrieval(base); oids,_=retrieval(truth,True)
        else:
            np.testing.assert_array_equal(p[:87],base[:87])
            np.testing.assert_array_equal(choice,oids if a=="O" else ids)
        arms[a]=scoring(p,truth,labels,local,sessions)
        arms[a]["runtime"]=json.loads((out/f"{e}_{a}.json").read_text())
    with (stage/f"{e}_retrieval.jsonl").open("w") as f:
        for t,s in enumerate(labels):
            rec=dict(t=t,session=str(s),session_index=int(local[t]),sensor_index=meta[s]["sensor_indices"][local[t]],
                     stamp_ns=meta[s]["stamps_ns"][local[t]],eligible_count=eligible(t))
            for name,choices in (("R",ids),("O",oids)):
                j=int(choices[t])
                first=8+16*j; last=first+15
                dist=float(np.linalg.norm(xyz[t]-gc[j])) if j>=0 and np.isfinite(xyz[t]).all() and np.isfinite(gc[j]).all() else None
                rec[name]=dict(submap=j if j>=0 else None,first=first if j>=0 else None,last=last if j>=0 else None,
                    source_sessions=list(dict.fromkeys(labels[first:last+1].tolist())) if j>=0 else [],
                    gt_centroid_distance_m=dist)
                if j>=0 and name=="R":
                    rec[name]["D_key_distance_model_units"]=float(np.linalg.norm(base[t-1,:3,3]-dc[j]))
            f.write(json.dumps(rec,allow_nan=False)+"\n")
    return dict(sessions=sessions,frames=len(labels),arms=arms,retrieval_log=f"{e}_retrieval.jsonl",
                all_R_compressed_choices_match_raw=True)


def publish(out,stage,meta,stack):
    from .s22_tables import tables
    events={e:evaluate_event(out,stage,e,meta) for e in EVENTS}
    decisions=verdict(events)
    protocol=json.loads((Path(__file__).resolve().parents[2]/"fixtures/s22_rule.json").read_text())
    report=dict(reading=READING,protocol=protocol,execution=stack,events=events,decisions=decisions,
                inference_inputs={s:{k:v for k,v in x.items() if k not in ("stamps_ns","sensor_indices")} for s,x in meta.items()},
                coverage={s:int(np.isfinite(session_truth(s,meta)).all(axis=(1,2)).sum()) for s in SESSIONS},
                ttt="Closed as negative for the S2-1 formulation; no TTT arms or value fits.")
    (stage/"s22_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    (stage/"s22_summary.md").write_text(tables(report))
