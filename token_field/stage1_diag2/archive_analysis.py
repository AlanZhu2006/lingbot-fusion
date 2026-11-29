"""Post-hoc D5 raw dynamics and D6 scoring; neither function runs an estimator."""
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.stats import spearmanr
from round2 import ROOT, OUT, D2, run_stage1, assets

WORK = OUT / "round2"


def log_rows(folder,case):
    return [json.loads(line) for line in (folder / f"{case}.windows.jsonl").read_text().splitlines()]


def write_csv(path,rows):
    with path.open("x") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def left_integral(t,v,at):
    """Antiderivative of the same left-held raw samples used by preintegration."""
    assert t[0] <= at[0] and at[-1] <= t[-1]
    i = np.searchsorted(t,at,side="right") - 1
    cumulative = np.r_[0.,np.cumsum(np.diff(t)*v[:-1])]
    return cumulative[i] + (at-t[i])*v[i]


def active_windows(events,camera_times,spin_end):
    """Frame retention, spin retirement, and final flush from frozen replay.py."""
    cams = set(camera_times)
    spins = {t:i for i,t in enumerate(spin_end)}
    live_edges, chain, retained_cams = set(), [], []
    for n,t in enumerate(events):
        if n:
            live_edges.add(n)  # edge n spans events [n-1,n]
        chain.append(n)
        yield sorted(live_edges)
        gone = set()
        if t in spins:
            s = spins[t]
            if s:
                gone.update(k for k in chain[:-1] if events[k] not in cams)
            if s == 1:
                gone.add(0)
            chain = [n]
        if t in cams:
            retained_cams.append(n)
            if len(retained_cams)>assets.CFG.cameras_in_lag:
                gone.add(retained_cams.pop(0))
        live_edges.difference_update(gone | {k+1 for k in gone})
    if events[-1] not in cams:
        yield sorted(live_edges)


def kinetic_dynamics():
    case = "oq01_A1_64r"
    logs = log_rows(D2,case)
    with np.load(D2 / f"{case}.npz") as z:
        edges, cams, spins = z["imu_edge_times"], z["t"], z["spin_end"]
        departing_energy = np.sum(z["imu_whitened"][:, :9]**2,axis=1)
    events = np.r_[edges[0,0],edges[:,1]]
    assert np.array_equal(events[:-1],edges[:,0])
    logged = np.array([r["event"] for r in logs])
    assert np.array_equal([r["time"] for r in logs],events[logged])
    windows = list(active_windows(events,cams,spins))
    assert len(windows)==len(logs)
    imu = assets.load_oq01_imu()
    omega = np.linalg.norm(imu["gyr"],axis=1)
    acc = np.linalg.norm(imu["acc"],axis=1)
    signals = {"gyro":omega,"acc":acc,"abs_acc_minus_g":abs(acc-assets.CFG.gravity)}
    integrals = {k:np.diff(left_integral(imu["t"],v,events)) for k,v in signals.items()}
    intervals = np.diff(events)
    records = []
    previous_energy = previous_dof = 0.
    for log,active in zip(logs,windows):
        nominal = log["energy"][0]-previous_energy
        dof = log["redundancy"][0]-previous_dof
        previous_energy, previous_dof = log["energy"][0], log["redundancy"][0]
        slots = np.array(active,dtype=int)-1
        duration = intervals[slots].sum()
        if not active:
            assert nominal == dof == 0.
        current = nominal/log["used"][0]
        records.append(dict(event=log["event"],time_s=log["time"]-events[0],frame=log["frame"],
                            active_edges=len(active),active_duration_s=duration,
                            nominal_energy=nominal,whitened_energy=current,redundancy=dof,
                            whitened_energy_per_row=current/(9*len(active)) if active else None,
                            nominal_energy_per_row=nominal/(9*len(active)) if active else None,
                            s_kin_used=log["used"][0],s_kin=log["scale"][0],
                            **{k:(v[slots].sum()/duration if active else None) for k,v in integrals.items()}))
    # Edges that all retire before the next solve have an independent postfit
    # residual saved at precisely this weighting in the frozen trajectory NPZ.
    crosscheck = []
    for i,(active,future) in enumerate(zip(windows,windows[1:])):
        if active and set(active).isdisjoint(future):
            expected = departing_energy[np.array(active)-1].sum()
            crosscheck.append(abs(records[i]["whitened_energy"]-expected))
    assert crosscheck
    write_csv(WORK/"D5_dt0_windows.csv",records)
    valid = [r for r in records if r["active_edges"]]
    def vals(key):
        return np.array([r[key] for r in valid])
    associations, quartiles = {}, {}
    for motion in signals:
        x = vals(motion)
        associations[motion] = {}
        for ykey in ("whitened_energy","whitened_energy_per_row","nominal_energy","nominal_energy_per_row"):
            y = vals(ykey)
            associations[motion][ykey] = dict(pearson=float(np.corrcoef(x,y)[0,1]),
                                               spearman=float(spearmanr(x,y).statistic))
        bounds = np.quantile(x,[.25,.5,.75])
        groups = np.searchsorted(bounds,x)
        bins = []
        for i in range(4):
            mask = groups==i
            eng,red = vals("nominal_energy")[mask].sum(),vals("redundancy")[mask].sum()
            bins.append(dict(n=int(mask.sum()),mean_magnitude=x[mask].mean(),
                             nominal_energy_fraction=eng/previous_energy, redundancy_fraction=red/previous_dof,
                             variance_ratio=eng/red,density_multiplier=np.sqrt(eng/red)))
        quartiles[motion] = dict(quartile_boundaries=bounds.tolist(), bins=bins)
    take = [0,1,5,10,25,50,100,200,records[-1]["time_s"]]
    selected = [records[np.searchsorted([r["time_s"] for r in records],t,side="right")-1] for t in take]
    quarters = np.array_split(np.arange(len(records)),4)
    blocks = []
    for ix in quarters:
        subset=[records[i] for i in ix]
        e=sum(r["nominal_energy"] for r in subset)
        d=sum(r["redundancy"] for r in subset)
        blocks.append(dict(time_start_s=subset[0]["time_s"],time_end_s=subset[-1]["time_s"],
                           s_kin=e/d,sqrt_s_kin=np.sqrt(e/d)))
    assert np.isclose(sum(r["nominal_energy"] for r in records)/sum(r["redundancy"] for r in records),logs[-1]["scale"][0])
    return dict(case=case,windows=len(logs),usable_windows=len(valid),
                active_edge_counts={str(k):int(np.count_nonzero(vals("active_edges")==k)) for k in np.unique(vals("active_edges"))},
                retirement_check_windows=len(crosscheck),retirement_check_max_abs_energy_delta=max(crosscheck),
                trajectory_csv="round2/D5_dt0_windows.csv",scale_samples=selected,
                motion_correlations=associations,motion_quartiles=quartiles,successive_quarters=blocks)


def map_errors(P,G):
    x,y = P[:,:3,3],G[:,:3,3]
    a,b=x-x.mean(0),y-y.mean(0)
    u,_,vt=np.linalg.svd(a.T@b)
    R=(u*np.array([1.,1.,np.linalg.det(u@vt)]))@vt
    aligned=np.linalg.norm(a@R-b,axis=1)
    origin=np.linalg.norm((G[0]@np.linalg.inv(P[0])@P)[:,:3,3]-y,axis=1)
    return aligned,origin


def hilti_scoring():
    case="hilti_f6_run1_A8_0r"
    logs=log_rows(D2,case)
    ground,mask=run_stage1.truth("hilti_f6_run1")  # scoring only on frozen predictions
    assert mask.all() and len(ground)==len(logs)
    root_v2=ROOT/"runs/stage1-operator1-cpu-v2"
    models={}
    frame_rows=[dict(frame=i,exposure_s=r["time"]-logs[0]["time"],
                     **dict(zip(("s_kin","s_bias","s_lidar","s_vis"),r["scale"]))) for i,r in enumerate(logs)]
    for name,folder in (("v2",root_v2),("D2",D2)):
        row=json.loads((folder/f"{case}.json").read_text())
        with np.load(folder/f"{case}.npz") as z:
            t,release,P,eta=z["t"],z["map_release_t"],z["map"],z["map_eta"]
        aligned,origin=map_errors(P,ground)
        assert abs(np.sqrt(np.mean(aligned**2))-row["map"]["rigid_ate_m"])<1e-10
        for i,r in enumerate(frame_rows):
            r.update(map_release_s=release[i]-t[0])
            r.update({name+"_rigid_error_m":aligned[i],name+"_first_pose_error_m":origin[i],name+"_map_eta":eta[i]})
        models[name]=dict(live=row["live"],map=row["map"],wall_s=row["elapsed_s"],
                          final_scales=logs[-1]["scale"] if name=="D2" else [1.]*4,
                          final_redundancy=logs[-1]["redundancy"] if name=="D2" else None)
    write_csv(WORK/"D6_hilti_frames.csv",frame_rows)
    bands=[]
    delta=np.array([r["D2_rigid_error_m"]**2-r["v2_rigid_error_m"]**2 for r in frame_rows])
    for ix in np.array_split(np.arange(len(frame_rows)),4):
        subset=[frame_rows[i] for i in ix]
        band=dict(first=int(ix[0]),last=int(ix[-1]),start_s=subset[0]["exposure_s"],
                  end_s=subset[-1]["exposure_s"],excess_sse_fraction=delta[ix].sum()/delta.sum())
        for name in models:
            for kind in ("rigid","first_pose"):
                band[f"{name}_{kind}_rmse_m"]=np.sqrt(np.mean([r[f"{name}_{kind}_error_m"]**2 for r in subset]))
        bands.append(band)
    return dict(models=models,bands=bands,trace_csv="round2/D6_hilti_frames.csv",
                scale_samples=[frame_rows[i] for i in (0,1,2,4,8,16,32,54,109,164,218)])


if __name__=="__main__":
    assert json.loads((OUT/"control_lingbotenv/control_check.json").read_text())["permitted"]
    for name,fn in (("D5_dt0_dynamics",kinetic_dynamics),("D6_hilti",hilti_scoring)):
        with (WORK/f"{name}.json").open("x") as f:
            json.dump(fn(),f,indent=2,allow_nan=False)
