"""Check whether including the six whitened bias-walk rows changes the dynamics result."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

root=Path(__file__).resolve().parents[2]
out=root/"runs/stage1-diag2-20261128/round2"
archive=root/"runs/stage1-diag-20261128/D2/oq01_A1_64r.windows.jsonl"
with (out/"D5_dt0_windows.csv").open() as f:
    trace=list(csv.DictReader(f))
logs=[json.loads(line) for line in archive.read_text().splitlines()]
assert len(trace)==len(logs)
energy=np.array([row["energy"][:2] for row in logs])
used=np.array([row["used"][:2] for row in logs])
current=np.diff(energy,axis=0,prepend=np.zeros((1,2)))/used
assert np.allclose(current[:,0],[float(w["whitened_energy"]) for w in trace],atol=0,rtol=0)
selected=np.array([int(w["active_edges"])>0 for w in trace])
total=current[selected].sum(axis=1)
stats={}
for k in ("gyro","acc","abs_acc_minus_g"):
    x=np.array([float(w[k]) for w,use in zip(trace,selected) if use])
    stats[k]=dict(pearson=float(np.corrcoef(total,x)[0,1]),spearman=float(spearmanr(total,x).statistic))
result=dict(usable_windows=int(selected.sum()),motion_correlations=stats,
            sum_kin_energy=float(current[:,0].sum()),sum_bias_energy=float(current[:,1].sum()),
            bias_energy_fraction=float(current[:,1].sum()/current.sum()),
            method="Sum the kinetic and bias increments in cumulative nominal energy after division by their respective used variances.")
with (out/"D5_all_imu_energy.json").open("x") as f:
    json.dump(result,f,indent=2,allow_nan=False)
print(result)
