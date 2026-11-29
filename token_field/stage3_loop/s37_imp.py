"""Compare the frozen dev ablations on the identical OQ02 evaluation support."""
import json
import numpy as np
from s37_graph import ARMS, OUT, S36, guard, save, d2_path
from s37_jump import csv_write
from token_field.oq02.evaluate import metric, reference, SEQ


def main():
    guard()
    old=json.loads((S36/"dev_results.json").read_text())["routes"]["oq02"]
    rows=[]
    for r in (64,16,8,4,0):
        with np.load(d2_path("oq02",r)) as z:
            D2,live,t=z["map"],z["live"],z["t"]
        gt,valid=reference(SEQ/"processed/trajectory/gt-tum.txt",t)
        for arm in ("d2_map","d2_live",*ARMS):
            events=[]
            if arm in ARMS:
                with np.load(OUT/f"dev_{arm}_{r}r.npz") as z:
                    np.testing.assert_array_equal(t,z["t"])
                    P=z["map"]
                events=json.loads((OUT/f"dev_{arm}_{r}r_events.json").read_text())["events"]
            else:P=D2 if arm=="d2_map" else live
            m=metric(P[valid],gt[valid])
            row=dict(study="dev",route="oq02",ring=r,arm=arm,privileged=(arm=="gt_prior_PRIVILEGED"),
                     n_frames=int(valid.sum()),within=sum(e["source"]=="oq02" for e in events),
                     cross=sum(e["source"]=="oq01" for e in events),ate_m=m["rigid_ate_m"],
                     rpe10_m=m["rpe10"]["m"],rpe10_deg=m["rpe10"]["deg"],rpe10_n=m["rpe10"]["n"])
            rows.append(row)
            if arm in ("d2_map","as_is"):
                ref=old[str(r)]["d2" if arm=="d2_map" else "corrected"]
                np.testing.assert_allclose([row["ate_m"],row["rpe10_m"],row["rpe10_deg"]],
                                           [ref["rigid_ate_m"],ref["rpe10"]["m"],ref["rpe10"]["deg"]],rtol=1e-12)
    csv_write("dev_error_import.csv",rows)
    print("dev graph comparison",len(rows),"rows")


if __name__=="__main__":main()
