"""S2-1 evaluator and privileged oracle selector. Physical truth never enters regular readers."""
import json
from pathlib import Path
import numpy as np
from . import score
from .s21_memory import centres, eligible, retrieval

ARMS = ("D","R","O","R-merge72","R-merge18","R-ttt72","R-ttt18")
READING = """(1) Retrieval: R beats D on 36->300 AND does not worsen suffix RMSE by >5% -> place-conditioned memory is useful; if R fails but O succeeds -> the retrieval key is the bottleneck (next: metric pose from Operator 1 as key); if O also fails -> frozen LingBot cannot exploit even the right place passively (next: GCR-style revisable replay). (2) TTT vs explicit (only meaningful if R or O beats D): gap-closed = (E_merge - E_ttt)/(E_merge - E_R) per budget; TTT 'earns its place' if gap-closed >= 0.25 on 36->300 at both budgets and does not worsen Hilti July RMSE; report raw deltas always. Note n=1 revisit event per set: state that these are single-event diagnostics, not population claims."""


def truth(ds, fix):
    if ds=="oq01":
        with np.load(fix/"oq01_input.npz") as f:
            return score.oq_truth(f["ids"]),None
    with np.load(fix/"hilti_input.npz") as f:
        return score.hilti_truth(f["sessions"],f["stamps_ns"]),f["sessions"]


def oracle(ds,fix):
    g,_=truth(ds,fix)
    return retrieval(g,oracle=True)


def decisions(oq,hilti):
    d=oq["D"]
    qualifies={a:bool(oq[a]["closure_m"]<d["closure_m"] and oq[a]["rmse_m"]<=1.05*d["rmse_m"]) for a in ("R","O")}
    retrieval_branch=("place-conditioned memory is useful" if qualifies["R"] else
                      "retrieval key is the bottleneck" if qualifies["O"] else
                      "frozen LingBot cannot exploit even the right place passively")
    meaningful=min(oq[a]["closure_m"] for a in ("R","O"))<d["closure_m"]
    budgets={}
    for m in (72,18):
        merge,ttt=f"R-merge{m}",f"R-ttt{m}"
        metrics={}
        for key in ("closure_m","closure_deg","rmse_m"):
            numerator=oq[merge][key]-oq[ttt][key]
            denom=oq[merge][key]-oq["R"][key]
            metrics[key]=dict(merge_minus_ttt=numerator,merge_minus_R=denom,gap_closed=numerator/denom if denom else None)
        h=hilti[ttt]["B"]["rmse_m"]-hilti[merge]["B"]["rmse_m"]
        primary=metrics["closure_m"]
        budgets[str(m)]=dict(metrics=metrics,hilti_july_ttt_minus_merge=h,
                  meets_numeric_rule=bool(primary["gap_closed"] is not None and primary["gap_closed"]>=0.25 and h<=0))
    earn=all(b["meets_numeric_rule"] for b in budgets.values())
    return dict(qualifies=qualifies,retrieval_branch=retrieval_branch,meaningful=meaningful,budgets=budgets,
                ttt_branch=("not interpretable under the pre-declared gate" if not meaningful else
                            "TTT earns its place" if earn else "TTT does not earn its place"))


def build(out,fix,stack):
    result=dict(reading=READING,execution=stack,note="Single-event diagnostics, one revisit per set. Translation in metres is the primary 36->300 E; rotation is reported separately.")
    lines=["# S2-1 place-conditioned patch memory","",READING,"",
           "Each reader starts at frame 0 with its own live KV and camera bank. All retired payloads come from the common causal D writer. "
           "Nearest means Euclidean distance to a 16-frame centroid. Ties choose the earliest submap. "
           "The privileged O arm uses current-frame ground truth. Missing oracle query truth gives a native read, and source centroids average covered truth poses.",
           "", "E is closure translation in metres. The Hilti guard compares TTT with merge at the same budget. Rotation is secondary."]
    for ds in ("oq01","hilti"):
        g,sessions=truth(ds,fix)
        arms={}
        for a in ARMS:
            with np.load(out/f"{ds}_{a}.npz") as f:
                p=f["poses"]; idx=f["selection"]
            if a=="D":
                base=p
                expected_r,_=retrieval(p)
                expected_o,_=retrieval(g,True)
                gauge=score.fit(p[:72],g[:72]) if ds=="oq01" else None
            else:
                np.testing.assert_array_equal(p[:87],base[:87])
                np.testing.assert_array_equal(idx,expected_o if a=="O" else expected_r)
            meta=json.loads((out/f"{ds}_{a}.json").read_text())
            meta["score"]=score.oq_score(p,g,gauge) if ds=="oq01" else score.hilti_score(p,g,sessions)
            arms[a]=meta
        xyz=g[:,:3,3]; keys=centres(xyz,eligible(len(g)-1))
        records=[]
        for t in range(len(g)):
            row={"t":t,"eligible_submaps":eligible(t)}
            for a,sel in (("R",expected_r),("O",expected_o)):
                i=int(sel[t]); covered=i>=0 and np.isfinite(xyz[t]).all() and np.isfinite(keys[i]).all()
                row[a]=dict(submap=i if i>=0 else None,first=8+16*i if i>=0 else None,
                    last=23+16*i if i>=0 else None,gt_centroid_distance_m=float(np.linalg.norm(keys[i]-xyz[t])) if covered else None)
            records.append(row)
        (out/f"{ds}_retrieval.json").write_text(json.dumps(records,allow_nan=False)+"\n")
        result[ds]=dict(arms=arms,retrieval_log=f"{ds}_retrieval.json",submaps=eligible(len(g)-1))
        lines.extend(["",f"## {ds}",""])
        if ds=="oq01":
            lines+=["| Arm | 36→300 m / ° | Suffix RMSE m | RPE10 m / ° | Pairs | Serialized bytes incl. index |",
                    "|---|---:|---:|---:|---:|---:|"]
            for arm,m in arms.items():
                s=m["score"]
                lines.append(f"| {arm} | {s['closure_m']:.5f} / {s['closure_deg']:.4f} | {s['rmse_m']:.5f} | {s['rpe10_m']:.5f} / {s['rpe10_deg']:.4f} | {s['pairs']} | {m['bytes']['total']} |")
        else:
            lines+=["| Arm | Scope | A scale | Frames | RMSE m | RPE10 m / ° | Pairs | Serialized bytes incl. index |","|---|---|---:|---:|---:|---:|---:|---:|"]
            for arm,m in arms.items():
                for scope in ("B","B_after64"):
                    s=m["score"][scope]
                    lines.append(f"| {arm} | {scope} | {m['score']['gauge']['scale']:.5f} | {s['frames']} | {s['rmse_m']:.5f} | {s['rpe10_m']:.5f} / {s['rpe10_deg']:.4f} | {s['pairs']} | {m['bytes']['total']} |")
    decision=decisions(*[{a:v["score"] for a,v in result[ds]["arms"].items()} for ds in ("oq01","hilti")])
    result["decision"]=decision
    result["unit_checks"]=json.loads((out/"s21_checks.json").read_text())
    result["writer"]={ds:json.loads((out/f"{ds}_writer.json").read_text()) for ds in ("oq01","hilti")}
    lines+=["","## Decision","",decision["retrieval_branch"]+". "+decision["ttt_branch"]+".","",
            "| Slots | Merge − TTT closure (m) | Merge − R closure (m) | Gap closed | TTT − merge July RMSE (m) |","|---:|---:|---:|---:|---:|"]
    for m,b in decision["budgets"].items():
        x=b["metrics"]["closure_m"]
        lines.append(f"| {m} | {x['merge_minus_ttt']:+.6f} | {x['merge_minus_R']:+.6f} | {x['gap_closed']} | {b['hilti_july_ttt_minus_merge']:+.6f} |")
    lines+=["","## Writer and byte accounting","",
            "All 581 post-RoPE queries from frames f+1 through f+63 train page f. Each fit uses 36,603 rows per head. "
            "The teacher is exact raw-page attention with its historical live complement. K-means initializes on evenly spaced raw keys and stops at identical assignments. "
            "The FP32 design uses the default machine-rank cutoff max(rows,slots) × eps(FP32) × largest singular value. FP64 cross products and a symmetric eigensolve implement the minimum-norm pseudoinverse. "
            "Paired readers share the same BF16 keys and FP32 log-count file. Zero mass has log-count minus infinity.",
            "", "Byte counts use the actual binary file lengths of completed, wholly evicted submaps, including a three-FP64-coordinate centroid per submap. "
            "D's native live state is common and excluded. Solver state and teacher traces are transient. JSON records scratch file sizes, GPU peaks, per-frame choices, and paired held-out output errors.",
            "", "These are single-event diagnostics, with one revisit per set. The results do not estimate population performance."]
    (out/"s21_report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (out/"s21_summary.md").write_text("\n".join(lines)+"\n")
