"""Render the full event/session readout, retaining both full and post-window scores."""
from .s22_inputs import ARMS


def tables(r):
    lines=["# S2-2 explicit place memory on Hilti floor 6","",r["reading"],"",
           r["protocol"]["description"],"",
           "Each stream starts at frame 0. Each arm fits one Sim(3) on covered poses from the first session, then keeps that transform for all subsequent sessions. "
           "All stride-10 exposures enter the model even when truth is unavailable. The after-64 subset uses session-relative exposure index ≥64. Both RPE endpoints lie inside the scored subset.",
           "", "R, R-merge72 and R-merge18 use the same preceding-frame D key and complete 16-frame causal submaps. O is a privileged diagnostic using current-frame truth. "
           "TTT was closed as a negative for this formulation in S2-1. Its fits and arms are excluded.", ""]
    for e,event in r["events"].items():
        lines.extend([f"## {e} · {' → '.join(event['sessions'])}","",
            "| Session | Arm | Scope | Covered poses | RMSE (m) | RPE10 (m / °) | Pairs |",
            "|---|---|---|---:|---:|---:|---:|"])
        for session in event["sessions"][1:]:
            for arm in ARMS:
                for k in ("all","after64"):
                    s=event["arms"][arm]["scored"][session][k]
                    lines.append(f"| {session} | {arm} | {k} | {s['frames']} | {s['rmse_m']:.5f} | {s['rpe10_m']:.5f} / {s['rpe10_deg']:.4f} | {s['pairs']} |")
        lines.extend(["",f"Per-frame R and O retrievals, including GT centroid distances, are in [{e}_retrieval.jsonl]({e}_retrieval.jsonl). D has no historical selection. Both compressed arms use the logged R selection.",""])
    lines+=["## Replication decision","","| Event definition | Arm | Lower RMSE | Required wins | Median relative reduction | Branch |",
            "|---|---|---:|---:|---:|---|"]
    for key,x in r["decisions"].items():
        for a in ("R-merge72","O"):
            y=x[a]; n=len(x["events"])
            lines.append(f"| {key} | {a} | {y['wins']}/{n} | {x['win_requirement']} | {y['median_reduction_pct']:+.3f}% | {'replicates' if y['replicates'] else 'does not replicate'} |")
    lines+=["","Events share sessions. E5's July outcome repeats the June→July prefix of E1. "
            "The O-vs-D comparison tests the same win-count and median criteria with privileged retrieval.",""]
    return "\n".join(lines)
