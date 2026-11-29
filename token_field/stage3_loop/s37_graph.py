"""S3-7 dev correction counterfactuals using the unchanged S3-6 solver."""
from pathlib import Path
import json
import sys
import numpy as np
from s36_replay import OUT as S36, check_manifest
from dev_common import RUN, guard, save
from token_field.oq02.evaluate import reference
from token_field.oq02.multigraph import solve
from token_field.stage3_loop.s32_pgo import invT
from token_field.stage3_loop.verify_inputs import S32, d2_path

OUT = RUN / "s37-pgo-diag-dev-20261129"
ARMS = ("as_is", "gt_prior_PRIVILEGED", "joint_free", "within_only")


def write_arrays(path, **values):
    guard()
    with path.open("xb") as f:
        np.savez_compressed(f, **values)


def rel_edges(poses):
    return invT(poses[:-1]) @ poses[1:]


def run(ring, arm):
    guard()
    assert arm in ARMS
    check_manifest(S36 / "dev_delivery.sha256")
    with np.load(d2_path("oq02", ring)) as z:
        raw, base, Z, cov, times = (z[k] for k in ("live", "map", "odom_Z", "odom_cov", "t"))
    with np.load(d2_path("oq01", ring)) as z:
        prior, prior_t = z["map"], z["t"]
        if arm == "joint_free":
            prior_live = z["live"]
    edges = [q["winner"] for q in json.loads((S36/f"oq02/{ring}r.queries.json").read_text())
             if q["winner"]["accepted"]]
    if arm == "within_only":
        edges = [e for e in edges if e["route"] == "oq02"]
    if arm == "gt_prior_PRIVILEGED" and edges:
        gt, valid = reference(RUN/"long-oxford/raw/gt-tum.txt", prior_t)
        assert valid[0] and all(valid[e["old"]] for e in edges if e["route"]=="oq01")
        prior = invT(gt[0]) @ gt
    if arm == "joint_free" and edges:
        with np.load(S32/f"oq01_A1_{ring}r.odom.npz") as z:
            prior_Z, prior_cov = z["Z"], z["cov"]
        assert len(prior_Z)==len(prior)-1==len(prior_cov)
        np.testing.assert_allclose(prior_Z, rel_edges(prior_live), atol=1e-11, rtol=0)
        prior = invT(prior[0]) @ prior
        prior[0] = np.eye(4)
    scheduled = {e["query"]:e for e in edges}
    Q = np.eye(4)
    B = None
    history, published, active, events = [], [], [], []
    pre_rel, post_rel = [], []
    for q, P in enumerate(raw):
        history.append(Q @ P)
        if q in scheduled:
            guard()
            e = scheduled[q]
            active.append(e)
            H = np.asarray(history)
            if arm=="as_is":
                pre_rel.append(rel_edges(H))
            if e["route"] == "oq01" and B is None:
                B = H[-1] @ invT(np.asarray(e["T"])) @ invT(prior[e["old"]])
            target_z = np.concatenate([Z[:q], np.array([x["T"] for x in active])])
            target_cov = np.concatenate([cov[:q], np.array([x["cov"] for x in active])])
            joint = arm=="joint_free" and B is not None
            if joint:
                # B embeds the fixed OQ01 gauge in the original public OQ02 chart.
                # All OQ01 nodes except node zero, and every OQ02 node, are free.
                m = len(prior)
                nodes = np.concatenate([prior, invT(B) @ H])
                src = [*range(m-1), *range(m,m+q)]
                dst = [*range(1,m), *range(m+1,m+q+1)]
                for x in active:
                    src.append(x["old"]+(0 if x["route"]=="oq01" else m))
                    dst.append(m+x["query"])
                offsets = np.broadcast_to(np.eye(4),(len(src),4,4))
                opt,info = solve(nodes,src,dst,offsets,np.concatenate([prior_Z,target_z]),
                                 np.concatenate([prior_cov,target_cov]))
                np.testing.assert_array_equal(opt[0],np.eye(4))
                prior = opt[:m]
                H = B @ opt[m:]
            else:
                src, dst = list(range(q)), list(range(1,q+1))
                offsets = [np.eye(4) for _ in range(q)]
                for x in active:
                    cross = x["route"]=="oq01"
                    src.append(q+1 if cross else x["old"])
                    dst.append(x["query"])
                    offsets.append(prior[x["old"]] if cross else np.eye(4))
                nodes = np.array(history+([] if B is None else [B]))
                opt,info = solve(nodes,src,dst,np.array(offsets),target_z,target_cov)
                if B is not None:
                    B = opt[-1]
                H = opt[:q+1]
            history = list(H)
            Q = H[-1] @ invT(P)
            assert info["final"] <= info["initial"]
            events.append(dict(query=q,old=e["old"],source=e["route"],active=len(active),
                               anchor=Q.tolist(),initial=info["initial"],final=info["final"],steps=info["steps"]))
            if arm=="as_is":
                post_rel.append(rel_edges(H))
        published.append(history[-1])
    live = np.array(published)
    mapped = np.array(history) if active else base
    if arm=="as_is" or not ring:
        with np.load(S36/f"oq02/{ring}r.npz") as s:
            np.testing.assert_array_equal(live,s["live"])
            np.testing.assert_array_equal(mapped,s["map"])
            np.testing.assert_array_equal(times,s["t"])
    if arm=="as_is":
        old=json.loads((S36/f"oq02/{ring}r.graph.json").read_text())
        assert [x["query"] for x in old]==[x["query"] for x in events]
        for x,y in zip(old,events):
            np.testing.assert_array_equal(x["anchor"],y["anchor"])
        write_arrays(OUT/f"dev_oq02_{ring}r_event_edges.npz", query=np.array([e["query"] for e in events],int),
                     before=np.concatenate(pre_rel) if events else np.empty((0,4,4)),
                     after=np.concatenate(post_rel) if events else np.empty((0,4,4)))
    extra = {"joint_oq01_final":prior, "oq01_to_public":B} if arm=="joint_free" and B is not None else {}
    write_arrays(OUT/f"dev_{arm}_{ring}r.npz", t=times, live=live, map=mapped, **extra)
    save(OUT/f"dev_{arm}_{ring}r_events.json",dict(study="dev",arm=arm,ring=ring,events=events))
    print("dev",ring,arm,len(events),"events",flush=True)


if __name__=="__main__":
    for arm in ARMS:
        run(int(sys.argv[1]),arm)
