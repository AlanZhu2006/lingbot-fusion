"""S3-8 causal graph replay and map/odometry publication; no evaluator inputs."""
from pathlib import Path
import json
import sys
import numpy as np
from s36_replay import OUT as S36, MANIFEST as VERIFIER, check_manifest
from dev_common import ROOT, RUN, guard, save
from token_field.stage3_loop.s32_pgo import invT
from token_field.stage3_loop.verify_inputs import S32, d2_path
from s38_kernel import multi, single

OUT = RUN / "s38-pgo-v2-dev-20261129"
S37 = RUN / "s37-pgo-diag-dev-20261129"
SEAL = OUT / "operator3_v2_a2.sha256"
ARMS = ("A0", "A1", "A2")
RINGS = (64, 16, 8, 4)


def read(path):
    return json.loads(path.read_text())


def emit(session, ring, arm, t, live, mapped, transforms, releases, events, **extra):
    guard()
    np.testing.assert_allclose(transforms @ live, releases, rtol=0, atol=1e-11)
    changed = np.flatnonzero(np.any(np.diff(transforms, axis=0) != 0, axis=(1,2))) + 1
    assert set(changed).issubset(e["query"] for e in events)
    # The final published pose and the retrospective map agree at the last frame.
    np.testing.assert_allclose(releases[-1], mapped[-1], rtol=0, atol=1e-11)
    name = f"dev_{session}_{ring}r_{arm}"
    with (OUT / (name+".npz")).open("xb") as f:
        np.savez_compressed(f, t=t, live=live, map=mapped, map_from_odom=transforms,
                            map_pose_at_release=releases, **extra)
    save(OUT / (name+"_events.json"), dict(study="dev", route=session, ring=ring, arm=arm, events=events))


def run_current(ring, arm, evidence):
    joint = arm != "A0"
    gaussian = arm == "A2"
    with np.load(d2_path("oq02",ring)) as z:
        raw, t, Z, cov = (z[k] for k in ("live","t","odom_Z","odom_cov"))
    with np.load(d2_path("oq01",ring)) as z:
        prior = z["map"]
    if joint:
        prior = invT(prior[0]) @ prior
        prior[0] = np.eye(4)
        with np.load(S32/f"oq01_A1_{ring}r.odom.npz") as z:
            prior_Z, prior_cov = z["Z"], z["cov"]
    edges = {}
    for q in read(S36/f"oq02/{ring}r.queries.json"):
        e = q["winner"]
        tag = f"{e['route']}_{e['old']}-oq02_{e['query']}-{ring}r"
        assert evidence[tag]["accepted"] == e["accepted"] == (evidence[tag]["total_log_bf"] > 0)
        if e["accepted"]:
            edges[q["query"]] = e
    # Each dev joint graph is connected from the first OQ02 publication.
    assert edges[0]["route"] == "oq01"
    Q = np.eye(4)
    B = None
    public_to_map = np.eye(4)
    history, active, events = [], [], []
    transforms, public_releases = [], []
    for q, pose in enumerate(raw):
        history.append(Q @ pose)
        if q in edges:
            guard()
            e = edges[q]
            active.append(e)
            H = np.asarray(history)
            if e["route"] == "oq01" and B is None:
                B = H[-1] @ invT(np.asarray(e["T"])) @ invT(prior[e["old"]])
                if joint:
                    public_to_map = invT(B)
            measurements = np.concatenate([Z[:q], np.array([x["T"] for x in active])])
            covariance = np.concatenate([cov[:q], np.array([x["cov"] for x in active])])
            if joint:
                m = len(prior)
                nodes = np.concatenate([prior, public_to_map @ H])
                source = [*range(m-1), *range(m,m+q)]
                target = [*range(1,m), *range(m+1,m+q+1)]
                odometry_count = len(source)
                for x in active:
                    source.append(x["old"] + (0 if x["route"]=="oq01" else m))
                    target.append(m+x["query"])
                offsets = np.broadcast_to(np.eye(4), (len(source),4,4))
                opt, info = multi(nodes, source, target, offsets, np.concatenate([prior_Z, measurements]),
                                  np.concatenate([prior_cov, covariance]), odometry_count, gaussian)
                prior = opt[:m]
                np.testing.assert_array_equal(prior[0], np.eye(4))
                H = B @ opt[m:]
            else:
                source, target = list(range(q)), list(range(1,q+1))
                odometry_count = q
                offsets = [np.eye(4) for _ in range(q)]
                for x in active:
                    cross = x["route"] == "oq01"
                    source.append(q+1 if cross else x["old"])
                    target.append(x["query"])
                    offsets.append(prior[x["old"]] if cross else np.eye(4))
                nodes = np.array(history+([] if B is None else [B]))
                opt, info = multi(nodes, source, target, np.array(offsets), measurements, covariance,
                                  odometry_count, False)
                if B is not None:
                    B = opt[-1]
                H = opt[:q+1]
            history = list(H)
            Q = H[-1] @ invT(pose)
            assert info["final"] <= info["initial"]
            events.append(dict(source=e["route"],old=e["old"],query=q,odometry_edges=odometry_count,
                               loop_edges=len(active),**info))
        transforms.append(public_to_map @ Q)
        public_releases.append(history[-1])
    public_map = np.array(history)
    public_releases = np.array(public_releases)
    ref = S36/f"oq02/{ring}r.npz" if arm=="A0" else S37/f"dev_joint_free_{ring}r.npz"
    if arm != "A2":
        with np.load(ref) as z:
            np.testing.assert_array_equal(public_map, z["map"])
            np.testing.assert_array_equal(public_releases, z["live"])
            if joint:
                np.testing.assert_array_equal(prior, z["joint_oq01_final"])
    extra = {"joint_oq01_map":prior,"s37_public_from_map":B} if joint else {}
    emit("oq02",ring,arm,t,raw,public_to_map @ public_map,np.array(transforms),
         public_to_map @ public_releases,events,**extra)


def run_single(ring, arm, evidence):
    label = f"oq01_A1_{ring}r"
    decision = read(S36/f"oq01/{ring}r.graph.json")
    measured = read(S32/f"{label}.graph.json")
    old,q = decision["old"],decision["query"]
    assert (old,q) == (36,300)
    assert decision["accepted"] == evidence[decision["id"]]["accepted"] == (decision["dev_log_bf"]>0)
    assert decision["accepted"]
    with np.load(d2_path("oq01",ring)) as z:
        raw,t,chart = z["live"],z["t"],z["camera0_from_initial_chart"]
    with np.load(S32/f"{label}.odom.npz") as z:
        native, Z, cov = z["native_live"],z["Z"],z["cov"]
    np.testing.assert_array_equal(chart @ native,raw)
    measurements = np.concatenate([Z[:q], np.array(measured["loop_pose"])[None]])
    covariances = np.concatenate([cov[:q], np.array(measured["loop_cov_right"])[None]])
    opt, info = single(native[:q+1],measurements,covariances,old,arm=="A2")
    np.testing.assert_array_equal(opt[0],native[0])
    Q = opt[-1] @ invT(native[q])
    mapped = chart @ np.concatenate([opt,Q @ native[q+1:]])
    transforms = np.repeat(np.eye(4)[None],len(t),axis=0)
    transforms[q:] = chart @ Q @ invT(chart)
    releases = raw.copy()
    releases[q:] = chart @ (Q @ native[q:])
    if arm != "A2":
        with np.load(S36/f"oq01/{ring}r.npz") as z:
            np.testing.assert_array_equal(mapped,z["map"])
            np.testing.assert_array_equal(releases,z["live"])
    assert info["objective_final"] <= info["objective_initial"]
    event = dict(source="oq01",old=old,query=q,odometry_edges=q,loop_edges=1,**info)
    emit("oq01",ring,arm,t,raw,mapped,transforms,releases,[event])


def run(ring):
    guard()
    assert ring in RINGS
    for path in (SEAL,VERIFIER,S36/"dev_verifier_predictions.sha256",S36/"dev_delivery.sha256",S37/"dev_delivery.sha256"):
        check_manifest(path)
    evidence = {e["id"]:e for session in ("oq01","oq02")
                for e in read(S36/f"dev_point_{session}_{ring}r.json")["scores"]}
    for arm in ARMS:
        run_single(ring,arm,evidence)
        run_current(ring,arm,evidence)
        print("dev predictions",ring,arm,flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
