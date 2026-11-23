"""Update the retrieved place after a verified return, then localize subsequent RGB/laser observations against it."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from loop_backend import PoseGraph, descriptor, loop_candidate, retrieve
from replay import K, Route, load_model, restore, image_input
from registration import register, Surface
from validate_motion import LaserWitness, committed_frames
from read_place import fit_place
from dpt_weights import snapshot
from source_token import SourceTokens
from observations import BMeasurements
from stream import depth, forward

ARMS = ("reference", "context", "shared8", "token", "head")


def event_maps(model, initial, route, poses, a, b, dest):
    indices = [a, a + 1, a + 2, b - 1, b]
    assert indices == sorted(set(indices)) and len(poses) == b + 1
    rgb = np.stack([route.image(0, j) for j in indices])
    scans = {k: route.scan(0, indices[k]) for k in (0, 1, 4)}
    positions = [poses[j] for j in indices]
    try:
        support = BMeasurements(rgb, K, positions, scans[4], 1.0)
    except AssertionError as exc:
        raise ValueError(
            "insufficient RGB or LiDAR observations at the verified return"
        ) from exc
    if not (~support.lidar_hold).any() or not all(
        any((pair[-1] == hold).any() for pair in support.pairs)
        for hold in (False, True)
    ):
        raise ValueError("insufficient rays for both halves of the return observation")
    try:
        src, cache, counter, updates, head, scale, notes, edits = fit_place(
            model, initial, (rgb, K, positions, scans)
        )
    except AssertionError as exc:
        if (
            exc.args
            and isinstance(exc.args[0], list)
            and len(exc.args[0]) == 2
            and min(exc.args[0]) == 0
        ):
            raise ValueError("insufficient gradient for the return write") from exc
        raise
    assert counter == 5, f"Expected 5 live context frames, found {counter}"
    del cache, updates, src
    m = model.aggregator
    inp = image_input(rgb)
    surfaces = {k: {} for k in ARMS[1:]}
    written = {}
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "edits.npz", **edits)
    try:
        with torch.no_grad():
            for arm in ARMS[1:]:
                model.clean_kv_cache()
                original = SourceTokens()
                original.capture(model, inp[:, :2])
                raw = original.tokens
                delta = (
                    torch.from_numpy(edits[arm + "_delta"])
                    if arm in ("token", "shared8")
                    else None
                )

                def edit(module, args):
                    assert torch.equal(raw, args[0]), (
                        "The archived two-view token input did not reproduce"
                    )
                    if delta is None:
                        return None
                    shaped = args[0].reshape(1, 2, -1, raw.shape[-1]).clone()
                    shaped[:, :, original.offset :] += delta
                    return (shaped.reshape_as(args[0]),)

                # Both A and B are read after the same event and in the same metric frame.
                # B uses a precise reconstruction of the pre-B cache used by fit_place.
                model.clean_kv_cache()
                hook = original.attn.qkv.register_forward_pre_hook(edit)
                try:
                    old, _ = model._aggregate_features(
                        inp[:, :2], num_frame_for_scale=2, num_frame_per_block=2
                    )
                finally:
                    hook.remove()
                frozen_layers = [x[:, :1] for x in old]
                model.clean_kv_cache()
                original.capture(model, inp[:, :2])
                for n in (2, 3):
                    forward(model, inp[:, n : n + 1])
                before = dict(m.kv_cache)
                if delta is not None:
                    m.kv_cache = {**before, **original.project(before, delta)}
                current, _ = forward(model, inp[:, 4:5], True)
                if arm == "head":
                    model.depth_head.load_state_dict(head)
                depths = {}
                for j, layers, scan, image in (
                    (a, frozen_layers, scans[0], inp[:, :1]),
                    (b, current.layers, scans[4], inp[:, 4:5]),
                ):
                    z = depth(model, layers, image)[0].numpy() * scale
                    surfaces[arm][j] = Surface.decode(j, z, scan, K)
                    depths[j] = z
                model.depth_head.load_state_dict(initial)
                written[arm] = depths
            changes = {
                k: [
                    float(np.abs(written[k][j] - written["context"][j]).mean())
                    for j in (a, b)
                ]
                for k in ARMS[1:]
            }
            np.savez_compressed(
                dest / "surfaces.npz",
                **{f"{k}_{j}": z for k, dd in written.items() for j, z in dd.items()},
            )
            record = dict(
                indices=indices,
                anchor=a,
                frame=b,
                scale=scale,
                notes=notes,
                mean_abs_change_A_B_m=changes,
            )
            (dest / "write.json").write_text(json.dumps(record, allow_nan=False))
            return surfaces, record
    finally:
        model.depth_head.requires_grad_(False)
        model.depth_head.load_state_dict(initial)
        model.clean_kv_cache()


def run(source, out, follow, bank):
    out.mkdir(parents=True, exist_ok=True)
    route = Route()
    laser = LaserWitness(route)
    torch.set_num_threads(8)
    model = load_model()
    initial = snapshot(model.depth_head)
    times = route.times[0]
    fast = route.cw[0]
    original = {}
    edits = {k: {} for k in ARMS}
    graph = {k: PoseGraph(fast[0]) for k in ARMS}
    online = {}
    for k, g in graph.items():
        g.extend(fast[1], times[1] - times[0], None)
        online[k] = list(g.poses)
    keys = {}
    events, logs = [], []
    last = -1e6

    @lru_cache(maxsize=20)
    def decode(name):
        return restore(model, source / "maps" / name)[0]

    for row in committed_frames(source, follow):
        i = row["frame"]
        dt = times[i] - times[i - 1]
        inc = np.linalg.inv(fast[i - 1]) @ fast[i]
        scan = route.scan(0, i)
        entry = row["maps"].get(bank)
        fixed = row["maps"].get("frozen")
        desc = descriptor(source / "maps" / fixed["file"]) if fixed else None
        shortlist = []
        if desc is not None and i % 4 == 0 and times[i] - last >= 8:
            shortlist = retrieve(keys, desc, i, times, route.p)
        prefix = not events
        refs = sorted(original)[-3:]
        trigger = None
        for arm, g in graph.items():
            past = edits[arm]

            def read(j):
                return past[j] if j in past else decode(original[j])

            if arm == "reference" or not prefix:
                prior = g.poses[-1] @ inc
                cand, info = register(
                    route,
                    i,
                    K,
                    [read(j) for j in refs],
                    g.poses,
                    prior,
                    scan,
                    ("rgb", "lidar"),
                )
                accepted, check = (
                    laser.validate(i, refs, g.poses, prior, cand)
                    if info["accepted"]
                    else (False, {})
                )
                observation = None
                if events and any(
                    e.get("notes") and (e["anchor"] in refs or e["frame"] in refs)
                    for e in events
                ):
                    observation = dict(
                        reason=info["reason"],
                        old_frames=refs,
                        previous=g.poses[-1].tolist(),
                        prior=prior.tolist(),
                        proposal=cand.tolist(),
                        witness=check,
                    )
                local = cand if accepted else prior
                ranking = (
                    shortlist
                    if arm == "reference"
                    else ([trigger] if trigger is not None else [])
                )
                factor, proof = (
                    loop_candidate(route, i, ranking, read, g.poses, local, laser)
                    if ranking
                    else (None, [])
                )
                if arm == "reference" and factor:
                    trigger = factor[0]
                    last = times[i]
            online[arm].append(g.extend(local, dt, factor))
            logs.append(
                dict(
                    frame=i,
                    arm=arm,
                    local_accepted=bool(accepted),
                    edited_local_refs=[j for j in refs if j in past],
                    loop_anchor=factor[0] if factor is not None else None,
                    proof=proof,
                    observation=observation,
                )
            )
        if desc is not None:
            keys[i] = desc
        for e in (row.get("revisions", {}).get(bank), entry):
            if e is not None:
                original[e.get("frame", i)] = e["file"]
        if trigger is not None:
            # All interventions receive the same verified place and reference-branch B pose.
            # Candidate fitting and graph updates above use only maps committed before B.
            try:
                maps, note = event_maps(
                    model,
                    initial,
                    route,
                    graph["reference"].poses,
                    trigger,
                    i,
                    out / f"return-{i:03d}",
                )
            except ValueError as exc:
                if "insufficient" not in str(exc) and "Empty RGB" not in str(exc):
                    raise
                note = dict(anchor=trigger, frame=i, skipped=str(exc))
            else:
                for arm, updated in maps.items():
                    edits[arm].update(updated)
            events.append(note)
            print("verified return", trigger, i, flush=True)
        if i % 32 == 0:
            print("return replay", i, len(events), flush=True)
    np.savez_compressed(
        out / "tracks.npz",
        time=times[: len(online["reference"])],
        **online,
        **{k + "_final": g.poses for k, g in graph.items()},
    )
    (out / "events.json").write_text(json.dumps(events, allow_nan=False))
    (out / "trace.json").write_text(json.dumps(logs, allow_nan=False))


def next_query(out):
    route = Route()
    witness = LaserWitness(route)
    event = json.loads((out / "write.json").read_text())
    a, b = event["anchor"], event["frame"]
    c = b + 1
    fast = route.cw[0]
    matches = [
        sum(len(route.match(cam, c, 0, j)[0]) for j in (a, b))
        for cam in range(len(route.cw))
    ]
    best_cam = int(np.argmax(matches))

    def solve_view(cam):
        prior = route.cw[cam, c]
        to_zero = np.linalg.inv(prior) @ fast[c]

        class QueryView:
            def match(self, target_camera, i, source_camera, j):
                assert target_camera == source_camera == 0 and i == c
                return route.match(cam, i, 0, j)

        query = QueryView()
        candidates = {}
        with np.load(out / "surfaces.npz") as data:
            for arm in ARMS[1:]:
                refs = [
                    Surface.decode(j, data[f"{arm}_{j}"], route.scan(0, j), K)
                    for j in (a, b)
                ]
                pose, note = register(
                    query, c, K, refs, fast, prior, route.scan(cam, c), ("rgb", "lidar")
                )
                ok, extra = (
                    witness.validate(c, [a, b], fast, fast[c], pose @ to_zero)
                    if note["accepted"]
                    else (False, {})
                )
                candidates[arm] = dict(
                    raw=pose.tolist(),
                    guarded=(pose if ok else prior).tolist(),
                    registration=note,
                    witness=extra,
                )
        return dict(
            camera=cam,
            query_time=float(route.times[cam, c]),
            prior=prior.tolist(),
            candidates=candidates,
        )

    outdata = dict(
        anchor=a,
        write_at=b,
        query=c,
        anchor_pose=fast[b].tolist(),
        matches=matches,
        **solve_view(0),
    )
    outdata["strongest_overlap"] = (
        solve_view(best_cam)
        if best_cam
        else {k: outdata[k] for k in ("camera", "query_time", "prior", "candidates")}
    )
    (out / "next-query.json").write_text(json.dumps(outdata, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--follow", action="store_true")
    p.add_argument("--bank", choices=("frozen", "local8"), default="frozen")
    p.add_argument("--pair", type=int, nargs=2, metavar=("A", "B"))
    p.add_argument("--read-pair", action="store_true")
    a = p.parse_args()
    if a.read_pair:
        next_query(a.out)
    elif a.pair:
        route = Route()
        torch.set_num_threads(8)
        model = load_model()
        j, i = a.pair
        _, note = event_maps(
            model, snapshot(model.depth_head), route, route.cw[0, : i + 1], j, i, a.out
        )
        print(note["mean_abs_change_A_B_m"], flush=True)
    else:
        run(a.source, a.out, a.follow, a.bank)
