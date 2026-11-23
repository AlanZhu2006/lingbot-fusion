"""At B write scene codes or decoder weights; at C recall the same place and solve a loop."""

import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "history_write"), str(ROOT)]
from stream import BLOCK, depth, forward, load_model  # noqa: E402
from fit import fit  # noqa: E402
from source_token import SourceTokens, TokenEditor  # noqa: E402
from observations import Address, BMeasurements, front_samples  # noqa: E402
from prepare import world, unproject  # noqa: E402
from dpt_weights import adapt_head, snapshot  # noqa: E402

OUT = ROOT / "runs/late-loop"


def tensor(x):
    return torch.from_numpy(x)


def fit_place(model, initial, obs):
    """No access to any image or range from the third visit in this routine."""
    rgb, K, poses, scans = obs
    img = tensor(rgb).permute(0, 3, 1, 2)[None].float() / 255
    assert img.shape[1] == 5 and len(poses) == 5
    head = model.depth_head
    head.load_state_dict(initial)
    model.clean_kv_cache()
    src = SourceTokens()
    da = src.capture(model, img[:, :2])
    ratios = []
    anchors = []
    for i in (0, 1):
        xy, z = front_samples(scans[i], K, da.shape[-2:])
        ok = (z > 0.7) & (z < 25)
        ratios.extend(z[ok] / da[i, xy[ok, 1], xy[ok, 0]].numpy())
        anchors.append(world(scans[i], poses[i]))
    scale = float(np.median(ratios))
    addr = Address(np.concatenate(anchors), poses[0])
    a_idx = torch.stack([addr.patches(da[i] * scale, K, poses[i]) for i in (0, 1)])
    for i in (2, 3):
        forward(model, img[:, i : i + 1])
    b, z = forward(model, img[:, 4:], True)
    b_idx = addr.patches(z * scale, K, poses[4])
    measure = BMeasurements(rgb, K, poses, scans[4], scale)
    cache = dict(model.aggregator.kv_cache)
    counter = model.aggregator.total_frames_processed
    updates = {}
    notes = {}
    edits = {}
    for mode in ("token", "shared8"):
        shared = mode == "shared8"
        ia = (a_idx == addr.count).long() if shared else a_idx
        ib = (b_idx == addr.count).long() if shared else b_idx
        editor = TokenEditor("history", b, ia, ib, 1 if shared else addr.count)
        editor.source = src
        code, basis, notes[mode] = fit(editor, b, measure)
        delta = editor.routed(code, basis, ia)
        updates[mode] = src.project(cache, delta)
        edits[mode + "_delta"] = delta.detach().numpy()
    head_state, steps, trace = adapt_head(model, initial, b, measure)
    notes["head"] = dict(chosen=steps, trace=trace)
    return src, cache, counter, updates, head_state, scale, notes, edits


def fraction(uv):
    return cv2.contourArea(cv2.convexHull(uv.astype("f4"))) / (336 * 252)


def solve(zs, K, uv, xy, confidence, expected):
    pix = np.rint(uv).astype(int)
    xyz = {k: unproject(uv, z[pix[:, 1], pix[:, 0]], K) for k, z in zs.items()}
    cv2.setRNGSeed(402)
    ok, rv, tv, ids = cv2.solvePnPRansac(
        xyz["frozen"],
        xy,
        K,
        None,
        iterationsCount=500,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or ids is None or len(ids) < 8:
        return dict(accepted=False, reason="frozen PnP lacks eight inliers", factors={})
    ids = ids.ravel()
    r0 = np.r_[rv.ravel(), tv.ravel()]
    factors = {}
    residual = {}
    for arm, points in xyz.items():

        def err(v):
            p = points[ids] @ Rotation.from_rotvec(v[:3]).as_matrix().T + v[3:]
            u = p @ K.T
            return (
                (u[:, :2] / np.maximum(u[:, 2:], 0.05) - xy[ids])
                * np.sqrt(confidence[ids, None])
            ).ravel()

        res = least_squares(err, r0, loss="huber", f_scale=1.5, max_nfev=100)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec(res.x[:3]).as_matrix()
        T[:3, 3] = res.x[3:]
        factors[arm] = T.tolist()
        residual[arm] = float(np.sqrt(np.mean(err(res.x) ** 2)))
    innovation = np.linalg.inv(expected) @ factors["frozen"]
    coverage = min(fraction(uv[ids]), fraction(xy[ids]))
    take = bool(
        len(ids) >= 10
        and coverage >= 0.035
        and np.linalg.norm(innovation[:3, 3]) < 2
        and Rotation.from_matrix(innovation[:3, :3]).magnitude() < np.deg2rad(15)
    )
    return dict(
        accepted=take,
        inliers=len(ids),
        coverage=coverage,
        weighted_pixel_rmse=residual,
        factors=factors,
        innovation_m=float(np.linalg.norm(innovation[:3, 3])),
        consensus_ids=ids.tolist(),
    )


def run(model, initial, meta, folder=OUT):
    event = folder / "events" / meta["name"]
    inp = np.load(event / "input.npz")
    rgb = inp["rgb"]
    poses = inp["poses"]
    K = inp["K"]
    src, cache, count, updates, weights, scale, notes, edits = fit_place(
        model,
        initial,
        (rgb[:5], K, poses[:5], {i: inp[f"scan_{i}"] for i in (0, 1, 4)}),
    )
    np.savez_compressed(event / "edit.npz", **edits)
    # Switch to an unrelated active place. At C, reactivate the saved local context.
    model.clean_kv_cache()
    img = tensor(rgb).permute(0, 3, 1, 2)[None].float() / 255.0
    forward(model, img[:, 5:6])
    c = img[:, 6:7]
    agg = model.aggregator

    def recall(update, capture=False):
        agg.kv_cache = {**cache, **update}
        agg.total_frames_processed = count
        return forward(model, c, capture)

    with torch.no_grad():
        csrc = []
        handle = agg.global_blocks[BLOCK].attn.qkv.register_forward_pre_hook(
            lambda mod, args: csrc.append(args[0].detach())
        )
        try:
            reader, frozen = recall({}, True)
        finally:
            handle.remove()
        zs = {"frozen": frozen.numpy() * scale}
        for name, update in updates.items():
            zs[name] = recall(update)[0].numpy() * scale
        model.depth_head.load_state_dict(weights)
        zs["head"] = depth(model, reader.layers, c)[0].numpy() * scale
        model.depth_head.load_state_dict(initial)
        assert torch.equal(recall({})[0], frozen)
        offset = agg.patch_start_idx
        a = src.tokens.reshape(2, -1, src.tokens.shape[-1])[0, offset:]
        q = csrc[0][0, offset:]
        similarity = (
            torch.nn.functional.normalize(q) @ torch.nn.functional.normalize(a).T
        )
        uv, xy = inp["uv"], inp["xy"]

        def pid(pt):
            ij = (pt / 14).astype(int)
            return ij[:, 1] * 24 + ij[:, 0]

        sc = similarity[pid(uv), pid(xy)].numpy()
        # The same frozen patch compatibility weights all arms; 2-D geometry determines consensus.
        confidence = np.clip((sc + 1) / 2, 0.1, 1)
    np.savez_compressed(event / "c-depth.npz", **zs)
    result = solve(zs, K, uv, xy, confidence, np.linalg.inv(poses[0]) @ poses[6])
    result.update(
        meta, scale=scale, notes=notes, token_cosine_median=float(np.median(sc))
    )
    (event / "edge.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(
        meta["name"],
        result["accepted"],
        result.get("inliers"),
        result.get("innovation_m"),
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(8)
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    events = [
        e
        for e in json.loads((folder / "visits.json").read_text())["events"]
        if not (folder / "events" / e["name"] / "edge.json").exists()
    ]
    if not events:
        sys.exit(0)
    m = load_model()
    initial = snapshot(m.depth_head)
    for e in events:
        run(m, initial, e, folder)
