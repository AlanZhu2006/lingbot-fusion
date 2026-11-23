"""Let an archived key edit affect data association through native C-query/A-key attention."""

import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from read_place import OUT, SourceTokens, forward, load_model, solve
from lingbot_map.layers.rope import apply_rotary_emb
from stream import BLOCK


@torch.no_grad()
def attentions(model, inp, edits):
    x = torch.from_numpy(inp["rgb"]).permute(0, 3, 1, 2)[None].float() / 255
    model.clean_kv_cache()
    src = SourceTokens()
    src.capture(model, x[:, :2])
    for i in (2, 3, 4):
        forward(model, x[:, i : i + 1])
    agg = model.aggregator
    cache = dict(agg.kv_cache)
    captured = []
    hook = src.attn.qkv.register_forward_pre_hook(lambda m, a: captured.append(a[0]))
    try:
        forward(model, x[:, 6:7])
    finally:
        hook.remove()
    att = src.attn
    inp_c = captured[0]
    q = (
        att.qkv(inp_c)
        .reshape(1, inp_c.shape[1], 3, att.num_heads, att.head_dim)
        .permute(2, 0, 3, 1, 4)[0]
    )
    q = apply_rotary_emb(att.q_norm(q), agg._cached_pos3d)[:, :, src.offset :]
    keys = {"frozen": cache[f"k_{BLOCK}"]}
    for arm in ["token", "shared8"]:
        keys[arm] = src.project(cache, torch.from_numpy(edits[arm + "_delta"]))[
            f"k_{BLOCK}"
        ]
    affinity = {}
    for arm, k in keys.items():
        # Conditional attention within A0's archived patches, averaged over heads.
        logits = q @ k[:, :, 0, src.offset :].transpose(-2, -1) / np.sqrt(att.head_dim)
        affinity[arm] = (
            (logits.softmax(-1).mean(dim=1)[0] * logits.shape[-1]).log()
        ).numpy()
    return affinity


def candidate_pool(rgb):
    sift = cv2.SIFT_create(nfeatures=1100)
    ka, da = sift.detectAndCompute(cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY), None)
    kc, dc = sift.detectAndCompute(cv2.cvtColor(rgb[6], cv2.COLOR_RGB2GRAY), None)
    return (
        np.array([k.pt for k in kc], np.float32),
        np.array([k.pt for k in ka], np.float32),
        cv2.BFMatcher().knnMatch(dc, da, k=4),
    )


def associations(pool, att):
    c, a, neighbors = pool

    def patch(p):
        return int(p[1] // 14) * 24 + int(p[0] // 14)

    by_a = {}
    for row in neighbors:
        ranked = sorted(
            (
                (
                    float(
                        -x.distance / 40
                        + np.clip(
                            att[patch(c[x.queryIdx]), patch(a[x.trainIdx])], -2, 2
                        )
                    ),
                    x,
                )
                for x in row
            ),
            key=lambda z: z[0],
            reverse=True,
        )
        s, m = ranked[0]
        if s - ranked[1][0] < 0.5 or m.distance > 260:
            continue
        if m.trainIdx not in by_a or s > by_a[m.trainIdx][0]:
            by_a[m.trainIdx] = (s, m.queryIdx)
    ids = np.array(sorted((q, j) for j, (_, q) in by_a.items()), int)
    if len(ids) < 12:
        return ids[:0], c[:0], a[:0]
    u, v = c[ids[:, 0]], a[ids[:, 1]]
    cv2.setRNGSeed(1124)
    _, mask = cv2.findFundamentalMat(u, v, cv2.FM_RANSAC, 1.4, 0.999)
    keep = mask.ravel().astype(bool) if mask is not None else np.zeros(len(u), bool)
    return ids[keep], u[keep], v[keep]


def main(folder):
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    m = load_model()
    feed = json.loads((folder / "pin-input/visual.json").read_text())
    dest = folder / "assoc-input"
    dest.mkdir(exist_ok=True)
    if not (dest / "events").exists():
        (dest / "events").symlink_to(
            (folder / "pin-input/events").resolve(), target_is_directory=True
        )
    rows = []
    for edge in feed:
        d = folder / "events" / edge["name"]
        inp = np.load(d / "input.npz")
        z = np.load(d / "c-depth.npz")
        aff = attentions(m, inp, np.load(d / "edit.npz"))
        pool = candidate_pool(inp["rgb"])
        arm_info = {}
        links = {}
        expected = np.linalg.inv(inp["poses"][0]) @ inp["poses"][6]
        for arm in ("frozen", "head", "shared8", "token"):
            affinity = aff["frozen" if arm == "head" else arm]
            ids, u, v = associations(pool, affinity)
            links[arm] = set(map(tuple, ids.tolist()))
            note = dict(matches=len(ids), accepted=False)
            if len(ids) >= 12:
                solved = solve(
                    {"frozen": z["frozen"], "current": z[arm]},
                    inp["K"],
                    u,
                    v,
                    np.ones(len(u)),
                    expected,
                )
                note.update(
                    accepted=solved["accepted"],
                    inliers=solved.get("inliers", 0),
                    factor=solved["factors"].get("current"),
                )
            arm_info[arm] = note
        # Paired comparison of the same opportunities; independent solve failures are reported.
        take = all(x["accepted"] for x in arm_info.values())
        factors = {
            k: v["factor"] for k, v in arm_info.items() if v.get("factor") is not None
        }
        edge.update(accepted=take, factors=factors)
        rows.append(
            dict(
                name=edge["name"],
                accepted=take,
                arms=arm_info,
                added=len(links["token"] - links["frozen"]),
                lost=len(links["frozen"] - links["token"]),
            )
        )
        print(edge["name"], take, rows[-1]["added"], rows[-1]["lost"], flush=True)
    (dest / "visual.json").write_text(json.dumps(feed, indent=2))
    (dest / "association.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else OUT / "token-retrieval")
