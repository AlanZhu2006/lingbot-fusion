"""Write scene information at B, seal it, and read the exact same C under four interventions."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from stream import ROOT, BLOCK, forward, load_model
from fit import Editor, fit
from observations import Address, BMeasurements, front_samples


def image_hash(value):
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


def prepare_event(model, root, event, source=None, intervening=None):
    meta = json.loads((event / "event.json").read_text())
    obs = np.load(event / "observations.npz")
    rgb = obs["rgb"]
    K, poses = obs["K"], obs["poses"]
    frames = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].float() / 255.0
    model.clean_kv_cache()
    if source is None:
        da = forward(model, frames[:, :2])
    else:
        da = source.capture(model, frames[:, :2])
    ratios = []
    for i in (0, 1):
        xy, z = front_samples(obs[f"scan_{i}"], K, da.shape[-2:])
        good = (z > 0.7) & (z < 25)
        xy = xy[good]
        ratios.extend(z[good] / da[i, xy[:, 1], xy[:, 0]].numpy())
    scale = float(np.median(ratios))
    prior = np.load(root / "pin-fast/anchors" / (event.name + ".npz"))
    assert float(prior["time"]) < meta["times"][3]
    address = Address(prior["AB"], poses[0])
    a_idx = torch.stack([address.patches(da[i] * scale, K, poses[i]) for i in (0, 1)])
    for arrival in intervening if intervening is not None else (frames[:, 2:3],):
        forward(model, arrival)
    forward(model, frames[:, 3:4])
    b, z = forward(model, frames[:, 4:5], True)
    b_idx = address.patches(z * scale, K, poses[4])
    measurement = BMeasurements(rgb[:5], K, poses[:5], obs["scan_4"], scale)
    return meta, frames, K, poses, scale, address, a_idx, b, b_idx, measurement


def run(model, root, event, out):
    meta, frames, K, poses, scale, address, a_idx, b, b_idx, measurement = (
        prepare_event(model, root, event)
    )
    agg = model.aggregator
    modes = {}
    fitted = {}
    for label in ("history", "dpt"):
        edit = Editor(label, b, a_idx, b_idx, address.count)
        code, basis, modes[label] = fit(edit, b, measurement)
        fitted[label] = edit, code, basis
    # Both edits are finished. Keep the B entries of this exact same pre-C history.
    original = dict(agg.kv_cache)
    counter = agg.total_frames_processed
    key = f"v_{BLOCK}"
    edit, code, basis = fitted["history"]
    amended = edit.value(
        original[key], edit.routed(code, basis, a_idx), b.offset
    ).detach()
    assert torch.equal(amended[:, :, 2:], original[key][:, :, 2:])
    assert torch.equal(
        amended[:, :, :2, : b.offset], original[key][:, :, :2, : b.offset]
    )
    cimage = frames[:, 5:6]

    def predict_c(value, capture=False):
        agg.kv_cache = {**original, key: value}
        agg.total_frames_processed = counter
        return forward(model, cimage, capture)

    with torch.no_grad():
        cref, c0 = predict_c(original[key], True)
        ch = predict_c(amended)[0]
        undo = predict_c(original[key])[0]
        assert torch.equal(c0, undo)
        idx = address.patches(c0 * scale, K, poses[5])
        dedit, dcode, dbasis = fitted["dpt"]
        cd = dedit.predict(cref, dedit.routed(dcode, dbasis, idx))
        native0 = dedit.predict(cref, dedit.routed(dcode * 0, dbasis, idx))
        assert torch.equal(c0, native0)
    dest = out / event.name
    dest.mkdir(exist_ok=True, parents=True)
    arrays = dict(
        frozen=c0.numpy() * scale,
        history=ch.numpy() * scale,
        dpt=cd.numpy() * scale,
        transient_dpt=undo.numpy() * scale,
    )
    np.savez_compressed(dest / "c-depth-m.npz", **arrays)

    def change(a):
        return float(np.mean(np.abs(a - arrays["frozen"])))

    result = dict(
        event=event.name,
        c_sha256=image_hash(cimage),
        scale=scale,
        block=BLOCK,
        before_c_frames=counter,
        cache_shape=list(original[key].shape),
        special_tokens=b.offset,
        cache_delta_norm=float((original[key] - amended).norm()),
        restoration_max_abs=float((c0 - undo).abs().max()),
        branches=modes,
        history_delta_m=change(arrays["history"]),
        dpt_delta_m=change(arrays["dpt"]),
        rgb_pairs=sum(len(p[0]) for p in measurement.pairs),
        b_rays=len(measurement.range),
        c_time=meta["times"][5],
        b_time=meta["times"][4],
    )
    if modes["history"]["chosen"] > 0:
        assert result["history_delta_m"] > 0
    (dest / "receipt.json").write_text(json.dumps(result, indent=2))
    print(
        event.name,
        "history/dpt B steps",
        modes["history"]["chosen"],
        modes["dpt"]["chosen"],
        "C changes (m)",
        result["history_delta_m"],
        result["dpt_delta_m"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "runs/long-oxford")
    p.add_argument("--output", type=Path, default=ROOT / "runs/history-write/events")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    model = load_model()
    events = sorted((args.root / "events").iterdir())
    for event in events[: args.limit] if args.limit else events:
        if (args.output / event.name / "receipt.json").exists():
            continue
        tic = time.monotonic()
        run(model, args.root, event, args.output)
        print("elapsed seconds", round(time.monotonic() - tic, 1), flush=True)
