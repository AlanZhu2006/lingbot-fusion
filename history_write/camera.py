"""Replay sealed token edits and read LingBot's native camera head at the same C."""

import json
import time
import numpy as np
import torch

from experiment import image_hash
from source_token import SourceTokens
from stream import ROOT, forward, load_model
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri


@torch.no_grad()
def replay(model, event, source_dir, destination):
    receipt = json.loads((source_dir / "receipt.json").read_text())
    edit = np.load(source_dir / "token-edit.npz")
    table = torch.zeros(int(edit["null_cell"]) + 1, 8)
    table[edit["cell"]] = torch.from_numpy(edit["code"])
    delta = table[edit["patch_cell"]] @ torch.from_numpy(edit["basis"])
    rgb = np.load(event / "observations.npz")["rgb"][:6]
    frames = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].float() / 255.0
    agg = model.aggregator
    head = model.camera_head
    collected = []

    def record_camera(_module, _args, out):
        layers = out[0]
        count = layers[-1].shape[1]
        encoded = model._predict_camera(
            layers,
            causal_inference=True,
            num_frame_for_scale=2,
            num_frame_per_block=count,
        )["pose_enc"]
        extr, _ = pose_encoding_to_extri_intri(encoded, build_intrinsics=False)
        collected.append(extr[0].clone())

    model.clean_kv_cache()
    capture = agg.register_forward_hook(record_camera)
    try:
        source = SourceTokens()
        source.capture(model, frames[:, :2])
        for idx in (2, 3, 4):
            forward(model, frames[:, idx : idx + 1])
        a = collected[0][0]
        cache, counter = dict(agg.kv_cache), agg.total_frames_processed
        hc, hidx = [dict(x) for x in head.kv_cache], head.frame_idx
        written = source.project(cache, delta)
        c = frames[:, 5:6]
        assert image_hash(c) == receipt["c_sha256"]
        expected = np.load(source_dir / "c-depth-m.npz")
        results = {}
        for name, change in (("frozen", {}), ("token", written), ("undo", {})):
            agg.kv_cache, agg.total_frames_processed = {**cache, **change}, counter
            head.kv_cache, head.frame_idx = [dict(x) for x in hc], hidx
            z = forward(model, c)[0] * receipt["scale"]
            label = "frozen" if name == "undo" else name
            assert np.array_equal(z.numpy(), expected[label]), (
                "Replay depth differs from sealed experiment"
            )
            results[name] = collected[-1][0].numpy()
        assert np.array_equal(results["frozen"], results["undo"])
    finally:
        capture.remove()
    destination.parent.mkdir(exist_ok=True, parents=True)
    np.savez(destination, a=a.numpy(), scale=receipt["scale"], **results)
    print(
        event.name, str(np.max(abs(results["frozen"] - results["token"]))), flush=True
    )


if __name__ == "__main__":
    torch.set_num_threads(8)
    root = ROOT / "runs/long-oxford/events"
    out = ROOT / "runs/history-write"
    model = load_model()
    for event in sorted(root.iterdir()):
        target = out / "camera" / (event.name + ".npz")
        if target.exists():
            continue
        folder = out / "source" / event.name
        limit = time.monotonic() + 1200
        while not (folder / "receipt.json").exists():
            if time.monotonic() > limit:
                raise RuntimeError("Waiting for " + str(folder))
            time.sleep(4)
        replay(model, event, folder, target)
