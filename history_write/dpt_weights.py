"""Only the parameters of the pretrained DPT depth decoder are adapted at B."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from stream import ROOT, depth, forward, load_model
from experiment import image_hash, prepare_event


def snapshot(head):
    return {k: v.detach().clone() for k, v in head.state_dict().items()}


def adapt_head(model, initial, b, measure):
    """Select DPT weights using only training and held-out observations at B."""
    head = model.depth_head
    head.requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(), lr=1e-5)
    best, best_loss, chosen, trace = initial, float("inf"), 0, []
    for step in range(4):
        z = depth(model, b.layers, b.image)[0]
        lidar, rgb = measure.losses(z)
        with torch.no_grad():
            lh, rh = measure.losses(z, True)
            loss = float(lh + 0.25 * rh)
            trace.append(dict(step=step, lidar=float(lh), rgb=float(rh), joint=loss))
            if loss < best_loss:
                best, best_loss, chosen = (
                    (snapshot(head) if step else initial),
                    loss,
                    step,
                )
        if step < 3:
            opt.zero_grad(set_to_none=True)
            (lidar + 0.25 * rgb).backward()
            opt.step()
    head.requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    head.load_state_dict(initial)
    return best, chosen, trace


def run(model, initial, root, event, out):
    head = model.depth_head
    head.load_state_dict(initial)
    _, frames, _, _, scale, _, _, b, _, measure = prepare_event(model, root, event)
    best, chosen, trace = adapt_head(model, initial, b, measure)
    c = frames[:, 5:6]
    replay, z0 = forward(model, c, True)
    with torch.no_grad():
        head.load_state_dict(best)
        new = depth(model, replay.layers, c)[0]
        head.load_state_dict(initial)
        undo = depth(model, replay.layers, c)[0]
        assert torch.equal(undo, z0)
    folder = out / event.name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "c-depth-m.npz", frozen=z0.numpy() * scale, head=new.numpy() * scale
    )
    (folder / "receipt.json").write_text(
        json.dumps(
            dict(
                event=event.name,
                c_sha256=image_hash(c),
                chosen=chosen,
                trace=trace,
                trainable=sum(p.numel() for p in head.parameters()),
                rate=1e-5,
                restore_max_m=0.0,
            ),
            indent=2,
        )
    )
    print(event.name, "chosen", chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "runs/long-oxford")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/history-write/head")
    args = parser.parse_args()
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    model = load_model()
    initial = snapshot(model.depth_head)
    for event in sorted((args.root / "events").iterdir()):
        if not (args.output / event.name / "receipt.json").exists():
            run(model, initial, args.root, event, args.output)
