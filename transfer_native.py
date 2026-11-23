"""Transfer fixed channel directions and the simulation-dev learning rate across pose regimes."""

import argparse
import json
from pathlib import Path

import torch

from native_ttt import Event, ROOT, adapt, load_head, measure
from summarize import summarize


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("vision", choices=["lidar", "flow", "teacher"])
    args = p.parse_args()
    model_dir = args.source / ("fit-native-" + args.vision)
    config = json.loads((model_dir / "results.json").read_text())
    basis = torch.load(model_dir / "directions.pt", weights_only=True).cuda()
    head = load_head(ROOT / "weights/lingbot-map.pt")
    cases = args.target / (
        "prepared" if args.vision == "teacher" else "prepared_native"
    )
    events = []
    for folder in sorted(cases.iterdir()):
        if folder.name.startswith("train_"):
            continue
        event = Event(args.target, folder)
        delta, ok, before, after, zero = adapt(
            head, event, basis, config["selected_rate"], config["steps"], args.vision
        )
        item = measure(event, delta, zero, args.vision)
        item.update(event=event.name, accepted=ok, gate_before=before, gate_after=after)
        events.append(item)
    dest = args.target / model_dir.name
    dest.mkdir(exist_ok=True)
    (dest / "results.json").write_text(
        json.dumps(
            dict(
                vision=args.vision,
                selected_rate=config["selected_rate"],
                steps=config["steps"],
                events=events,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    summarize(args.target, args.target / "native-report.json")
