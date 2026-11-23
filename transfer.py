"""Evaluate frozen oracle-regime readers on estimated-pose inputs. No retraining or dev tuning."""

import argparse
import json
from pathlib import Path
import torch

from train import Reader, evaluate, read_data
from summarize import summarize


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trained", type=Path)
    parser.add_argument("estimated", type=Path)
    parser.add_argument("--teacher", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    groups = read_data(
        args.estimated / ("prepared" if args.teacher else "prepared_native")
    )
    held = [row for split, group in groups.items() if split != "train" for row in group]
    for fit in ("teacher",) if args.teacher else ("scalar", "shared", "lidar", "flow"):
        model = Reader()
        model.load_state_dict(
            torch.load(args.trained / ("fit-" + fit) / "reader.pt", weights_only=True)
        )
        model.eval()
        arms = (
            [fit, "prior", "points", "explicit", "explicit-flow"]
            if fit == "lidar"
            else [fit]
        )
        if fit == "teacher":
            arms.append("explicit-teacher")
        output = args.estimated / ("fit-" + fit)
        output.mkdir(exist_ok=True)
        (output / "results.json").write_text(
            json.dumps(
                dict(fit=fit, events=evaluate(model, held, arms)),
                indent=2,
                allow_nan=False,
            )
        )
    summarize(args.estimated, args.estimated / "report.json")
