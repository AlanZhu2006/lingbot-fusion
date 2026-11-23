"""Score all frozen pilot treatments on measured C-view returns without selecting on Oxford."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from native_ttt import Event, ROOT, adapt, load_head, measure
from train import Reader, evaluate, read_data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pilot", type=Path)
    p.add_argument("oxford", type=Path)
    a = p.parse_args()
    groups = read_data(a.oxford / "prepared_full")
    cases = groups["oxford"]
    by_event = {e: {} for e, _, _ in cases}
    for arm in ("scalar", "shared", "lidar", "flow", "teacher"):
        model = Reader()
        model.load_state_dict(
            torch.load(a.pilot / ("fit-" + arm) / "reader.pt", weights_only=True)
        )
        model.eval()
        arms = [arm]
        if arm == "lidar":
            arms += ["prior", "points", "explicit", "explicit-flow", "explicit-teacher"]
        for row in evaluate(model, cases, arms):
            by_event[row["event"]][row["arm"]] = row
    head = load_head(ROOT / "weights/lingbot-map.pt")
    for arm in ("lidar", "flow", "teacher"):
        source = a.pilot / ("fit-native-" + arm)
        params = json.loads((source / "results.json").read_text())
        basis = torch.load(source / "directions.pt", weights_only=True).cuda()
        for name, _, _ in cases:
            event = Event(a.oxford, a.oxford / "prepared_full" / name)
            diffs, ok, before, after, zero = adapt(
                head, event, basis, params["selected_rate"], params["steps"], arm
            )
            stat = measure(event, diffs, zero, arm)
            stat.update(accepted=ok, gate_before=before, gate_after=after)
            by_event[name]["native-" + arm] = stat
    summary = {}
    for arm in next(iter(by_event.values())):
        vals = [k[arm]["C_mae_m"] for k in by_event.values()]
        summary[arm] = float(np.mean(vals))
    (a.oxford / "report.json").write_text(
        json.dumps(
            dict(
                reference="withheld, image-synced physical LiDAR returns, 0.25–12 m",
                pose="HBA estimates",
                events=by_event,
                single_route_mean=summary,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    print(summary)


if __name__ == "__main__":
    main()
