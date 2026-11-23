"""Repeat the first registered event with an actual overflowing sliding window."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from source_token import run
from stream import ROOT, load_model


# The same Oxford Spires cam0 calibration and rectification as long_sequence/events.py.
def images(event, directory):
    meta = json.loads((event / "event.json").read_text())
    lo, hi = meta["times"][1], meta["times"][3]
    view = sorted(p for p in directory.glob("*.jpg") if lo < float(p.stem) < hi)
    chosen = [view[i] for i in np.linspace(0, len(view) - 1, 19, dtype=int)]
    assert len(set(chosen)) == 19
    K = np.load(event / "observations.npz")["K"]
    fish = np.array(
        [
            [698.1692094914263, 0, 712.7646767255006],
            [0, 698.5147584873237, 560.5751284820508],
            [0, 0, 1.0],
        ]
    )
    d = np.array(
        [
            -0.04114225009462773,
            -0.002421765984053725,
            0.003400355152679783,
            -0.0018518822347983275,
        ]
    )
    mx, my = cv2.fisheye.initUndistortRectifyMap(
        fish, d, np.eye(3), K, (336, 252), cv2.CV_32FC1
    )
    frames = []
    for p in chosen:
        rgb = cv2.cvtColor(
            cv2.remap(cv2.imread(str(p)), mx, my, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
        )
        frames.append(
            torch.from_numpy(rgb).permute(2, 0, 1)[None, None].float() / 255.0
        )
    return frames, [float(p.stem) for p in chosen]


if __name__ == "__main__":
    root = ROOT / "runs/long-oxford"
    out = ROOT / "runs/history-write/window"
    event = sorted((root / "events").iterdir())[0]
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    model = load_model()
    frames, times = images(event, Path("/oxford-cam0"))
    run(model, root, event, out, frames)
    rec = json.loads((out / event.name / "receipt.json").read_text())
    assert (
        rec["arrivals_before_c"] == 23
        and rec["full_patch_frames"] == 18
        and rec["evicted_specials_present"]
    )
    assert rec["projected_zero_is_native"] and rec["restore_max_m"] == 0
    (out / event.name / "intervening-times.json").write_text(json.dumps(times))
