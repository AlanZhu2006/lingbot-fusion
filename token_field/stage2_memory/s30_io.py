"""Input identities shared by the S3-0 executor and evaluator."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S22 = ROOT / "runs/stage2-s22-torch-20261129"
BUNDLE = S22 / "bundle_s22"
S20 = ROOT / "runs/stage2-s20-torch-20261129/attempt3"
OUT = ROOT / "runs/s30-loopmeas-20261129"
MODEL = ROOT / "weights/lingbot-map-v2/model_weights.pt"
ARCH = ROOT / "runs/stage1-diag2-20261128/inputs/oq01_A8.npz"
OQ_D2 = ROOT / "runs/stage1-diag-20261128/D2/oq01_A8_64r.npz"
EVENTS = {"E1": ("Jun","Jul"), "E2": ("Jul","Dec1"), "E3": ("Dec1","Dec2"),
          "E4": ("Jun","Dec2"), "OQ01": ("OQ01","OQ01")}
SENTINELS = {"E1": (148,166), "E2": (93,202), "E3": (226,197), "E4": (86,245)}
READING = "A blind measurement advances to one-anchor replay if it improves median rotation AND normalized translation over matched D on E1 and E3 without increasing failures, and the wrong-history and order controls support the interpretation. An oracle-only gain directs work to retrieval. If PnP wins, PnP becomes the first loop factor. The 50%/4-of-5 tally is descriptive only."


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def d_path(event):
    return S20/"oq01_D.npz" if event=="OQ01" else S22/f"{event}_D.npz"


def poses(event):
    with np.load(d_path(event)) as f:
        return f["poses_c2w" if event=="OQ01" else "poses"].astype(np.float64)


def baseline(p):
    """RMS of all six Euclidean baselines in a physical four-view reference."""
    i,j = np.triu_indices(4,1)
    return float(np.sqrt(np.mean(np.sum((p[i,:3,3]-p[j,:3,3])**2,axis=1))))
