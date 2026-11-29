from pathlib import Path
import io
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/token-field-gate-m1v3"
PACKET = ROOT / "runs/token-field-gate-m1/oq01_m1_data.tar"
PACKET_SHA256 = "7c25af509bc3d3514893a7632d99d895e755f65b60bb2c53881e7ce4d2ca333a"


def arrays(tar, name):
    with np.load(io.BytesIO(tar.extractfile(name).read()), allow_pickle=False) as f:
        return dict(f)
