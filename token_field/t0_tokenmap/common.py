from pathlib import Path
import json
import numpy as np
from token_field.stage0_implicit.oq01_io import interp_se3, load_oq01_calib

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs'
OUT = RUN / 't0-tokenmap-20261129'
M1 = RUN / 'token-field-gate-m1/oq01_m1_data.tar'
M0 = RUN / 'token-field-gate-m0/oq01_m0_data.tar'
RAW = RUN / 'long-oxford'
H = .20
SEED = 1701
RINGS = (4, 8, 64)
ARMS = ('lidar', 'depth', 'spatial', 'true', 'permuted', 'decoded')

def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def get_packets(split):
    return json.loads((OUT / split / 'packets.json').read_text())

def transform(x, T):
    return x @ T[:3, :3].T + T[:3, 3]

class Poses:
    def __init__(self, rings, cutoff=np.inf):
        self.rings = min(8, rings)
        with np.load(RUN / f'stage1-diag-20261128/D2/oq01_A1_{self.rings}r.npz') as data:
            cam = data['t'] <= cutoff
            spin = data['spin_end'] <= cutoff
            self.t = data['t'][cam]
            self.live = data['live'][cam]
            self.release = data['release_t'][cam]
            self.end = data['spin_end'][spin]
            body = data['spin_body_R_flat_p'][spin]
        self.body = np.tile(np.eye(4), (len(body), 1, 1))
        self.body[:, :3, :3] = body[:, :9].reshape(-1, 3, 3)
        self.body[:, :3, 3] = body[:, 9:]
        self.il = load_oq01_calib()['T_il']

    def camera(self, packet, time):
        i = self.t.searchsorted(time)
        assert self.t[i] == time and self.release[i] <= time
        return self.live[i] @ packet['T_cam0_lidar'] @ np.linalg.inv(packet['T_camj_lidar'])

    def rays(self, spin, time, raw_xyz, max_time):
        assert self.end[spin] <= max_time
        assert self.end[spin-1] <= time.min() <= time.max() <= self.end[spin]
        wi = interp_se3(self.end[spin-1:spin+1], self.body[spin-1:spin+1], time)
        wl = wi @ self.il
        rho = np.linalg.norm(raw_xyz.astype(float), axis=1)
        dirs = np.einsum('nij,nj->ni', wl[:, :3, :3], raw_xyz / rho[:, None])
        return wl[:, :3, 3], dirs, rho
