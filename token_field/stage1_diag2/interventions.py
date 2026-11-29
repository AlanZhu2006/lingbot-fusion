"""Each worker installs exactly one difference from the control."""
from dataclasses import replace
import json
import numpy as np
from token_field.stage1_diag import assets, event_graph_map as eg, field, replay, vce_graph


class NoVision(vce_graph.VarianceGraph):
    """Keep the scalar eta under its original initial and random-walk priors."""
    def exposure(self, k, c, t, measurement, depth, K, conf):
        z = ("scale_frame", c)
        previous = self.last_cam
        eta = self.X[previous[1]].x[0] if previous else 0.
        self.X[z] = eg.Vector(np.array([eta]))
        if previous is None:
            self.add_prior(z, np.array([[1 / assets.CFG.initial_eta_sd]]))
        else:
            _, pz, pt = previous
            H = np.array([[1 / (assets.CFG.scale_walk_sd_per_sqrt_s * np.sqrt(t - pt))]])
            self.factors.append(eg.Factor([pz, z], lambda i, j: eg.gaussian(H @ (j.x - i.x), -H, H)))
            self.count["scale_walk"] += 1
        self.cams.append((c, k, z))
        self.last_cam = (k, z, t)


def inertial_observations(name, A):
    ids, t = assets.packet(name)
    # replay computes relative camera transforms, but all knots after startup
    # use IMU prediction. NoVision.exposure consumes only the exposure clock.
    return dict(ids=ids, t=t, imu=assets.load_oq01_imu(), shift=0.,
                ci=assets.load_oq01_calib()["T_ci"], depth=None, conf=None,
                vis=np.broadcast_to(np.eye(4), (len(t), 4, 4)), K=[None] * len(t))


def configure(arm, case, dest):
    name, A, rings, burst = case
    assert name == "oq01" and rings > 0
    if arm == "D3":
        replay.observations = inertial_observations
        return NoVision
    assert A == 1 and not burst
    if arm in ("D4-a", "D4-b"):
        assert rings in (8, 16, 64)
        change = dict(sampled_returns=6144) if arm == "D4-a" else dict(field_h=0.10)
        cfg = replace(assets.CFG, **change)
        for mod in (assets, eg, field, replay):
            mod.CFG = cfg
        if arm == "D4-a":
            class CountAvailable(replay.OQ01SpinReader):
                def __init__(self):
                    super().__init__()
                    self.counts = []

                def read_spin(self, idx, **kwargs):
                    spin = super().read_spin(idx, **kwargs)
                    assert idx == len(self.counts)
                    self.counts.append(len(spin["t"]))
                    return spin

                def close(self):
                    super().close()
                    path = dest / f"oq01_A1_{rings}r.available.json"
                    with path.open("x") as f:
                        json.dump(self.counts, f)
            replay.OQ01SpinReader = CountAvailable
        return vce_graph.VarianceGraph
    assert rings == 64 and arm in [f"D5/{dt:+d}ms" for dt in (-20, -10, -5, 5, 10, 20)]
    offset = int(arm.split("/")[1][:-2]) / 1000

    def shifted(name, A):
        d = assets.observations(name, A)
        d["imu"] = dict(d["imu"], t=d["imu"]["t"] + offset)
        return d

    replay.observations = shifted
    return vce_graph.VarianceGraph
