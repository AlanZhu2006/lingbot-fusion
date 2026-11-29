"""D2. A scale learned at one solve takes effect at the next solve."""
import json
import numpy as np
from . import replay
from .assets import OUT
from .event_graph_map import EventGraphMAP, LaserFactor, LinearPrior, assemble
from .vce import OnlineVariance


class VarianceGraph(EventGraphMAP):
    def __init__(self, T_ci, field, force_prior, path):
        super().__init__(T_ci, field, force_prior)
        self.online = OnlineVariance()
        self.used = np.ones(4)
        self.cache_inputs = None
        self.logfile = path.open("x", buffering=1)

    def cache_camera_prefix(self, open_spins):
        super().cache_camera_prefix(open_spins)
        self.cache_inputs = None
        if self.front is not None:
            factors = [f for f in self.factors if f in self.prefix]
            keep = list(self.front.keys)
            keys = list(dict.fromkeys(k for f in factors for k in f.keys if k not in keep)) + keep
            n = sum(self.X[k].dim for k in keys if k not in keep)
            self.cache_inputs = factors, keys, {k: self.X[k] for k in keys}, n

    def set_weights(self, factors):
        for f in factors:
            if isinstance(f, LaserFactor):
                f.sd = self.lidar_sd
            elif isinstance(f, LinearPrior) and f.group == "vis":
                f.sd = self.visual_sd

    def optimize(self, spin_only=False):
        previous = self.used
        self.used = self.online.scale.copy()
        kin, bias, self.lidar_sd, self.visual_sd = np.sqrt(self.used)
        self.imu_sd = np.repeat([kin, bias], [9, 6])
        self.set_weights(self.factors)
        if spin_only and self.cache_inputs is not None and not np.array_equal(previous, self.used):
            # Same linearization reference and temporary elimination as v2.
            # Rewhiten its source rows because the prefix is still in the lag.
            factors, keys, refs, n = self.cache_inputs
            self.set_weights(factors)
            M, _ = assemble(factors, keys, refs)
            self.front.M = np.linalg.qr(M, mode="r")[n:, n:]
        super().optimize(spin_only)
        # Uncondensed active factors retain their sensor labels. Historical
        # marginal priors participate in H at their frozen weighting, and are
        # never attributed to any one current sensor.
        keys = list(dict.fromkeys(k for f in self.factors for k in f.keys))
        groups = []
        M, _ = assemble(self.factors, keys, self.X, tags=groups)
        scales = self.online.observe(M[:, :-1], M[:, -1], np.array(groups), self.used)
        frame = self.cams[-1][0] if self.cams and self.cams[-1][1] == self.nav else None
        row = dict(event=self.nav, time=self.last_time, frame=frame, used=self.used.tolist(),
                   scale=scales.tolist(), energy=self.online.energy.tolist(),
                   redundancy=self.online.dof.tolist())
        print(json.dumps(row, allow_nan=False), file=self.logfile)
        if not np.all(scales > 0):
            raise ArithmeticError(f"positive variance update undefined: {row}")


def install(case):
    path = OUT / "D2"
    path.mkdir(exist_ok=True)
    replay.EventGraphMAP = lambda *args: VarianceGraph(*args, path / (case + ".windows.jsonl"))
