"""Copy one live, single-thread CPU PIN process at the first visual-factor delivery."""

import hashlib
import json
import os
import random

import numpy as np
import torch
from feedback import Feedback


class CommonState:
    def __init__(self, root, times, lidar, directory):
        self.directory = directory
        self.arms = ("repeat", "frozen", "head", "token", "shared8", "frozen_repeat")
        self.adapters = {
            a: Feedback(
                root, "frozen" if a == "frozen_repeat" else a, "full", times, lidar
            )
            for a in self.arms
        }
        self.boundary = min(self.adapters["frozen"].deliveries)
        self.arm = "repeat"
        self.children = []
        self.parent = os.getpid()
        self.cpus = sorted(os.sched_getaffinity(0))
        if (
            len(self.cpus) < len(self.arms)
            or torch.get_num_threads() != 1
            or torch.cuda.is_available()
        ):
            raise RuntimeError(
                "Common-state replay needs six allowed CPU cores, single-thread Torch, and CPU-only PIN"
            )
        self.started = False

    @property
    def output(self):
        return self.directory / self.arm

    def apply(self, frame, graph, dataset, neural_points, mapper, config):
        if frame == self.boundary and not self.started:
            self.started = True
            torch_state = torch.get_rng_state()
            np_state = np.random.get_state()
            py_state = random.getstate()
            state = dict(
                first_factor_frame=int(frame),
                prior_pose_sha256=hashlib.sha256(
                    dataset.pgo_poses[:frame].tobytes()
                ).hexdigest(),
                points=int(neural_points.neural_points.shape[0]),
                torch_rng_sha256=hashlib.sha256(
                    torch_state.numpy().tobytes()
                ).hexdigest(),
                seed=42,
            )
            (self.directory / "boundary.json").write_text(json.dumps(state, indent=2))
            for name in self.arms[1:]:
                pid = os.fork()
                if pid == 0:
                    self.arm = name
                    self.children = []
                    break
                self.children.append(pid)
            os.sched_setaffinity(0, {self.cpus[self.arms.index(self.arm)]})
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(torch_state)
            self.output.mkdir(exist_ok=True)
            # Upstream progress logs are per branch; the map, graph and tracking code continue normally.
            dataset.run_path = str(self.output)
            config.run_path = str(self.output)
            print(f"Copied live PIN state at frame {frame} for {self.arm}", flush=True)
        self.adapters[self.arm].apply(
            frame, graph, dataset, neural_points, mapper, config
        )

    def finish(self):
        if not self.started:
            raise RuntimeError("No common-state fork occurred")
        (self.output / "deliveries.json").write_text(
            json.dumps(self.adapters[self.arm].log, indent=2)
        )
        if os.getpid() != self.parent:
            os._exit(0)
        for pid in self.children:
            _, status = os.waitpid(pid, 0)
            if os.waitstatus_to_exitcode(status) != 0:
                raise RuntimeError(f"Branch process {pid} failed")
