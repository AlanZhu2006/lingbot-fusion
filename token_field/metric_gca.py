"""Sparse metric cross-attention. Observation-to-cell edges are supplied by
the calibrated frontend. A patch/return may contribute to multiple cells.
"""
import torch
from torch import nn
from .field import accumulate


class SparseBlock(nn.Module):

    def __init__(self):
        super().__init__()
        self.query_norm = nn.LayerNorm(64)
        self.q = nn.Linear(64, 64)
        self.kv = nn.Linear(64, 128)
        self.out = nn.Linear(64, 64)
        self.ff = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 160), nn.SiLU(), nn.Linear(160, 64))

    def forward(self, x, features, cells, log_count):
        q = self.q(self.query_norm(x)).reshape(-1, 4, 16)
        k, v = self.kv(features).reshape(-1, 2, 4, 16).unbind(1)
        scores = (q[cells] * k).sum(-1) / 4 - log_count[:, None]
        peak = scores.new_full((len(x), 4),
                               -torch.inf).scatter_reduce(0,
                                                          cells[:, None].expand_as(scores),
                                                          scores.detach(),
                                                          reduce='amax')
        mass = (scores - peak[cells]).exp()
        w = mass / accumulate(mass, cells, len(x))[cells]
        context = accumulate(w[:, :, None] * v, cells, len(x)).reshape(len(x), 64)
        x = x + self.out(context)
        return x + self.ff(x)


class MetricGCA(nn.Module):

    def __init__(self, in_vis_dim=2048):
        super().__init__()
        self.rgb = nn.Linear(in_vis_dim, 64)
        self.lidar = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 64))
        self.imu = nn.Linear(12, 64)
        self.empty = nn.Parameter(torch.zeros(64))
        self.blocks = nn.ModuleList([SparseBlock(), SparseBlock()])

    def forward(self, previous, imu, *, rgb=None, lidar=None, new_cells=None):
        """imu is [K,12] or [1,12] broadcast to previous. Each optional
        modality is (features[E,D], destination_cell[E]) in touched-row order.
        A single IMU context per cell also covers empty observation segments.
        """
        if previous is None:
            previous = self.empty.expand(len(imu), -1)
        elif new_cells is not None:
            previous = torch.where(new_cells[:, None], self.empty, previous)
        k = len(previous)
        ids = [torch.arange(k, device=previous.device)]
        feats = [self.imu(imu).expand(k, -1)]
        counts = [previous.new_zeros(k)]
        for obs, encoder in ((rgb, self.rgb), (lidar, self.lidar)):
            if obs is not None:
                values, cells = obs
                ids.append(cells)
                feats.append(encoder(values))
                counts.append(torch.bincount(cells, minlength=k)[cells].to(previous.dtype).log())
        x = previous
        features, cells, log_counts = torch.cat(feats), torch.cat(ids), torch.cat(counts)
        for block in self.blocks:
            x = block(x, features, cells, log_counts)
        return x
