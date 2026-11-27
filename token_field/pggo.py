"""Bounded memory-conditioned refinement of a graph of implicit metric charts.

Mode schedules and log-pose damping follow arXiv:2608.03429, sections 3.3–3.5.
The Phase 0 predictor combines learned residual heads with a metric GN proposal.
Condition charts are snapshots from the preceding fixed-point iteration.
"""
from itertools import zip_longest
import torch
from torch import nn
from .se3 import se3_inv, se3_exp, se3_damped_update, transform_points
from .fusion import motion_jacobian


def build_mode_mask(mode, frame, *, front=0, back=0, prefix=None):
    """Boolean visibility [query,key], True means allowed.

    frame indexes the frames/chunks in a bounded window, starting at zero.
    For mode 3 supply just the selected condition prefix plus target; for 4
    supply front, target and back. Condition chunks cannot read target state.
    """
    if not len(frame):
        return frame.new_empty((0, 0), dtype=torch.bool)
    count = int(frame.max()) + 1
    i, j = frame[:, None], frame[None, :]
    if mode in (1, 2):
        p = 2 if mode == 1 else (max(1, count // 2) if prefix is None else prefix)
        return (j <= i) | ((i < p) & (j < p))
    if mode not in (3, 4) or front < 1 or front + back >= count or (mode == 3
                                                                    and back) or (mode == 4
                                                                                  and back < 1):
        raise ValueError("Expected condition chunks and a nonempty target")
    before, after = frame < front, frame >= count - back
    target = ~(before | after)
    return target[:, None] | (before[:, None] & before) | (after[:, None] & after)


def relative_memory(target, memory):
    rel = se3_inv(target.anchor) @ memory.anchor
    return transform_points(rel, memory.centers), memory.tokens, memory.support, rel[:3, :3]


def seam(decoder, moving, reference, y):
    """Field differences at common physical points, normals in world axes."""
    world = transform_points(moving.anchor, y)
    a = decoder(moving, y)
    b = decoder(reference, transform_points(se3_inv(reference.anchor), world))
    gradient = b.gradient @ reference.anchor[:3, :3].T
    normal = a.normal @ moving.anchor[:3, :3].T - b.normal @ reference.anchor[:3, :3].T
    return (b.sdf - a.sdf, normal, a.descriptor - b.descriptor, a.valid_mask & b.valid_mask,
            (gradient[:, None] @ motion_jacobian(world)).squeeze(1))


class TokenPGGO(nn.Module):

    def __init__(self, window=48, alpha=.5, damping=1e-5):
        super().__init__()
        if window < 1 or not 0 < alpha <= 1 or damping <= 0:
            raise ValueError("Invalid PGGO window or damping")
        self.window, self.alpha, self.damping = window, alpha, damping
        self.embed = nn.Linear(3 + 64 + 2 + 9, 64)
        self.attn = nn.MultiheadAttention(64, 4, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 64))
        self.token_head = nn.Linear(64, 64)
        self.pose_head = nn.Linear(64, 6)
        for h in (self.token_head, self.pose_head):
            nn.init.normal_(h.weight, std=.001)
            nn.init.zeros_(h.bias)

    def attend(self, x, frame, mode, **layout):
        mask = build_mode_mask(mode, frame, **layout)
        value, _ = self.attn(x, x, x, attn_mask=~mask, need_weights=False)
        return x + value + self.ff(x + value)

    def _embed(self, parts, idx):
        p, z, c, r = parts
        return self.embed(
            torch.cat((p[idx], z[idx], c[idx], r.reshape(1, 9).expand(len(idx), 9)), -1))

    def _node(self, decoder, charts, i, adjacent):
        chart = charts[i]
        # Visit every incident edge, packing at most one neighbor on either
        # side per attention call. High-degree loop closures stay bounded.
        memory = {j: relative_memory(chart, charts[j]) for j in adjacent if len(charts[j].centers)}
        if not memory or not len(chart.centers):
            return chart
        left = sorted((j for j in memory if j < i), reverse=True)
        right = sorted(j for j in memory if j > i)
        pairs = [[j for j in pair if j is not None] for pair in zip_longest(left, right)]
        own = (chart.centers, chart.tokens, chart.support,
               torch.eye(3, device=chart.anchor.device, dtype=chart.anchor.dtype))
        updates, predictions, weights = [], [], []
        eye = torch.eye(6, device=chart.anchor.device, dtype=chart.anchor.dtype)
        H, g = self.damping * eye, chart.anchor.new_zeros(6)
        for ids in chart.order.split(self.window):
            y = chart.centers[ids]
            target = self._embed(own, ids)
            change = torch.zeros_like(target)
            for pair in pairs:
                ctx = []
                strength = y.new_zeros(len(y))
                for j in pair:
                    ref, parts = charts[j], memory[j]
                    dist = (parts[0] - y.mean(0)).square().sum(-1)
                    nearest = dist.topk(min(len(dist), self.window), largest=False).indices
                    ctx.append(self._embed(parts, nearest))
                    r, n, d, valid, J = seam(decoder, chart, ref, y)
                    # SDF drives the metric proposal. Normal and descriptor
                    # agreement weight correspondences and gate the neural heads.
                    w = valid / (1 + n.square().sum(-1) + d.square().sum(-1))
                    H = H + J.T @ (w[:, None] * J)
                    g = g + J.T @ (w * r)
                    strength = strength + valid * (r.abs() / chart.spacing + n.norm(dim=-1) +
                                                   d.norm(dim=-1))
                chunks = [ctx[0], target, *ctx[1:]]
                frames = torch.cat([ids.new_full((len(v), ), j) for j, v in enumerate(chunks)])
                mode = 4 if len(ctx) == 2 else 3
                features = self.attend(torch.cat(chunks), frames, mode, front=1,
                                       back=len(ctx) - 1)[frames == 1]
                gate = strength.tanh()[:, None]
                change = change + .05 * gate * self.token_head(features).tanh()
                predictions.append(gate * self.pose_head(features).tanh())
                weights.append(gate)
            updates.append(change / len(pairs))
        correction = torch.linalg.solve(H, -g)
        neural = torch.cat(predictions).sum(0) / torch.cat(weights).sum().clamp_min(1.)
        # Scale the residual pose proposal to vanish continuously at a fixed point.
        neural = .05 * neural * torch.cat(weights).mean()
        # The metric Jacobian uses a world-frame left increment. The learned
        # head sees chart-local inputs and predicts a local right increment.
        pred = se3_exp(correction) @ chart.anchor @ se3_exp(neural)
        return chart.with_state(tokens=chart.tokens.index_add(0, chart.order, torch.cat(updates)),
                                anchor=se3_damped_update(chart.anchor, pred, self.alpha))

    def forward(self, decoder, charts, edges, iterations=3, fixed=(0, )):
        """Undirected overlap graph. Fixed nodes define the global gauge."""
        adjacent = [set() for _ in charts]
        for a, b in edges:
            adjacent[a].add(b)
            adjacent[b].add(a)
        for _ in range(iterations):
            charts = [
                c if i in fixed else self._node(decoder, charts, i, adjacent[i])
                for i, c in enumerate(charts)
            ]
        return charts
