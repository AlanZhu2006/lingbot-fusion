"""Paired rank-eight scene updates with directions estimated from B alone."""

import torch
from torch.nn import functional as F
from stream import BLOCK, depth


class Editor:
    def __init__(self, mode, b, history_addr, b_addr, count):
        self.mode = mode
        self.history_addr = history_addr
        self.b_addr = b_addr
        self.count = count
        self.shape = (
            (len(history_addr), history_addr.shape[1], b.width)
            if mode == "history"
            else (len(b_addr), len(b.layers) * 2 * b.width)
        )

    def value(self, base, delta, offset):
        # [batch,head,frame,token,head_dim]. A0 and A1 only; specials and all keys are untouched.
        h = base.shape[1]
        patch = delta.reshape(2, -1, h, base.shape[-1]).permute(2, 0, 1, 3)[None]
        amended = torch.cat(
            (base[:, :, :2, :offset], base[:, :, :2, offset:] + patch), dim=3
        )
        return torch.cat((amended, base[:, :, 2:]), dim=2)

    def predict(self, b, delta):
        if self.mode == "history":
            return b.read(self.value(b.before[f"v_{BLOCK}"], delta, b.offset))
        parts = delta.reshape(-1, len(b.layers), 2 * b.width)
        levels = [
            torch.cat((x[:, :, : b.offset], x[:, :, b.offset :] + parts[:, i]), dim=2)
            for i, x in enumerate(b.layers)
        ]
        return depth(b.model, levels, b.image)[0]

    def routed(self, code, basis, idx):
        return F.pad(code, (0, 0, 0, 1))[idx] @ basis


def fit(editor, b, measure, steps=3):
    addr = editor.history_addr if editor.mode == "history" else editor.b_addr
    use = (addr != editor.count).unsqueeze(-1)
    local = torch.zeros(editor.shape, requires_grad=True)
    z = editor.predict(b, local * use)
    L, R = measure.losses(z)
    gl = torch.autograd.grad(L, local, retain_graph=True)[0]
    gr = torch.autograd.grad(R, local)[0]
    norms = [float(gl.norm()), float(gr.norm())]
    assert all(x > 0 for x in norms), norms
    g = (gl + 0.25 * gr).reshape(-1, local.shape[-1])
    # Same optimizer, rank and B-only basis-estimation rule for both layers.
    torch.manual_seed(2709)
    _, _, v = torch.pca_lowrank(F.normalize(g, dim=1), q=8, center=False, niter=2)
    basis = v.T.contiguous()
    theta = torch.zeros(editor.count, 8, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.2)
    trace = []
    best = None
    best_loss = float("inf")
    for step in range(steps + 1):
        z = editor.predict(b, editor.routed(theta, basis, addr))
        lidar, rgb = measure.losses(z)
        with torch.no_grad():
            held_lidar, held_rgb = measure.losses(z, True)
            loss = float(held_lidar + 0.25 * held_rgb)
            trace.append(
                dict(
                    step=step,
                    lidar=float(held_lidar),
                    rgb=float(held_rgb),
                    joint=loss,
                    train_lidar=float(lidar.detach()),
                    train_rgb=float(rgb.detach()),
                )
            )
            if loss < best_loss:
                best_loss = loss
                best = (theta.detach().clone(), step)
        if step < steps:
            opt.zero_grad()
            (lidar + 0.25 * rgb + 0.0005 * theta.square().mean()).backward()
            opt.step()
    return (
        best[0],
        basis,
        dict(
            chosen=best[1],
            trace=trace,
            grad_lidar=norms[0],
            grad_rgb=norms[1],
            addressed=int(torch.unique(addr[addr < editor.count]).numel()),
        ),
    )
