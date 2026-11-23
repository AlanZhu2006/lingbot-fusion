"""Learn update directions on train buildings and edit frozen LingBot depth-head input tokens at revisits."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from train import pnp, rows, surface

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party/lingbot-map"))
from lingbot_map.heads.dpt_head import DPTHead  # noqa: E402


def load_head(weights):
    checkpoint = torch.load(weights, mmap=True, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    head_state = {
        key[len("depth_head.") :]: value
        for key, value in state.items()
        if key.startswith("depth_head.")
    }
    head = DPTHead(
        dim_in=head_state["projects.0.weight"].shape[1],
        patch_size=14,
        output_dim=2,
        activation="exp",
        conf_activation="expp1",
    )
    head.load_state_dict(head_state)
    return head.eval().requires_grad_(False).cuda()


class Event:
    def __init__(self, root, folder):
        self.name = folder.name
        with np.load(folder / "input.npz") as file:
            self.data = {k: torch.from_numpy(file[k].copy()) for k in file}
        self.score_path = folder / "score.npz"
        self._score = None
        cache = torch.load(
            root / "native_tokens" / (self.name + ".pt"), mmap=True, weights_only=True
        )
        self.tokens = cache["tokens"]
        self.offset = cache["offset"]
        self.shape = cache["shape"]
        self.num_cells = int(self.data["n"])
        self.scale = float(self.data["scale"])

    @property
    def score(self):
        if self._score is None:
            with np.load(self.score_path) as file:
                self._score = {k: torch.from_numpy(file[k].copy()) for k in file}
        return self._score

    def decode(self, head, index, delta=None):
        tokens = self.tokens[index - 3].cuda().float().unsqueeze(1)
        layers = list(tokens.unbind(0))
        layers = [layer.unsqueeze(0) for layer in layers]
        if delta is not None:
            patch_count = layers[0].shape[2] - self.offset
            delta = delta.reshape(patch_count, len(layers), layers[0].shape[-1])
            layers = [
                torch.cat(
                    (
                        original[:, :, : self.offset],
                        original[:, :, self.offset :] + delta[:, level, :],
                    ),
                    dim=2,
                )
                for level, original in enumerate(layers)
            ]
        # This head uses image dimensions when extracting geometry and feeds only tokens to fusion.
        img = layers[0].new_zeros(1, 1, 3, *self.shape)
        depth, _ = head(layers, images=img, patch_start_idx=self.offset)
        return depth[0, 0, :, :, 0]

    def route(self, index, code, basis):
        address = self.data["patch_cell" + str(index)].cuda().long()
        coeff = F.pad(code, (0, 0, 0, 1))[address]
        return coeff @ basis

    def rays(self, index, name):
        role = name + str(index)
        uv = self.data[role + "_uv"].cuda().round().long()
        return uv, self.data[role + "_z"].cuda()

    @staticmethod
    def sample(image, uv):
        return image[uv[:, 1], uv[:, 0]]

    def loss(self, image, index, prefix):
        uv, ranges = self.rays(index, prefix)
        if not len(uv):
            return image.sum() * 0
        pred = self.sample(image, uv) * self.scale
        good = (ranges > 0.25) & (ranges < 14)
        return F.smooth_l1_loss(
            pred[good].clamp_min(0.01).log(), ranges[good].log(), beta=0.08
        )


def fit_directions(head, training, rank):
    """Find decoder channel directions that respond to real support losses on training data."""
    gradients = []
    for event in training:
        for index in (3, 4):
            layout = event.tokens[index - 3, :, event.offset :, :]
            levels, patches, width = layout.shape
            perturbation = torch.zeros(
                patches, levels * width, device="cuda", requires_grad=True
            )
            output = event.decode(head, index, perturbation)
            (grad,) = torch.autograd.grad(
                event.loss(output, index, "write"), perturbation
            )
            norm = grad.norm(dim=1)
            picked = torch.topk(norm, k=min(96, len(norm))).indices
            gradients.append(F.normalize(grad[picked], dim=1).detach())
    matrix = torch.cat(gradients)
    signal = matrix.reshape(-1, levels, width).square().sum((0, 2))
    print("training gradient energy by DPT level", signal.tolist(), flush=True)
    if not torch.isfinite(signal).all() or signal.sum() == 0:
        raise ValueError(
            "Native depth does not respond to the selected token interfaces"
        )
    _, _, directions = torch.pca_lowrank(matrix, q=rank + 4, center=False, niter=4)
    return directions[:, :rank].T.contiguous()


def commit(head, event, basis, step, count, vision):
    code = basis.new_zeros((event.num_cells, len(basis)), requires_grad=True)
    opt = torch.optim.Adam([code], lr=step)
    zeros = {}
    with torch.no_grad():
        for index in (3, 4):
            zeros[index] = event.decode(head, index)
    initial = sum(float(event.loss(zeros[i], i, "check")) for i in (3, 4))
    for _ in range(count):
        opt.zero_grad()
        loss = 0.0005 * code.square().mean()
        for index in (3, 4):
            pred = event.decode(head, index, event.route(index, code, basis))
            loss = loss + event.loss(pred, index, "write")
            if vision != "lidar":
                loss = loss + 0.25 * event.loss(pred, index, vision)
        loss.backward()
        opt.step()
    with torch.no_grad():
        depths = {i: event.decode(head, i, event.route(i, code, basis)) for i in (3, 4)}
        final = sum(float(event.loss(depths[i], i, "check")) for i in (3, 4))
        accepted = final < initial
        return code.detach(), accepted, initial, final, zeros, depths


def adapt(head, event, basis, step, count, vision):
    code, accepted, initial, final, zeros, depths = commit(
        head, event, basis, step, count, vision
    )
    with torch.no_grad():
        # The write and its admission are complete before any future frame is decoded.
        for i in (5, 6):
            zeros[i] = event.decode(head, i)
            depths[i] = (
                event.decode(head, i, event.route(i, code, basis))
                if accepted
                else zeros[i]
            )
        diffs = {
            i: (
                (
                    depths[i].clamp_min(0.01).log() - zeros[i].clamp_min(0.01).log()
                ).clamp(-0.50, 0.50)
                if accepted
                else torch.zeros_like(depths[i])
            )
            for i in (4, 5, 6)
        }
        return (
            {k: v.cpu() for k, v in diffs.items()},
            accepted,
            initial,
            final,
            zeros[5].cpu(),
        )


def measure(event, diffs, zeros, vision):
    stats = {}
    for key, index in (("C", 5), ("D", 6), ("pose", 4)):
        row = rows(event.data, key)
        uv = row["uv"].round().long()
        base = row["base"]
        adjustment = event.sample(diffs[index], uv)
        explicit, blend = surface(row, vision)
        pred = ((base.log() + adjustment) * (1 - blend) + explicit.log() * blend).exp()
        if key == "pose":
            stats["localization"] = pnp(row, pred, event.data, event.score)
            continue
        gt = event.score[key]
        mask = (gt > 0.25) & (gt < 12)
        stats[key + "_mae_m"] = (
            float((pred[mask] - gt[mask]).abs().mean()) if mask.any() else None
        )
        if key == "C":
            replay = event.sample(zeros, uv) * event.scale
            stats["zero_replay_relative_error"] = float(
                ((replay - base) / base).abs().median()
            )
            weak = mask & (row["blend"] < 0.05)
            for label, subset in (
                ("C_sparse", weak),
                ("C_sparse_addressed", weak & (row["cell"] < event.num_cells)),
                ("C_sparse_unaddressed", weak & (row["cell"] == event.num_cells)),
            ):
                stats[label + "_mae_m"] = (
                    float((pred[subset] - gt[subset]).abs().mean())
                    if subset.any()
                    else None
                )
            stats["C_addressed_fraction"] = float(
                (row["cell"] < event.num_cells).float().mean()
            )
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.20, 0.80])
    parser.add_argument(
        "--vision", choices=["lidar", "flow", "teacher"], default="teacher"
    )
    opt = parser.parse_args()
    if opt.output.exists():
        raise FileExistsError(opt.output)
    opt.output.mkdir(parents=True)
    torch.manual_seed(307)
    torch.set_num_threads(2)
    groups = {}
    prepared = opt.root / ("prepared" if opt.vision == "teacher" else "prepared_native")
    for folder in sorted(prepared.iterdir()):
        split = json.loads((folder / "event.json").read_text())["split"]
        groups.setdefault(split, []).append(Event(opt.root, folder))
    head = load_head(ROOT / "weights/lingbot-map.pt")
    basis = fit_directions(head, groups["train"], opt.rank)
    torch.save(basis.cpu(), opt.output / "directions.pt")

    def run(event, rate):
        delta, ok, before, after, zero = adapt(
            head, event, basis, rate, opt.steps, opt.vision
        )
        stat = measure(event, delta, zero, opt.vision)
        stat.update(event=event.name, accepted=ok, gate_before=before, gate_after=after)
        return stat

    dev = {}
    for rate in opt.rates:
        dev[rate] = [run(e, rate) for e in groups["dev"]]
    selected = min(dev, key=lambda lr: np.mean([e["C_mae_m"] for e in dev[lr]]))
    events = list(dev[selected])
    for split in ("test", "hmtest"):
        for event in groups[split]:
            stats = run(event, selected)
            print(event.name, stats["C_mae_m"], stats["accepted"], flush=True)
            events.append(stats)
    (opt.output / "results.json").write_text(
        json.dumps(
            dict(
                rank=opt.rank,
                steps=opt.steps,
                rates=opt.rates,
                selected_rate=selected,
                vision=opt.vision,
                dev=dev,
                events=events,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
