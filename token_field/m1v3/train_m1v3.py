"""Single-arm Gate M1-v3 training. Checkpoint cursors count source clips."""

import argparse
from collections import Counter
from itertools import count
import json
import math
import os
from pathlib import Path
import signal

import cv2
import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .datasets import MetricDataset, collate, twin_truth
from .losses import MetricSLAMLoss, distillation, twin_terms
from .model import DEFAULT_WEIGHTS, MetricABot
from .packet import blank_packet, slice_packet
from .paths import OUT


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--output", type=Path, default=OUT / "train")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    for key, default in dict(
        steps=1200,
        micro_batch=2,
        grad_accum=2,
        workers=4,
        width=504,
        height=280,
        clip_len=12,
        seed=1701,
        diagnostic_every=100,
        save_every=25,
    ).items():
        p.add_argument("--" + key, type=int, default=default)
    return p


def ramp(step):
    return min(1.0, step / 100.0)


def optimize(model, steps):
    groups = dict(lora=[], adapter=[], scale=[])
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("network.") and name.endswith((".A.weight", ".B.weight")):
            group = "lora"
        elif name.startswith(("motion_adapter.", "patch_adapter.")):
            group = "adapter"
        elif name.startswith(("rho_z.", "pose_composer.")):
            group = "scale"
        else:
            raise ValueError(f"unexpected trainable parameter {name}")
        groups[group].append(p)
    counts = {k: sum(p.numel() for p in v) for k, v in groups.items()}
    assert counts == dict(
        lora=3538944, adapter=3282560, scale=131329 + 131844 + 98819
    ), counts
    opt = torch.optim.AdamW(
        [
            dict(name=k, params=v, lr=2e-5 if k == "lora" else 3e-4)
            for k, v in groups.items()
        ]
    )

    def rate(i):
        if i < 20:
            return (i + 1) / 20
        phase = min(1.0, (i - 19) / max(1, steps - 20))
        return 0.1 + 0.45 * (1 + math.cos(math.pi * phase))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, rate)


def subset(tensors, index):
    return {k: v[index] for k, v in tensors.items()}


def amp(device):
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )


def objectives(model, teacher, batch, device):
    """Yield independent graph branches so the caller can release each after backward."""
    x = batch["imgs"].to(device, non_blocking=True)
    packet = batch["packet"].to(device)
    gt = {k: v.to(device, non_blocking=True) for k, v in batch["gt"].items()}
    gamma = batch["gamma"].to(device)
    G = MetricSLAMLoss()
    with amp(device):
        base = model(x, packet)
    terms = Counter()
    # Reduce each clip separately so support size cannot implicitly change twin/RGB weights.
    for i, meta in enumerate(batch["meta"]):
        ix = slice(i, i + 1)
        p, truth = subset(base, ix), subset(gt, ix)
        _, original = G(p, truth, packet.map(lambda v: v[ix]))
        if meta["kind"] != "none":
            twin_packet = batch["twin"].map(lambda v: v[ix]).to(device)
            with amp(device):
                twin = model(x[ix], twin_packet)
            _, transformed = G(twin, twin_truth(truth, gamma[ix]), twin_packet)
            original = {k: (v + transformed[k]) * 0.5 for k, v in original.items()}
            original.update(twin_terms(p, twin, truth["depth"], gamma[ix]))
        for k, v in original.items():
            terms["sensor/" + k] += 0.5 * v / len(x)
    yield dict(terms), base["m_t"].detach()
    del terms, original, p, base
    blank = blank_packet(packet)
    with amp(device):
        with torch.no_grad():
            target = teacher(x, blank)
        rgb = model(x, blank)
    terms = Counter()
    for i in range(len(x)):
        ix = slice(i, i + 1)
        _, geom = G(subset(rgb, ix), subset(gt, ix), blank.map(lambda v: v[ix]))
        for k, v in geom.items():
            terms["rgb/" + k] += 0.25 * v / len(x)
    terms.update({f"rgb/{k}": 0.5 * v for k, v in distillation(rgb, target).items()})
    yield dict(terms), None


def long_distill(model, teacher, stream, index, device):
    x, blank = stream.blank_stream(index)
    x, blank = x.to(device), blank.to(device)
    state = teacher_state = None
    total = x.new_zeros(())
    for i in range(0, 48, 12):
        packet = slice_packet(blank, i, i + 12)
        with amp(device):
            with torch.no_grad():
                ref, teacher_state = teacher.forward_chunk(
                    x[:, i : i + 12], packet, teacher_state
                )
            pred, state = model.forward_chunk(x[:, i : i + 12], packet, state)
        first = int(i == 0)
        terms = distillation(pred, ref, first=first)
        loss = sum(
            v * ((12 - first) / 47 if k in ("4D_t", "5H_teacher") else 0.25)
            for k, v in terms.items()
        )
        loss.backward()
        total += loss.detach()
    return total


def diagnose(model, teacher, batch, device):
    params = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    norms = {}
    for terms, _ in objectives(model, teacher, batch, device):
        for k, value in terms.items():
            grads = torch.autograd.grad(
                value, [p for _, p in params], allow_unused=True, retain_graph=True
            )
            groups = {}
            for (name, _), grad in zip(params, grads):
                group = (
                    "rot_res_head" if ".rot_res_head." in name else name.split(".")[0]
                )
                if group == "network":
                    group = "lora"
                if grad is not None:
                    groups.setdefault(group, []).append(grad.detach().norm())
            norms[k] = {g: torch.stack(v).norm().item() for g, v in groups.items()}
    return norms


def worker_init(_):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def repair_log(path, step):
    if path.exists():
        rows = []
        for line in path.read_text().splitlines():
            try:
                if json.loads(line)["step"] <= step:
                    rows.append(line)
            except json.JSONDecodeError:
                break
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(line + "\n" for line in rows))
        os.replace(tmp, path)


def main(args=None):
    a = parser().parse_args(args)
    if min(a.micro_batch, a.grad_accum, a.steps, a.save_every, a.diagnostic_every) < 1:
        raise ValueError("training counts must be positive")
    stop = False

    def terminate(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, terminate)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    ds = MetricDataset(
        a.data_root, clip_len=a.clip_len, size=(a.width, a.height), seed=a.seed
    )
    stream = None
    if a.steps >= 16:
        stream = MetricDataset(
            a.data_root, clip_len=48, size=ds.size, seed=a.seed, sequences=ds.sequences
        )
    model = MetricABot(a.weights).to(device).train()
    model.network.encoder.eval()
    teacher = MetricABot(a.weights).eval().requires_grad_(False).to(device)
    opt, scheduler = optimize(model, a.steps)
    a.output.mkdir(parents=True, exist_ok=True)
    path, log = a.output / "resume.pt", a.output / "steps.jsonl"
    config = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(a).items()
        if k not in ("resume", "output", "workers")
    }
    step = cursor = 0
    if a.resume:
        state = load_checkpoint(path, model, opt, scheduler)
        if config != state["config"]:
            raise ValueError("resume configuration changed")
        step, cursor = state["step"], state["cursor"]
        assert model.g.item() == torch.tensor(ramp(step)).item()
        del state
    elif path.exists() or (a.output / "last.pt").exists():
        raise FileExistsError("existing run requires --resume")
    repair_log(log, step)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=a.micro_batch,
        sampler=count(cursor),
        num_workers=a.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
        generator=torch.Generator().manual_seed(a.seed),
        worker_init_fn=worker_init,
    )
    batches = iter(loader)
    while step < a.steps and not stop:
        opt.zero_grad(set_to_none=True)
        counts, terms, anchors = Counter(), Counter(), []
        for _ in range(a.grad_accum):
            batch = next(batches)
            for meta in batch["meta"]:
                counts[meta["regime"] + ("+imu" if meta["imu"] else "-imu")] += 1
                counts["long_gap"] += int(meta["long_gap"])
                counts["twin_" + meta["kind"]] += 1
            for components, m in objectives(model, teacher, batch, device):
                (sum(components.values()) / a.grad_accum).backward()
                for k, v in components.items():
                    terms[k] += v.detach() / a.grad_accum
                if m is not None:
                    anchors.append(m.flatten())
            cursor += len(batch["meta"])
        if (step + 1) % 16 == 0:
            terms["long_rgb"] = long_distill(model, teacher, stream, step // 16, device)
        diagnostics = {}
        if (step + 1) % a.diagnostic_every == 0:
            diagnostics = diagnose(model, teacher, collate([ds[0]]), device)
        raw = {
            g["name"]: torch.nn.utils.clip_grad_norm_(
                g["params"], 1.0, error_if_nonfinite=True
            ).item()
            for g in opt.param_groups
        }
        opt.step()
        scheduler.step()
        m = torch.cat(anchors)
        row = dict(
            step=step + 1,
            cursor=cursor,
            g=model.g.item(),
            regimes=dict(counts),
            m_min=m.min().item(),
            m_mean=m.mean().item(),
            m_max=m.max().item(),
            loss=sum(terms.values()).item(),
            objectives={k: v.item() for k, v in terms.items()},
            preclip_norm=raw,
            fixed_batch_gradients=diagnostics,
        )
        step += 1
        model.g.fill_(ramp(step))
        line = json.dumps(row, allow_nan=False)
        with log.open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)
        if step % a.save_every == 0:
            save_checkpoint(path, model, opt, scheduler, step, cursor, config)
    save_checkpoint(path, model, opt, scheduler, step, cursor, config)
    if step == a.steps:
        save_checkpoint(
            a.output / "last.pt",
            model,
            opt,
            scheduler,
            step,
            cursor,
            config,
            release=True,
        )
    if device.type == "cpu":
        assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
