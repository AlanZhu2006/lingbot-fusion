"""Train one matched arm, e.g. python -m token_field.m1.train_m1 --data_root ... --arm scalar_ray."""

import argparse
from itertools import count
import json
import math
import os
import signal
import time
from pathlib import Path

import cv2
import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .datasets import MetricDataset, collate, twin_truth
from .losses import MetricSLAMLoss
from .model import DEFAULT_WEIGHTS, MetricABot
from .packet import ARMS, apply_arm_mask
from .pack_oq01_m1 import OUT


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    for key, default in dict(
        steps=400,
        clip_len=12,
        micro_batch=1,
        grad_accum=4,
        seed=1701,
        workers=4,
        log_every=5,
        save_every=25,
        width=504,
        height=280,
    ).items():
        p.add_argument("--" + key, type=int, default=default)
    for key, default in dict(
        lr_lora=1e-4,
        lr_adapter=3e-4,
        lr_beta=1e-2,
        lr_scale=3e-4,
        twin_prob=0.2,
        rgb_only_prob=0.18,
        burst_prob=0.2,
    ).items():
        p.add_argument("--" + key, type=float, default=default)
    return p


def optimize(model, args):
    groups = dict(lora=[], adapter=[], beta=[], scale=[])
    for k, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if k.startswith("network."):
            group = "lora"
        elif "_adapter." in k:
            group = "adapter"
        elif k.endswith((".beta_z", ".beta_t")):
            group = "beta"
        else:
            assert any(part in k for part in (".rho_z.", ".rho_t.", ".dt_res.")), k
            group = "scale"
        groups[group].append(p)
    assert len(groups["beta"]) == 2 and all(p.numel() == 1 for p in groups["beta"])
    assert sum(p.numel() for group in groups.values() for p in group) == 7_091_463
    opt = torch.optim.AdamW([
        dict(name="lora", params=groups["lora"], lr=args.lr_lora),
        dict(name="adapter", params=groups["adapter"], lr=args.lr_adapter),
        dict(name="beta", params=groups["beta"], lr=args.lr_beta, weight_decay=0.0),
        dict(name="scale", params=groups["scale"], lr=args.lr_scale),
    ])
    warmup = max(1, min(20, args.steps // 10))

    def rate(i):
        if i < warmup:
            return (i + 1) / warmup
        return (
            0.1
            + 0.9 * (1 + math.cos(math.pi * min(1, (i - warmup) / max(1, args.steps - warmup)))) / 2
        )

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, rate)


def grad_norm(params):
    norms = [p.grad.detach().norm() for p in params if p.grad is not None]
    return torch.stack(norms).norm() if norms else params[0].new_zeros(())


def subset(out, idx):
    return {k: v[idx] for k, v in out.items() if torch.is_tensor(v)}


def worker_init(worker):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def main(args=None):
    a = parser().parse_args(args)
    if min(a.steps, a.micro_batch, a.grad_accum, a.log_every, a.save_every) <= 0:
        raise ValueError("training counts must be positive")
    if any(not 0 <= v <= 1 for v in (a.twin_prob, a.rgb_only_prob, a.burst_prob)):
        raise ValueError("invalid sampling probability")
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    out = a.output or OUT / a.arm
    out.mkdir(parents=True, exist_ok=True)
    path = out / "last.pt"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    stop = False

    def terminate(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, terminate)
    ds = MetricDataset(
        a.data_root,
        clip_len=a.clip_len,
        size=(a.width, a.height),
        seed=a.seed,
        twin_prob=a.twin_prob,
        rgb_only_prob=a.rgb_only_prob,
        burst_prob=a.burst_prob,
    )
    model = MetricABot(a.weights, a.arm).to(dev).train()
    model.network.encoder.eval()
    teacher = MetricABot(a.weights).requires_grad_(False).eval().to(dev)
    opt, sched = optimize(model, a)
    step = cursor = 0
    if a.resume:
        state = load_checkpoint(path, model, opt, sched)
        for k in (
            "seed",
            "steps",
            "micro_batch",
            "grad_accum",
            "width",
            "height",
            "clip_len",
            "weights",
            "lr_lora",
            "lr_adapter",
            "lr_beta",
            "lr_scale",
            "twin_prob",
            "burst_prob",
            "rgb_only_prob",
            "data_root",
        ):
            if config[k] != state["config"][k]:
                raise ValueError(f"resume configuration differs for {k}")
        step, cursor = state["step"], state["cursor"]
        del state
    elif path.exists():
        raise FileExistsError(f"{path} already exists; use --resume or another output")
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=a.micro_batch,
        sampler=count(cursor),
        num_workers=a.workers,
        pin_memory=dev.type == "cuda",
        persistent_workers=bool(a.workers),
        collate_fn=collate,
        worker_init_fn=worker_init,
    )
    batches = iter(loader)
    params = [p for p in model.parameters() if p.requires_grad]
    lossfn = MetricSLAMLoss()
    amp = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def save():
        save_checkpoint(path, model, opt, sched, step, cursor, config)

    while step < a.steps and not stop:
        opt.zero_grad(set_to_none=True)
        start = time.perf_counter()
        wait, terms = 0.0, {}
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for _ in range(a.grad_accum):
            fetch = time.perf_counter()
            batch = next(batches)
            wait += time.perf_counter() - fetch
            imgs = batch["imgs"].to(dev, non_blocking=True)
            packet = apply_arm_mask(batch["packet"].to(dev), a.arm)
            gt = {k: v.to(dev, non_blocking=True) for k, v in batch["gt"].items()}
            active = ((packet.valid_frac > 0) | (packet.imu_valid > 0)).any(1)
            gamma = batch["gamma"].to(dev)
            with amp():
                pred = model(imgs, packet)
                rgb = ~active
                with torch.no_grad():
                    baseline = (
                        teacher(imgs[rgb], packet.map(lambda v: v[rgb])) if rgb.any() else None
                    )
                paired = active & (gamma != 1)
                paired_host = paired.cpu()
                twin_packet = (
                    apply_arm_mask(batch["twin"].map(lambda v: v[paired_host]).to(dev), a.arm)
                    if paired_host.any()
                    else None
                )
                twin = model(imgs[paired], twin_packet) if twin_packet is not None else None
            loss = pred["a_t"].sum() * 0
            for label, idx, target in [
                ("metric", active & ~paired, None),
                ("twin", paired, twin),
                ("rgb", rgb, None),
            ]:
                if idx.any():
                    l, details = lossfn(
                        subset(pred, idx),
                        subset(gt, idx),
                        packet.map(lambda v: v[idx]),
                        teacher=baseline if label == "rgb" else None,
                        twin=target,
                        scale_gamma=gamma[idx],
                    )
                    if target is not None:
                        scaled, scaled_terms = lossfn(
                            target, twin_truth(subset(gt, idx), gamma[idx]), twin_packet
                        )
                        l = l + scaled
                        details.update({"scaled_" + k: v for k, v in scaled_terms.items()})
                    weight = idx.float().mean() / a.grad_accum
                    loss = loss + l * weight
                    for k, v in details.items():
                        name = label + "/" + k
                        terms[name] = terms.get(name, 0.0) + v.detach() * weight
            loss.backward()
            cursor += len(imgs)
            terms["loss"] = terms.get("loss", 0.0) + loss.detach()
        total_grad_norm = grad_norm(params)
        if not bool(torch.isfinite(total_grad_norm) & torch.isfinite(terms["loss"])):
            print(json.dumps(dict(nonfinite=True, step=step, cursor=cursor)), flush=True)
            continue
        raw_norms = {
            group["name"]: torch.nn.utils.clip_grad_norm_(group["params"], 1.0)
            for group in opt.param_groups
        }
        opt.step()
        sched.step()
        step += 1
        if step % a.log_every == 0 or step == 1 or step == a.steps:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            row = dict(
                step=step,
                cursor=cursor,
                step_ms=(time.perf_counter() - start) * 1000,
                data_wait_ms=wait * 1000,
                peak_alloc_GiB=0.0,
                peak_reserved_GiB=0.0,
                beta_z=model.scale_head.beta_z.item(),
                beta_t=model.pose_composer.modulator.beta_t.item(),
                grad_norm=total_grad_norm.item(),
                **{k: v.item() for k, v in terms.items()},
            )
            if dev.type == "cuda":
                row.update(
                    peak_alloc_GiB=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                )
            for group in opt.param_groups:
                name = group["name"]
                row["raw_grad_" + name] = raw_norms[name].item()
                row["clipped_grad_" + name] = grad_norm(group["params"]).item()
            print(json.dumps(row, allow_nan=False), flush=True)
            with (out / "steps.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
        if step % a.save_every == 0:
            save()
            snapshot = out / f"step-{step:06d}.pt"
            if not snapshot.exists():
                os.link(path, snapshot)
    save()
    if dev.type == "cpu":
        assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
