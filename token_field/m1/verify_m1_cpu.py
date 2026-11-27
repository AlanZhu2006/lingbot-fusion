"""CPU acceptance against the released weights and sealed OQ01 imagery."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
import subprocess
import tarfile
from unittest.mock import patch

import cv2
import numpy as np
import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .losses import MetricSLAMLoss, so3_geodesic_angle_atan2
from .model import LoRALinear, MetricABot, load_native
from .packet import ARMS, apply_arm_mask, make_packet, slice_packet
from .pack_oq01_m1 import M0, OUT, ROOT, pack

KEYS = ("local_points", "camera_poses")


def check(condition):
    if not condition:
        raise AssertionError("acceptance criterion failed")


def inputs():
    with tarfile.open(M0) as tar:
        meta = json.load(tar.extractfile("manifest.json"))
        names = meta["cam0"][:15]
        rgb = []
        for name in names:
            jpg = np.frombuffer(tar.extractfile("rgb/" + name + ".jpg").read(), np.uint8)
            rgb.append(
                cv2.resize(cv2.imdecode(jpg, 1), (42, 28), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            )
    x = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2)[None].float() / 255
    K = torch.tensor([[21.0, 0, 20.5], [0, 25.2, 13.5], [0, 0, 1.0]]).expand(1, 15, 3, 3)
    valid = torch.ones(1, 15)
    z = torch.zeros(1, 15, 28, 42)
    z[:, :, ::4, ::3] = 1.0 + torch.rand_like(z[:, :, ::4, ::3]) * 8
    motion = {
        k: torch.randn(1, 15, d) * 0.1
        for k, d in (("imu_rotvec", 3), ("imu_acc_v", 3), ("imu_acc_p", 3), ("imu_dt", 1))
    }
    motion["imu_dt"] = motion["imu_dt"].abs()
    motion["imu_valid"] = valid.clone()
    motion["imu_valid"][:, 0] = 0
    poses = torch.tensor(np.array([meta["frames"][k]["T_world_cam"] for k in names])).float()[None]
    return (
        x,
        make_packet(K, valid, z, valid, motion),
        make_packet(K, valid * 0, z * 0, valid * 0),
        poses,
    )


def differences(a, b, select=slice(None)):
    return {key: (a[key][:, select] - b[key][:, select]).abs().max().item() for key in KEYS}


def models(log):
    x, p, empty, poses = inputs()
    small = slice_packet(p, 0, 3)
    blank = slice_packet(empty, 0, 3)
    for arm in ARMS:
        masked = apply_arm_mask(small, arm)
        check(
            all(
                torch.equal(getattr(masked, k), getattr(small, k))
                for k in ("K", "has_K", "u_ref", "valid_frac", "lidar_valid")
            )
        )
        check(bool(masked.sparse_depth.count_nonzero()) == (arm != "scalar_ray"))
        check(bool(masked.imu_valid.count_nonzero()) == (arm == "spatial_ray_imu"))
    log("arm_scalar_fields_exact", True)
    native = load_native().eval()
    with torch.no_grad():
        base = native(x[:, :3], long_sequence_parallel=True)
        full = native(x, long_sequence_parallel=True)
        stream = native._inference_stream_sdpa(x)
        baseline = {i: differences(full, stream, i - 1) for i in (1, 12, 13, 15)}
        base_stream = native._inference_stream_sdpa(x[:, :3])
    del native
    model = MetricABot().eval()
    log(
        "counts",
        dict(
            trainable=model.trainable_parameter_summary(),
            frozen=sum(v.numel() for v in model.parameters() if not v.requires_grad),
        ),
    )
    with torch.no_grad():
        for arm in ARMS:
            model.arm = arm
            for label, packet in [("populated", small), ("empty", blank)]:
                for path, control, m1 in [
                    ("clip", base, model.forward_clip),
                    ("stream", base_stream, model.stream_sequence),
                ]:
                    pred = m1(x[:, :3], packet)
                    diff = differences(pred, control)
                    log("identity." + arm + "." + label + "." + path, diff)
                    check(max(diff.values()) == 0)
                    check(
                        all(
                            torch.equal(
                                pred[k].contiguous().view(torch.uint8),
                                control[k].contiguous().view(torch.uint8),
                            )
                            for k in KEYS
                        )
                    )
    model.arm = ARMS[-1]
    log("native_cross_path", baseline)
    model.train()
    gt = dict(
        depth=small.sparse_depth + 3, K=small.K, poses=poses[:, :3], arkit=torch.tensor([False])
    )
    lossfn = MetricSLAMLoss()
    from . import model as model_module

    with patch.object(model_module, "checkpoint", wraps=model_module.checkpoint) as checked:
        pred = model(x[:, :3], small)
        check(checked.call_count == 38)
        log("checkpointed_blocks", dict(trunk=36, head_decoders=2, total=checked.call_count))
    before = {k: v.detach().clone() for k, v in pred.items() if torch.is_tensor(v)}
    loss, terms = lossfn(pred, gt, small)
    loss.backward()
    check(all(torch.equal(v, pred[k]) for k, v in before.items()))

    def norm(p):
        check(p.grad is not None and torch.isfinite(p.grad).all())
        return p.grad.norm().item()

    lora = [norm(m.B.weight) for m in model.modules() if isinstance(m, LoRALinear)]
    mod = model.pose_composer.modulator
    grads = {
        k: norm(v)
        for k, v in (
            ("patch", model.patch_adapter.out_proj.weight),
            ("motion", model.motion_adapter.out_proj.weight),
            ("beta_z", model.scale_head.beta_z),
            ("rho_z", model.scale_head.rho_z.out.weight),
            ("beta_t", mod.beta_t),
            ("rho_t", mod.rho_t.out.weight),
            ("dt_res", mod.dt_res.out.weight),
        )
    }
    frozen = sum(v.grad is not None for v in model.parameters() if not v.requires_grad)
    log(
        "gradients",
        dict(lora_nonzero=sum(v > 0 for v in lora), lora_min=min(lora), frozen=frozen, **grads),
    )
    check(min(lora) > 0 and len(lora) == 72 and min(grads.values()) > 0 and frozen == 0)
    model.eval()
    with torch.no_grad():

        def parity(label):
            full = model(x, p)
            stream = model.stream_sequence(x, p)
            values = {i: differences(full, stream, i - 1) for i in (1, 12, 13, 15)}
            log("cross_path." + label, values)
            check(max(max(v.values()) for v in values.values()) < 1e-4)
            return full

        parity("zero")
    opt = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        full = parity("learned")
        altered = x.clone()
        altered[:, 13:] = 1 - altered[:, 13:]
        future = p.map(lambda v: torch.cat((v[:, :13], v[:, 13:].flip(1)), 1))
        diff = differences(full, model(altered, future), slice(0, 13))
        log("prefix_leak", diff)
        check(max(diff.values()) == 0)
        z = small.sparse_depth.clone()
        for f in z.flatten(0, 1):
            f[f > 0] = f[f > 0].flip(0)
        shuffled = replace(small, sparse_depth=z)
        for arm in ARMS[:2]:
            model.arm = arm
            diff = differences(model(x[:, :3], small), model(x[:, :3], shuffled))
            log("shuffle." + arm, diff)
            check((max(diff.values()) == 0) == (arm == ARMS[0]))
    model.arm = ARMS[-1]
    pred = model(x[:, :3], blank)
    empty_loss, _ = lossfn(pred, gt, blank, teacher=pred)
    empty_loss.backward()
    check(all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None))
    angle = so3_geodesic_angle_atan2(torch.eye(3), torch.eye(3)).rad2deg().item()
    check(angle == 0.0)
    log(
        "loss",
        dict(
            identity_deg=angle, empty_loss=empty_loss.item(), immutable=True, empty_grad_finite=True
        ),
    )
    path = OUT / "cpu_resume.pt"
    save_checkpoint(path, model, opt, sched, 1, 3)
    fresh = MetricABot().eval()
    opt2 = torch.optim.AdamW([v for v in fresh.parameters() if v.requires_grad])
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, 30)
    restored = load_checkpoint(path, fresh, opt2, sch2)
    check(
        restored["step"] == 1
        and restored["cursor"] == 3
        and sch2.state_dict() == sched.state_dict()
    )
    check(all(torch.equal(p, q) for p, q in zip(model.parameters(), fresh.parameters())))
    for key, entry in opt.state_dict()["state"].items():
        check(all(torch.equal(v, opt2.state_dict()["state"][key][k]) for k, v in entry.items()))
    with torch.no_grad():
        diff = differences(fresh(x[:, :3], small), model(x[:, :3], small))
    check(max(diff.values()) == 0.0)
    log("resume", dict(step=1, cursor=3, optimizer_equal=True, scheduler_equal=True, **diff))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", choices=("all", "model", "assets"), default="all")
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized()
    torch.set_num_threads(6)
    torch.manual_seed(1701)

    def log(name, value):
        results[name] = value
        print(json.dumps({name: value}), flush=True)

    results = {}
    if args.section in ("all", "model"):
        models(log)
    if args.section in ("all", "assets"):
        from .verify_sensors import verify_physics

        log("physics", verify_physics())
        from .verify_layouts import check_layouts, write_fixture

        fixture = OUT / "layout-fixture"
        write_fixture(fixture)
        log("layout_fixtures", check_layouts(fixture))
        from .bundle import build, verify

        data = pack()
        import gzip, io

        with (
            gzip.open(data, "rb") as compressed,
            tarfile.open(fileobj=io.BytesIO(compressed.read())) as t,
            tarfile.open(M0) as locked,
        ):
            log("packet", json.load(t.extractfile("m1.json")))
            for member in locked:
                check(locked.extractfile(member).read() == t.extractfile(member.name).read())
            log("identical_m0_members", len(locked.getnames()))
        from .eval_m1 import Oxford
        from .pack_oq01_m1 import arrays

        oq = Oxford(data)
        for w in oq.meta["windows"]:
            motion = arrays(oq.tar, "imu/" + w["id"] + ".npz")
            for rings in (0, 4, 8, 16, "32_wh", "64_wh"):
                _, p = oq.frame(w["id"], rings, motion, 2)
                check(p.sparse_depth.shape == (1, 1, 280, 504))
                check((p.sparse_depth.count_nonzero().item() > 0) == bool(rings))
            check(motion["imu_valid"][0] == motion["imu_valid_delayed"][0] == 0)
        oq.tar.close()
        assert 26_000_000 <= data.stat().st_size <= 30 * 1024**2
        manifest = ROOT / "reports/token-surface/manifest.json"
        assert (
            hashlib.sha256(manifest.read_bytes()).hexdigest()
            == "34dcb82ada51043be829918a5669c2301de66f82e4afddbdf3704940153cb7ab"
        )
        files = json.loads(manifest.read_text())["files"]
        assert len(files) == 40 and all(
            hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == v for k, v in files.items()
        )
        diff = subprocess.check_output(
            ["git", "-c", "safe.directory=" + str(ROOT), "-C", str(ROOT), "diff", "--stat", "HEAD"]
        )
        assert not diff
        build()
        log("closure", verify())
        log("hygiene", dict(manifest_files=len(files), tracked_diff_bytes=len(diff)))
    check(not torch.cuda.is_initialized())
    log("cuda_initialized", False)
    (OUT / ("acceptance-" + args.section + ".json")).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
