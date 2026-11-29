"""CPU acceptance on released weights, native paths and the sealed Oxford packet."""

import argparse
import json
import math
import os
import signal
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from .model import MetricABot, causal_scale, load_native
from .packet import blank_packet, make_packet, slice_packet
from .paths import OUT, ROOT, PACKET, arrays
from .losses import rotation_huber


def scale_checks():
    errors = {}
    for dtype, tol in [(torch.float64, 1e-14), (torch.float32, 1e-6)]:
        z = torch.rand(2, 12, 4, 5, dtype=dtype) + 0.5
        ell = torch.randn_like(z).requires_grad_()
        valid = torch.ones_like(z[:, :, 0, 0])
        valid[:, 4:10] = 0
        z[:, 0, 0, :3] = torch.tensor([float("nan"), float("inf"), 0.0001], dtype=dtype)
        z[0, 1, 0, 0] = 0
        base, state = causal_scale(z, ell, valid)
        blank, _ = causal_scale(z, ell, valid * 0)
        assert not blank.count_nonzero()
        assert torch.equal(base[:, 3:4].expand(-1, 6), base[:, 4:10])
        # Scalar oracle uses torch.quantile on each frame's actual support.
        for b in range(2):
            N = D = 0.0
            for j in range(12):
                f = z[b, j]
                ok = torch.isfinite(f) & (f > 1e-3) & valid[b, j].bool()
                v = f[ok].log() - ell[b, j][ok]
                w = 0.75 * v.numel() / (v.numel() + 16)
                N = (1 - w) * N + w * (v.quantile(0.5) if v.numel() else 0.0)
                D = (1 - w) * D + w
                assert abs(base[b, j] - N / max(D, 1e-8)) < tol
        for gamma in (0.5, 2.0):
            scaled, _ = causal_scale(z * gamma, ell, valid)
            err = (scaled - base - math.log(gamma)).abs().max().item()
            assert err < tol, err
            errors[f"{dtype}/{gamma}"] = err
        base.sum().backward()
        assert torch.isfinite(ell.grad).all() and ell.grad.abs().sum() > 0
    return errors


def model_checks():
    from .eval_m1v3 import Oxford
    from .datasets import fixed_twin

    oq = Oxford(PACKET)
    names = oq.meta["cam0"][:15]
    imu = arrays(oq.tar, "imu/continuous.npz")
    items = [oq.frame(name, 8, imu, i) for i, name in enumerate(names)]
    x = torch.nn.functional.interpolate(
        torch.cat([it[0][0] for it in items]), size=(28, 42), mode="area"
    )[None]
    z = torch.zeros(1, 15, 28, 42)
    z[..., ::4, ::3] = 0.7 + 0.6 * torch.rand_like(z[..., ::4, ::3])
    valid = torch.ones(1, 15)
    K = torch.tensor([[21.0, 0, 20.5], [0, 25.2, 13.5], [0, 0, 1]]).expand(1, 15, 3, 3)
    motion = {
        k: torch.cat([getattr(it[1], k) for it in items], 1)
        for k in vars(items[0][1])
        if k.startswith("imu_")
    }
    p = make_packet(K, valid, z, valid, motion)
    oq.tar.close()
    small = slice_packet(p, 0, 3)
    native = load_native()
    with torch.no_grad():
        refs = [
            native(x[:, :3], long_sequence_parallel=True),
            native._inference_stream_sdpa(x[:, :3]),
        ]
    del native
    model = MetricABot().eval()
    with torch.no_grad():
        for func, ref in zip((model.forward_clip, model.stream_sequence), refs):
            for packet in (small, blank_packet(small)):
                out = func(x[:, :3], packet)
                for key, value in ref.items():
                    if torch.is_tensor(value):
                        assert torch.equal(
                            out[key].contiguous().view(torch.uint8),
                            value.contiguous().view(torch.uint8),
                        ), key
                assert not out["d_R"].count_nonzero()
        model.g.fill_(1.0)
        model.pose_composer.rot_res_head.out.weight.normal_(std=0.003)
        model.patch_adapter.out_proj.weight.normal_(std=0.0001)
        model.motion_adapter.out_proj.weight.normal_(std=0.0001)
    # Isolate the direct residual path from all visual routes into the adapters.
    emb = model.motion_adapter(small)[1]
    pair = torch.randn(1, 3, 512)
    dr = model.pose_composer.rotation_residual(pair, emb)
    assert not model.pose_composer.rotation_residual(
        pair, torch.zeros_like(emb)
    ).count_nonzero()
    assert not model.motion_adapter(blank_packet(small))[1].count_nonzero()
    exp = model.network.camera_head._rotvec_to_mat
    loss = 5 * rotation_huber(exp(dr), exp(torch.ones_like(dr) * 0.08)).mean()
    loss.backward()
    norms = [
        p.grad.norm().item()
        for p in (
            model.motion_adapter.mlp[0].weight,
            model.pose_composer.rot_res_head.out.weight,
        )
    ]
    assert all(math.isfinite(v) and v > 0 for v in norms)

    def chunks(imgs, packet):
        state, parts = None, []
        for i, j in ((0, 7), (7, 15)):
            out, state = model.forward_chunk(
                imgs[:, i:j], slice_packet(packet, i, j), state
            )
            parts.append(out)
        assert state.frames == 15 and state.kv[0][0].shape[2] == 11
        return {k: torch.cat([o[k] for o in parts], 1) for k in parts[0]}

    with torch.no_grad():
        altered = x.clone()
        altered[:, 13:] = 1 - altered[:, 13:]
        future = p.map(lambda v: torch.cat((v[:, :13], v[:, 13:].flip(1)), 1))
        for gamma in (0.5, 2.0):
            twin = fixed_twin(small, gamma)
            assert (
                model.patch_adapter(twin) - model.patch_adapter(small)
            ).abs().max() < 1e-6
            assert all(
                torch.equal(a, b)
                for a, b in zip(model.motion_adapter(twin), model.motion_adapter(small))
            )
        clip = model(x, p)
        changed = model(altered, future)
        assert all(torch.equal(clip[k][:, :13], changed[k][:, :13]) for k in clip)
        paths = []
        for func in (chunks, model.stream_sequence):
            out = func(x, p)
            perturbed = func(altered, future)
            for k in out:
                assert torch.equal(out[k][:, :13], perturbed[k][:, :13]), (
                    "future leak",
                    k,
                )
            paths.append(out)
        errors = {k: (paths[0][k] - paths[1][k]).abs().max().item() for k in paths[0]}
        assert max(errors.values()) < 1e-5, errors
        out = paths[0]
        visual = out["R_q"] @ exp(out["c"])
        assert torch.equal(exp(out["d_R"]) @ visual, out["adj_rel_poses"][..., :3, :3])
        assert (
            visual @ exp(out["d_R"]) - out["adj_rel_poses"][..., :3, :3]
        ).abs().max() > 1e-6
    return dict(identity=0.0, prefix_leak=0.0, parity=errors, rotation_grad_norms=norms)


def fixture(root):
    """Create tiny chronological camera streams in all three on-disk training layouts."""
    from .datasets import LAYOUT
    import cv2
    from scipy.spatial.transform import Rotation

    n = 78
    t = np.arange(n) * 0.1
    K = np.array([[24.0, 0, 20.5], [0, 23.0, 13.5], [0, 0, 1]], dtype="f4")
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = 0.06 * t**2
    poses[:, :3, :3] = Rotation.from_rotvec(
        np.outer(0.04 * t**2, [0, 0, 1])
    ).as_matrix()
    y, x = np.indices((28, 42))
    z = (2 + x * 0.01 + y * 0.01).astype("f4")
    for domain, sub in (
        ("arkit", "Training/111"),
        ("vkitti", "Scene01/clone/Camera_0"),
        ("tartan", "House__cam"),
    ):
        path = root / LAYOUT[domain] / sub
        dirs = {
            "vkitti": [""],
            "arkit": ["vga_wide", "lowres_depth"],
            "tartan": ["images", "depths", "masks", "cameras"],
        }
        for d in dirs[domain]:
            (path / d).mkdir(exist_ok=True, parents=True)
        names = []
        for i in range(n):
            name = f"{i:05}"
            img = np.stack(
                [(x * 3 + i) % 256, (y * 4 + i) % 256, (x * y + i) % 256], -1
            ).astype("u1")
            if domain == "tartan":
                cv2.imwrite(str(path / "images" / (name + ".jpg")), img)
                np.save(path / "depths" / name, z)
                np.save(path / "masks" / name, z < 0)
                np.savez(
                    path / "cameras" / name, camera_intrinsics=K, camera_pose=poses[i]
                )
            elif domain == "arkit":
                name = f"111_{t[i]:.3f}"
                names.append(name + ".png")
                cv2.imwrite(str(path / "vga_wide" / (name + ".jpg")), img)
                cv2.imwrite(
                    str(path / "lowres_depth" / (name + ".png")),
                    (z * 1000).astype("u2"),
                )
            else:
                cv2.imwrite(str(path / (name + "_rgb.jpg")), img)
                cv2.imwrite(str(path / (name + "_depth.png")), (z * 100).astype("u2"))
                np.savez(
                    path / (name + "_cam"), camera_intrinsics=K, camera_pose=poses[i]
                )
        if domain == "arkit":
            np.savez(
                path / "new_scene_metadata",
                images=names,
                trajectories=poses,
                intrinsics=np.tile([42, 28, 24, 23, 20.5, 13.5], (n, 1)),
            )


def resume_check(root):
    import sys

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "token_field.m1v3.train_m1v3",
        "--device",
        "cpu",
        "--data_root",
        str(root / "data"),
        "--steps",
        "3",
        "--clip_len",
        "3",
        "--micro_batch",
        "1",
        "--grad_accum",
        "1",
        "--workers",
        "0",
        "--width",
        "42",
        "--height",
        "28",
    ]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="5",
        MKL_NUM_THREADS="5",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def run(name, *, interrupt=False, resume=False):
        args = cmd + ["--output", str(root / name)] + (["--resume"] if resume else [])
        sent = False
        with subprocess.Popen(
            args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as proc:
            for line in proc.stdout:
                if interrupt and not sent and line.startswith('{"step"'):
                    proc.send_signal(signal.SIGTERM)
                    sent = True
                if not line.startswith('{"step"'):
                    print(line.rstrip(), flush=True)
            assert proc.wait() == 0
        assert sent == interrupt
        return torch.load(
            root / name / "resume.pt", weights_only=True, map_location="cpu"
        )

    mid = run("preempted", interrupt=True)
    assert 0 < mid["step"] < 3 and mid["cursor"] == mid["step"]
    after = run("preempted", resume=True)
    ref = run("control")

    def exact(a, b):
        if isinstance(a, torch.Tensor):
            assert torch.equal(
                a.contiguous().reshape(-1).view(torch.uint8),
                b.contiguous().reshape(-1).view(torch.uint8),
            )
        elif isinstance(a, dict):
            assert a.keys() == b.keys()
            for k in a:
                exact(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b)
            for i, j in zip(a, b):
                exact(i, j)
        else:
            assert a == b

    exact(after, ref)
    final = torch.load(root / "preempted/last.pt", weights_only=True)
    exact(final["weights"], ref["weights"])
    assert final["g"] == torch.tensor(0.03) and "optimizer" not in final
    return dict(
        signal="SIGTERM",
        interrupted_step=mid["step"],
        resumed_step=after["step"],
        trainable_tensors=len(after["weights"]),
        optimizer_states=len(after["optimizer"]["state"]),
    )


def sensor_checks(root):
    from .datasets import MetricDataset, regime
    from .eval_m1v3 import Oxford, zero_motion
    from .sensors import draw_lever_arm, simulate_forster_imu_from_poses, GRAVITY
    from .verify_sensors import verify_physics
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(1701)
    arms = [draw_lever_arm(rng) for _ in range(128)]
    max_arm = max(np.linalg.norm(r) for r in arms)
    assert 0 < max_arm <= 0.08
    strata = [regime(i) for i in range(4800)]
    from collections import Counter

    for chunk in range(0, 4800, 8):
        rows = strata[chunk : chunk + 8]
        assert sum(r[2] for r in rows) == 1
        assert Counter(r[:2] for r in rows) == {
            ("aligned", True): 2,
            ("aligned", False): 2,
            ("outage", True): 1,
            ("outage", False): 1,
            ("imu_only", True): 2,
        }
    twins = [(r[3], r[4]) for r in strata if r[3] != "none"]
    assert len(twins) == 900
    assert all(x[0] != y[0] for x, y in zip(twins, twins[1:]))
    assert set(Counter(twins).values()) == {225}
    ds = MetricDataset(root, size=(42, 28))
    for i in range(8):
        ex = ds[i]
        packet = ex["packet"]
        if ex["regime"] == "outage":
            missing = torch.where(packet.lidar_valid[0] == 0)[0]
            assert (
                len(missing) == 6 and missing[0] > 0 and missing[-1] - missing[0] == 5
            )
            assert packet.valid_frac[0, : missing[0]].sum() > 0
        if ex["long_gap"]:
            gap = packet.imu_dt.expm1()
            assert ((gap >= 1.1 - 1e-6) & (gap <= 5.5 + 1e-6)).sum() == 1
    t = np.arange(121) * 0.1
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, :3, :3] = Rotation.from_rotvec(
        np.outer(0.045 * t * t, [0, 0, 1])
    ).as_matrix()
    poses[:, 0, 3] = 0.02 * t * t
    ids = [0, 8, 60, 68]

    def simulate(native, clock, keys, gamma=1.0):
        return simulate_forster_imu_from_poses(
            native,
            clock,
            GRAVITY["arkit"],
            rng,
            keyframes=keys,
            lever_arm=arms[0],
            scale_gamma=gamma,
            add_noise=False,
        )

    measured = simulate(poses, t, ids)
    earlier = simulate(poses[:61], t[:61], ids[:3])
    for k, v in earlier.items():
        np.testing.assert_array_equal(v, measured[k][:3])
    doubled = simulate(poses, t, ids, 2.0)
    for k in ("imu_dt", "imu_valid", "imu_rotvec"):
        np.testing.assert_array_equal(measured[k], doubled[k])
    assert (
        measured["imu_valid"][2]
        and abs(np.expm1(measured["imu_dt"][2, 0]) - 5.2) < 1e-6
    )
    gt = Rotation.from_matrix(poses[8, :3, :3].T @ poses[60, :3, :3])
    error = lambda v: (Rotation.from_rotvec(v).inv() * gt).magnitude()
    # Compare two equal-duration intervals at different physical times.
    delayed = simulate(poses, t, [0, 52])
    assert error(measured["imu_rotvec"][2]) < error(delayed["imu_rotvec"][1])
    perturbed = poses.copy()
    phase = np.linspace(0, 1, 53)
    # Same endpoint positions, different terminal velocity. Endpoint interpolation
    # would miss this acceleration signal from the intervening native samples.
    perturbed[8:61, 0, 3] += 0.25 * phase**2 * (1 - phase)
    intervention = simulate(perturbed, t, ids)
    assert (
        intervention["imu_valid"][2]
        and np.max(np.abs(intervention["imu_acc_v"][2] - measured["imu_acc_v"][2]))
        > 1e-6
    )
    oq = Oxford(PACKET)
    names = oq.meta["cam0"]
    motion = arrays(oq.tar, "imu/continuous.npz")
    truth = oq.truth(names)
    for rings in (0, "0"):
        _, packet = oq.frame(names[1], rings, motion, 1)
        assert not packet.lidar_valid.any() and not packet.sparse_depth.any()
    _, aligned = oq.frame(names[9], 8, motion, 9, match_support=True)
    _, late = oq.frame(names[9], 8, motion, 9, match_support=True, delayed=True)
    zero = zero_motion(aligned)
    assert torch.equal(aligned.imu_valid, late.imu_valid) and torch.equal(
        zero.imu_valid, aligned.imu_valid
    )
    assert torch.equal(aligned.sparse_depth, late.sparse_depth) and torch.equal(
        aligned.sparse_depth, zero.sparse_depth
    )
    ok = (motion["imu_valid"] * motion["imu_valid_delayed"])[1:] > 0.5
    gt = Rotation.from_matrix(
        truth[:-1, :3, :3].transpose(0, 2, 1) @ truth[1:, :3, :3]
    )[ok]
    errors = [
        np.rad2deg((Rotation.from_rotvec(motion[k][1:][ok]).inv() * gt).magnitude())
        for k in ("imu_rotvec", "imu_rotvec_delayed")
    ]
    assert np.median(errors[0]) < np.median(errors[1])
    oq.tar.close()
    return dict(
        **verify_physics(),
        max_lever_m=max_arm,
        native_gap_s=5.2,
        twins=len(twins),
        oxford_zero_ring_valid=0.0,
        oxford_matched_delayed_deg=[float(np.median(e)) for e in errors],
    )


def long_check(root):
    from .train_m1v3 import long_distill, diagnose, ramp
    from .datasets import collate
    from .datasets import MetricDataset

    ds = MetricDataset(root, clip_len=48, size=(42, 28))
    model = MetricABot().train()
    model.network.encoder.eval()
    teacher = MetricABot().eval().requires_grad_(False)
    with torch.no_grad():
        model.pose_composer.dt_res.out.bias.fill_(0.01)
    loss = long_distill(model, teacher, ds, 0, torch.device("cpu"))
    grad = model.pose_composer.dt_res.out.weight.grad
    assert loss > 0 and grad.isfinite().all() and grad.norm() > 0
    diagnostics = diagnose(
        model,
        teacher,
        collate([MetricDataset(root, size=(42, 28))[0]]),
        torch.device("cpu"),
    )
    assert all(
        math.isfinite(norm)
        for groups in diagnostics.values()
        for norm in groups.values()
    )
    assert diagnostics["sensor/pose_r"]["rot_res_head"] > 0
    assert all(ramp(i) == min(i, 100) / 100 for i in range(1201))
    return dict(
        chunks=4,
        frames=48,
        loss=loss.item(),
        grad_norm=grad.norm().item(),
        diagnostic_objectives=len(diagnostics),
    )


def release_checks(temp):
    import hashlib
    import sys
    import tarfile
    from . import bundle_v3
    from .paths import PACKET_SHA256

    manifest = ROOT / "reports/token-surface/manifest.json"
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    assert (
        sha(manifest)
        == "34dcb82ada51043be829918a5669c2301de66f82e4afddbdf3704940153cb7ab"
    )
    locked = json.loads(manifest.read_text())["files"]
    assert len(locked) == 40 and all(sha(ROOT / k) == v for k, v in locked.items())
    assert sha(PACKET) == PACKET_SHA256
    git = [
        "git",
        "-c",
        "safe.directory=" + str(ROOT),
        "-C",
        str(ROOT),
        "diff",
        "HEAD",
        "--exit-code",
    ]
    subprocess.run(git, check=True)
    first, second = (temp / k for k in ("build1", "build2"))
    for out in (first, second):
        bundle_v3.build(out)
        bundle_v3.verify(out)
    assert all(
        (first / k).read_bytes() == (second / k).read_bytes()
        for k in ("m1v3_source.tar", "SOURCE_BUNDLE.sha256")
    )
    unpacked = temp / "extracted"
    with tarfile.open(first / "m1v3_source.tar") as tar:
        tar.extractall(unpacked)
    env = dict(os.environ, PYTHONPATH=str(unpacked), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "SOURCE_BUNDLE.sha256"], cwd=unpacked, check=True
    )
    for module in ("train_m1v3", "eval_m1v3"):
        subprocess.run(
            [sys.executable, "-m", "token_field.m1v3." + module, "--help"],
            cwd=unpacked,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    subprocess.run(
        ["bash", "-n", "token_field/m1v3/run_m1v3.sbatch"], cwd=unpacked, check=True
    )
    bundle_v3.build()
    assert sha(first / "m1v3_source.tar") == sha(bundle_v3.OUT / "m1v3_source.tar")
    subprocess.run(git, check=True)
    return dict(**bundle_v3.verify(), locked_files=40, tracked_diff_bytes=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--section",
        choices=("all", "model", "sensors", "resume", "long", "release"),
        default="all",
    )
    section = p.parse_args().section
    assert (
        os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized()
    )
    torch.set_num_threads(5)
    torch.manual_seed(1701)
    report = {}

    def record(key, value):
        report[key] = value
        print(json.dumps({key: value}, allow_nan=False), flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if section in ("all", "model"):
            record("recurrence", scale_checks())
            record("native_model", model_checks())
        if section in ("all", "sensors", "resume", "long"):
            fixture(tmp / "data")
        if section in ("all", "sensors"):
            record("sensors", sensor_checks(tmp / "data"))
        if section in ("all", "long"):
            record("long_stream", long_check(tmp / "data"))
        if section in ("all", "resume"):
            record("atomic_resume", resume_check(tmp))
        if section in ("all", "release"):
            record("release", release_checks(tmp))
    assert not torch.cuda.is_initialized()
    record("cuda_initialized", False)
    record("verdict", "PASS")
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / ("acceptance-" + section + ".json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
