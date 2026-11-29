"""CPU-only verification suite for Stage 0 Track A (packets, K'=AK, SDPA parity, gauge, bundle)."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, "/home/asus/Research/lingbot-map-v2-ref")

from lingbot_map2.aggregator.base import finish_global, unpack_tokens
from lingbot_map2.heads.camera_head import CameraHead
from lingbot_map2.layers.block import Block
from lingbot_map2.layers.rope import DinoV3RotaryPositionEmbedding2D, PositionGetter, WanRotaryPosEmbed
from token_field.stage0_lingbot_v2.bundle_stage0 import build_bundle
from token_field.stage0_lingbot_v2.eval_lingbot_v2 import OQ01_SHA, arrays_from_tar, open_tar_auto, rgb_from_tar
from token_field.stage0_lingbot_v2.math_utils import (
    cover_resize_with_K,
    so3_angle_deg,
    so3_exp,
    so3_log,
    trajectory_metrics,
)
from token_field.stage0_lingbot_v2.sdpa_stream import SDPACausalStream, forward_packed_differentiable
from token_field.stage0_lingbot_v2.zero_train_gauge import (
    causal_lidar_gauge,
    multi_interval_vio_scale,
    so3_complementary_fusion,
)

ROOT = Path(__file__).resolve().parents[2]


class _TinyAggregator(nn.Module):
    def __init__(self, dim=64, heads=4, layers=2):
        super().__init__()
        self.rope = DinoV3RotaryPositionEmbedding2D(base=100)
        self.position_getter = PositionGetter()
        self.frame_blocks = nn.ModuleList([Block(dim, heads, rope=self.rope) for _ in range(layers)])
        self.global_blocks = nn.ModuleList([Block(dim, heads, rope=self.rope) for _ in range(layers)])
        self.proj = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, dim) * 0.02)
        self.register_token = nn.Parameter(torch.randn(1, 2, 4, dim) * 0.02)
        self.rope3d = WanRotaryPosEmbed(
            attention_head_dim=dim // heads,
            patch_size=(64, 32, 32),
            max_seq_len=64,
            theta=10000.0,
            spatial_normalize_coords="max",
        )

    def embed(self, images, start):
        _, frames, _, h, w = images.shape
        patches = self.proj(images[0]).flatten(2).transpose(1, 2)
        special = []
        for tmpl in (self.camera_token, self.register_token):
            if start == 0:
                v = torch.cat((tmpl[:, :1], tmpl[:, 1:].expand(1, frames - 1, -1, -1)), dim=1)
            else:
                v = tmpl[:, 1:].expand(1, frames, -1, -1)
            special.append(v.reshape(frames, -1, patches.shape[-1]))
        tokens = torch.cat((*special, patches), dim=1)
        pos = self.position_getter(frames, h // 16, w // 16, device=images.device) + 1
        pos = torch.cat((torch.zeros(frames, 5, 2, dtype=pos.dtype, device=images.device), pos), dim=1)
        rope = self.rope3d(frames, h // 16, w // 16, 5, device=images.device, f_start=start, f_end=start + frames)
        return tokens, pos, rope


class _TinyNative(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = _TinyAggregator(dim=128, heads=2, layers=24)
        self.camera_head = CameraHead(dim_in=256, num_heads=4, trunk_depth=2)
        with torch.no_grad():
            self.camera_head.pose_branch.fc2.bias[7:9].fill_(1.0)
        self.depth_head = None


def test_math_and_packets():
    # 1) SO(3) exp/log roundtrip
    rng = np.random.default_rng(7)
    w = rng.normal(0, 0.7, size=(50, 3))
    w_rec = so3_log(so3_exp(w))
    assert np.max(np.abs(w - w_rec)) < 1e-11
    assert np.max(np.abs(so3_angle_deg(np.eye(3)))) < 1e-12

    # 2) All 4 sealed packets parse + exact K'=AK
    oq_tar, oq_sha = open_tar_auto(ROOT / "runs/token-field-gate-m1/oq01_m1_data.tar")
    assert oq_sha == OQ01_SHA
    oq_meta = json.load(oq_tar.extractfile("manifest.json"))
    assert len(oq_meta["cam0"]) == 352
    rgb0 = rgb_from_tar(oq_tar, f"rgb/{oq_meta['cam0'][0]}.jpg")
    K0 = np.asarray(oq_meta["K"], dtype=np.float32)
    rgb_r, K_r, _ = cover_resize_with_K(rgb0, K0, (512, 288))
    assert rgb_r.shape == (288, 512, 3)
    assert abs(K_r[0, 0] - 259.0) < 0.2 and abs(K_r[0, 2] - 255.5) < 0.2
    oq_tar.close()

    extra_dir = ROOT / "runs/token-field-sota-bench/extra_packets"
    for fname, n_exp, valid_exp in (
        ("hilti_f6_run1.tar", 219, 219),
        ("oxford_blenheim02.tar", 365, 360),
        ("oxford_bodleian02.tar", 307, 304),
    ):
        tf, _ = open_tar_auto(extra_dir / fname)
        m = json.load(tf.extractfile("manifest.json"))
        ids = m["cam0"]
        assert len(ids) == n_exp
        val = sum(bool(m["frames"][fid].get("score_valid", True)) for fid in ids)
        assert val == valid_exp, (fname, val, valid_exp)
        if fname == "hilti_f6_run1.tar":
            poses = np.stack([m["frames"][fid]["T_world_cam"] for fid in ids], axis=0)
            imu = arrays_from_tar(tf, "imu/continuous.npz")
            # Test VIO scale recovery at planted scale 5.0
            p_scaled = poses.copy()
            p_scaled[:, :3, 3] /= 5.0
            v = multi_interval_vio_scale(
                p_scaled, imu["imu_rotvec"], imu["imu_acc_v"], imu["imu_acc_p"], imu["imu_dt"], imu["imu_valid"], lag=3
            )
            assert v["valid"] and abs(v["sigma_deming"] - 5.0) / 5.0 < 0.05, v
            # Test SO(3) exact identity at imu_valid=0
            p_id = so3_complementary_fusion(poses, imu["imu_rotvec"], np.zeros(len(ids)), alpha=0.8)
            assert np.array_equal(p_id, poses)
            # Test zero-teleport live gauge
            z_pred = [np.ones((288, 512), dtype=np.float32)] * 20
            z_obs = [np.full((288, 512), 2.0, dtype=np.float32)] * 10 + [np.zeros((288, 512), dtype=np.float32)] * 10
            lv = [1.0] * 10 + [0.0] * 10
            g = causal_lidar_gauge(poses[:20], z_pred, z_obs, lv)
            assert abs(g["final_sigma"] - 2.0) < 0.05
        tf.close()
    print("[PASS] math_utils, all 4 sealed packets, VIO lag=3 scale, SO(3) identity, and live gauge")


def test_sdpa_parity():
    torch.manual_seed(0)
    net = _TinyNative().eval()
    imgs = torch.rand(1, 10, 3, 64, 64)  # 4x4 patches, A=3, W=4 -> evicts at frame 7!
    stream = SDPACausalStream(net, scale_frames=3, window=4, dtype=torch.float32, export_layer11=True)
    seq_poses = []
    for t in range(10):
        res = stream.step(imgs[:, t : t + 1], depth=False)
        if res is not None:
            seq_poses.append(res["poses_c2w"])
    seq_poses = np.concatenate(seq_poses, axis=0)

    # Differentiable packed frame-masked forward (exact same A=3, W=4, chronological CameraHead)
    with torch.no_grad():
        pose_enc, _ = forward_packed_differentiable(net, imgs, scale_frames=3, window=4)
    from lingbot_map2.utils.pose_enc import decode_predictions
    packed_poses = decode_predictions({"pose_enc": pose_enc}, (64, 64), output_device="cpu")["poses_c2w"]
    max_err = float(np.abs(seq_poses - packed_poses).max())
    assert max_err < 1e-5, f"SDPA parity error too large: {max_err}"
    # Verify future-frame causality: perturbing frame 9 must NOT change frame 7!
    imgs2 = imgs.clone()
    imgs2[:, 9] = torch.rand_like(imgs2[:, 9])
    with torch.no_grad():
        pe2, _ = forward_packed_differentiable(net, imgs2, scale_frames=3, window=4)
    p2 = decode_predictions({"pose_enc": pe2}, (64, 64), output_device="cpu")["poses_c2w"]
    assert float(np.abs(packed_poses[:9] - p2[:9]).max()) < 1e-6
    # Verify layer-11 export shape: [10, 5 + 16, 128]
    h11 = torch.cat(stream.layer11_compressed, dim=0)
    assert tuple(h11.shape) == (10, 21, 128), h11.shape
    print(f"[PASS] SDPA sequential vs packed parity (max_err={max_err:.2e}), causality, eviction & layer11 export")


def test_bundle():
    import tarfile, tempfile
    out_dir, _ = build_bundle()
    subprocess.run(["sha256sum", "--strict", "-c", "SOURCE_BUNDLE.sha256"], cwd=out_dir, check=True)
    # Isolated extracted-tar import test (catches missing bundle deps before Slurm!)
    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(out_dir / "stage0_source.tar") as tf:
            tf.extractall(td)
        env = dict(PYTHONPATH=td, CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
        subprocess.run(
            [sys.executable, "-s", "-c", "import token_field.stage0_lingbot_v2.eval_lingbot_v2 as m; assert hasattr(m, 'main')"],
            env=env,
            cwd=td,
            check=True,
        )
    assert not torch.cuda.is_initialized()
    print(f"[PASS] Immutable bundle built, SHA-256 verified, and isolated tar import OK at {out_dir}")


if __name__ == "__main__":
    test_math_and_packets()
    test_sdpa_parity()
    test_bundle()
    print("ALL STAGE 0 TRACK A CPU CHECKS PASSED.")
