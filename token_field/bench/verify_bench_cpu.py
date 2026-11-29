"""CPU acceptance for the sealed packet, upstream interfaces and both scoring protocols."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import eval_sota_oq01 as b
from .build_sota_bundle import BENCH_FILES


def imports():
    for name in sorted(BENCH_FILES):
        path = Path(__file__).with_name(name)
        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")
        else:
            subprocess.run(["bash", "-n", path], check=True)
    from mapanything.models.mapanything import MapAnything
    from mdm.model.v2 import MDMModel
    from omnivggt.models.omnivggt import OmniVGGT
    from lingbot_map.models.gct_stream import GCTStream
    assert all(issubclass(c, torch.nn.Module) for c in (MapAnything, OmniVGGT, MDMModel, GCTStream))


def chaining():
    n = 352
    t = np.arange(n)
    truth = np.tile(np.eye(4), (n, 1, 1))
    truth[:, :3, 3] = np.stack((t, 5 * np.sin(t / 7), 4 * np.cos(t / 9)), -1)
    truth[:, :3, :3] = Rotation.from_euler("z", t / 19).as_matrix()
    calls = []

    def infer(ids):
        calls.append(list(ids))
        local = np.linalg.inv(truth[ids[0]]) @ truth[ids]
        local[:, :3, 3] *= factor
        return local

    for factor in (1., 2.5):
        calls.clear()
        est = b.sliding_route(list(t), infer)
        assert calls == [list(range(s, min(s + 12, n))) for s in range(0, n - 4, 8)]
        expected = np.linalg.inv(truth[0]) @ truth
        expected[:, :3, 3] *= factor
        np.testing.assert_allclose(est, expected, atol=1e-8)
        result = b.trajectory(est, truth)
        if factor == 1.:
            ate = result["rigid_ate_m"]
            assert ate < 1e-6 and result["end_m"] < 1e-6
        else:
            assert result["rigid_ate_m"] > 1 and abs(result["sim3_scale"] - 1 / factor) < 1e-8
    aligned = truth[:4].copy()
    aligned[:, 1:3, 3] = 0  # four collinear centers, arbitrary world gauge
    local = np.linalg.inv(truth[66]) @ aligned
    np.testing.assert_allclose(b.rigid_overlap(local, aligned) @ local, aligned, atol=1e-9)
    # Near-collinear straight walk with 2cm lateral jitter must NOT roll-flip!
    rng = np.random.default_rng(7)
    noisy = local.copy()
    noisy[:, 1:3, 3] += rng.normal(0, 0.02, size=(4, 2))
    r_est = b.rigid_overlap(noisy, aligned)[:3, :3]
    r_true = truth[66, :3, :3]
    ang_deg = np.rad2deg(np.arccos(np.clip((np.trace(r_est.T @ r_true) - 1) / 2, -1, 1)))
    assert ang_deg < 1e-6, f"collinear jitter roll-flip: {ang_deg} deg"
    return f"44 windows, raw ATE {ate:.3e} m, 2.5x scale preserved, jitter-safe"


def packet_checks(p):
    counts = []
    for block in p.windows:
        score = b.arrays(p.tar, f"score/{block['id']}.npz")
        counts.append(int(score["frustum"].sum()))
        for name in block["frames"]:
            for ring in b.RINGS:
                z = p.depth(name, ring)
                assert z.shape == b.HW and z.dtype == np.float32 and np.isfinite(z).all()
                assert (z >= 0).all() and (z == 0).any()
                assert bool(z.any()) == bool(ring)
    assert sum(counts) == 1104
    length = np.linalg.norm(np.diff(p.truth(p.route)[:, :3, 3], axis=0), axis=1).sum()
    assert abs(length - 392.25) < .01
    for name in p.route:
        assert all(p.depth(name, ring).any() for ring in (16, 8, 4))
    return f"13 blocks, {sum(counts)} frustum rays, {len(p.route)} frames, {length:.3f} m"


def upstream_inputs(p):
    from mapanything.utils.inference import validate_input_views_for_inference, preprocess_input_views_for_inference
    from mapanything.utils.geometry import normalize_depth_using_non_zero_pixels
    from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT
    from omnivggt.models.omnivggt_aggregator import ZeroAggregator
    from mdm.utils.geo import depth_to_pointcloud
    # A small actual OmniVGGT aggregator exercises its full conditional branches with
    # the native patch grid and absent camera inputs.
    agg = ZeroAggregator(patch_embed="conv", depth=1, embed_dim=32, num_heads=2).eval()
    cpu = torch.device("cpu")
    for ring in b.RINGS:
        frames = [p.observation(n, ring) for n in p.windows[0]["frames"]]
        views = b.map_views(frames, ring)
        internal = preprocess_input_views_for_inference(validate_input_views_for_inference(views))
        norm = IMAGE_NORMALIZATION_DICT["dinov2"]
        for f, v, iv in zip(frames, views, internal):
            assert set(vars(f)) == {"image", "K", "depth"}
            assert set(v) == ({"img", "intrinsics", "data_norm_type"} | ({"is_metric_scale", "depth_z"} if ring else set()))
            assert v["data_norm_type"] == ["dinov2"] and v["img"].shape == (1, 3, *b.HW)
            assert 0 <= f.image.min() <= f.image.max() <= 1
            torch.testing.assert_close(v["img"][0] * norm.std[:, None, None] + norm.mean[:, None, None], f.image)
            torch.testing.assert_close(v["intrinsics"][0], f.K)
            if ring:
                assert v["depth_z"].shape == (1, *b.HW) and bool(v["is_metric_scale"][0])
                ray_depth = iv["depth_along_ray"]
                assert ray_depth.shape == (1, *b.HW, 1)
                normalized, factor = normalize_depth_using_non_zero_pixels(ray_depth, return_norm_factor=True)
                assert factor > 0 and torch.equal(normalized[0, ..., 0] > 0, f.depth > 0)
                torch.testing.assert_close(ray_depth * iv["ray_directions_cam"][..., 2:], f.depth[None, ..., None])
                mdm = b.mdm_inputs(f, cpu)
                assert set(mdm) == {"image", "depth_in", "intrinsics", "use_fp16", "apply_mask"}
                assert mdm["apply_mask"] is True and mdm["depth_in"].shape == b.HW
                assert mdm["image"].shape == (1, 3, *b.HW) and torch.equal(mdm["image"][0], f.image)
                assert torch.equal(mdm["depth_in"], f.depth)
                xyz = depth_to_pointcloud(f.depth[None], mdm["intrinsics"])[0].numpy()
                np.testing.assert_allclose(xyz, b.calibrated(xyz, p.K), rtol=3e-7, atol=1e-6)
        inputs = b.omni_inputs(frames, ring, cpu)
        assert set(inputs) == {"images", "mask", "depth", "depth_gt_index", "camera_gt_index"}
        assert inputs["camera_gt_index"] == [] and inputs["depth_gt_index"] == ([0, 1, 2] if ring else [])
        assert inputs["depth"].shape == (1, 3, *b.HW, 1) and inputs["images"].shape == (1, 3, 3, *b.HW)
        assert torch.equal(inputs["mask"], inputs["depth"][..., 0] > 0)
        assert torch.equal(inputs["depth"][0, ..., 0], torch.stack([f.depth for f in frames]))
        if ring in (0, 16):
            output, offset = agg.inference(extrinsics=None, intrinsics=None, **inputs)
            assert output[-1].shape[2] - offset == 36 * 20
        if ring:
            normalized = agg.normalize_depth(inputs["depth"], inputs["mask"])[..., 0]
            assert torch.equal(normalized > 0, inputs["mask"])
            torch.testing.assert_close(normalized[inputs["mask"]].mean(), torch.tensor(1.))


def pose_checks(p):
    from lingbot_map.utils.pose_enc import extri_intri_to_pose_encoding as ling_encode
    from omnivggt.utils.pose_enc import extri_intri_to_pose_encoding as omni_encode
    from mapanything.utils.geometry import convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap
    from mapanything.utils.inference import postprocess_model_outputs_for_inference
    c2w = torch.eye(4)
    c2w[:3, :3] = torch.tensor(Rotation.from_euler("xyz", [.3, -.2, .7]).as_matrix())
    c2w[:3, 3] = torch.tensor([1., 2., 3.])
    K = torch.tensor(p.K)[None, None]
    pose = ling_encode(c2w[None, None, :3], K, b.HW)
    xyz, recovered = b.ling_output(dict(pose_enc=pose, depth=torch.ones(1, 1, *b.HW, 1)), True)
    np.testing.assert_allclose(recovered, c2w.numpy(), atol=2e-6)
    assert xyz.shape == (*b.HW, 3) and (xyz[..., 2] == 1).all()
    local = torch.tensor([.3, .7, 4.])
    world = c2w[:3, :3] @ local + c2w[:3, 3]
    pose = omni_encode(torch.linalg.inv(c2w)[None, None, :3], K, b.HW)
    points, recovered = b.omni_output(dict(pose_enc=pose, world_points=world.reshape(1, 1, 1, 1, 3)), True)
    np.testing.assert_allclose(points.ravel(), local, atol=1e-6)
    np.testing.assert_allclose(recovered[0], c2w.numpy(), atol=2e-6)
    quat = torch.tensor(Rotation.from_matrix(c2w[:3, :3]).as_quat()).float()[None]
    trans = c2w[None, :3, 3]
    directions = (local / local.norm()).reshape(1, 1, 1, 3)
    mapped = convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(directions, local.norm().reshape(1, 1, 1, 1), trans, quat)
    torch.testing.assert_close(mapped.flatten(), world)
    view = b.map_views([p.observation(p.route[0], 0)], 0)
    out = postprocess_model_outputs_for_inference([dict(cam_trans=trans, cam_quats=quat)], view,
                                                 apply_mask=False, mask_edges=False)
    torch.testing.assert_close(out[0]["camera_poses"][0], c2w)


def mdm_attention():
    from mdm.model.dinov2_rgbd.layers.block import NestedTensorBlock
    from mdm.model.dinov2_rgbd.layers.attention import MemEffAttention
    # With one image, upstream's block-diagonal mask permits every retained
    # token pair. Check the wrapped block against explicit dense softmax.
    block = NestedTensorBlock(dim=32, num_heads=4, attn_class=MemEffAttention).eval()
    x = torch.randn(1, 31, 32)
    q, k, v = block.attn.qkv(block.norm1(x)).reshape(1, 31, 3, 4, 8).permute(2, 0, 3, 1, 4)
    attention = torch.softmax((q @ k.transpose(-2, -1)) / np.sqrt(8), dim=-1) @ v
    y = x + block.ls1(block.attn.proj(attention.transpose(1, 2).reshape_as(x)))
    expected = y + block.ls2(block.mlp(block.norm2(y)))
    b.mdm_single_image_block(block)
    actual, = block([x])
    torch.testing.assert_close(actual, expected)


def mask_checks():
    from token_field.m1.oq_metrics import triangle
    rng = np.random.default_rng(9)
    y, x = np.indices((12, 15), dtype="f4")
    xyz = np.stack((x, y, rng.uniform(2., 4., x.shape)), -1)
    xyz[rng.random(x.shape) < .18] = np.inf
    o = np.c_[rng.uniform(0, 14, 150), rng.uniform(0, 11, 150), np.zeros(150)]
    d = np.tile([0., 0., 1.], (len(o), 1))
    expected = np.full(len(o), np.inf)
    for i, j in np.ndindex(11, 14):
        for mid in (xyz[i + 1, j], xyz[i, j + 1]):
            a, c = xyz[i, j], xyz[i + 1, j + 1]
            if np.isfinite([a, mid, c]).all():
                hits = triangle(o, d, *(np.broadcast_to(v, o.shape) for v in (a, mid, c)))
                expected = np.minimum(expected, hits)
    expected[~np.isfinite(expected)] = np.nan
    assert np.isfinite(expected).any() and np.isnan(expected).any()
    np.testing.assert_allclose(b.mesh_cast(xyz, o, d), expected, equal_nan=True)


class StreamFixture:
    """A deterministic depth/pose source that asserts the real GCTStream call boundary."""
    def clean_kv_cache(self):
        self.count = 0

    def __call__(self, *, images, num_frame_for_scale, num_frame_per_block, causal_inference):
        assert images.shape == (1, 1, 3, *b.HW) and causal_inference
        assert num_frame_for_scale == num_frame_per_block == 1
        pose = torch.tensor([self.count * .5, 0., 0., 0., 0., 0., 1., 1., 1.])
        self.count += 1
        return dict(pose_enc=pose.reshape(1, 1, 9), depth=torch.full((1, 1, *b.HW, 1), 4.))


def scoring(p):
    adapter = b.Adapter("lingbot_map", StreamFixture(), torch.device("cpu"))
    with contextlib.redirect_stdout(io.StringIO()):
        windows = b.task_a(adapter, p)
        route, = b.task_b(adapter, p)
    assert len(windows["blocks"]) == 13 and len(windows["pooled_frustum"]) == 10
    for label, result in windows["pooled_frustum"].items():
        assert result["n"] == result["unsupported_n"] == 1104
        assert result["unsupported_capped_cm"] == result["capped_cm"]
    assert len(windows["blocks"][0]["pose_m_deg"]) == 3
    expected = np.concatenate([np.log(z[z > 0].astype("f8") / 4) for z in (p.depth(n, 16) for n in p.route[:10])])
    np.testing.assert_allclose(route["prefix_scale"], np.exp(np.median(expected)))
    assert route["frames"] == 352 and route["causal"] and route["peak_alloc_GiB"] is None
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "test.json"
        b.atomic_json(dest, dict(windows=windows, route=route))
        try:
            b.atomic_json(dest, {"bad": np.nan})
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid JSON replaced a completed result")
        assert json.loads(dest.read_text())["route"] == route and list(dest.parent.iterdir()) == [dest]


def resume(packet_path):
    with tempfile.TemporaryDirectory() as tmp:
        args = ["eval_sota_oq01", "--models", "lingbot_depth", "--packet", str(packet_path),
                "--out_dir", tmp, "--device", "cpu"]
        with patch("sys.argv", args), patch.object(b, "load_adapter", return_value=object()) as load, \
                patch.object(b, "task_a", return_value={"fixture": True}), patch.object(b, "task_b", return_value=None):
            b.main()
            load.assert_called_once()
            dest = Path(tmp) / "lingbot_depth.json"
            before = dest.read_bytes()
            assert json.loads(before)["complete"]
            load.side_effect = AssertionError("Requeue reloaded a completed checkpoint")
            with contextlib.redirect_stdout(io.StringIO()):
                b.main()
            assert dest.read_bytes() == before


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=b.PACKET)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    b.use_sources()
    imports()
    print("PASS harness syntax, both shell scripts, four upstream model imports", flush=True)
    print("PASS SE(3) chaining:", chaining(), flush=True)
    p = b.Packet(args.packet)
    try:
        print("PASS locked packet:", packet_checks(p), flush=True)
        upstream_inputs(p)
        print("PASS real RGB/K/raster contracts, zero pose inputs, DINOv2 normalization, Omni depth/empty branches", flush=True)
        pose_checks(p)
        print("PASS MapAnything c2w, OmniVGGT w2c, LingBot-Map c2w, MDM camera-frame backprojection", flush=True)
        mdm_attention()
        mask_checks()
        print("PASS MDM singleton SDPA against dense softmax; masked TL-BR mesh against brute-force intersections", flush=True)
        scoring(p)
        resume(args.packet)
        print("PASS fixture Task A/B, 10-frame prefix, pooled support, atomic failure recovery and requeue skip", flush=True)
    finally:
        p.tar.close()
    assert not torch.cuda.is_initialized()
    print("PASS torch.cuda.is_initialized() == False")


if __name__ == "__main__":
    main()
