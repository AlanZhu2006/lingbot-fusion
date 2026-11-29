"""Evaluate published checkpoints against the sealed Gate M1 OQ01 packet."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from unittest.mock import patch

import cv2
import numpy as np
import torch

from token_field.m1.oq_metrics import calibrated, cast, pose_pairs, stats, trajectory
from token_field.m1.pack_oq01_m1 import arrays
from token_field.m1.raster_codec import decode
from .build_sota_bundle import PACKAGES, ROOT

PACKET = ROOT / "runs/token-field-gate-m1/oq01_m1_data.tar"
PACKET_SHA = "7c25af509bc3d3514893a7632d99d895e755f65b60bb2c53881e7ce4d2ca333a"
HW = (280, 504)
CACHE_DIR = Path("/scratch/yz11502/Research/sota_bench_cache/hf_hub")
DINO_REV = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
CHECKPOINTS = {
    "mapanything": ("facebook/map-anything", "a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa",
                    ("config.json", "model.safetensors")),
    "omnivggt": ("Livioni/OmniVGGT", "29c676258c17b950afc3f19daa62d726bc331116",
                 ("OmniVGGT.safetensors",)),
    "lingbot_map": ("robbyant/lingbot-map", "e8984048a940fbdfa19909f8cc0c0ad834c1ee5a",
                    ("lingbot-map.pt",)),
    "lingbot_depth": ("robbyant/lingbot-depth-postrain-dc-vitl14", "d1b06f7538d4b56387412799c528542c795df169",
                      ("model.pt",)),
}
RINGS = (0, 4, 8, 16, "32_wh", "64_wh")
CONTRACT = {
    "mapanything": dict(inputs=["img", "data_norm_type", "intrinsics"],
                        sparse_only=["depth_z", "is_metric_scale"], ring0="RGB + K",
                        preprocessing="DINOv2 RGB, OpenCV pixel K, BHW axial meters, missing=0; "
                                      "upstream uses unit rays, positive-pixel depth normalization and metric scale token",
                        geometry="pts3d_cam, camera_poses is T_world_cam",
                        apply_mask=False, mask_edges=False),
    "omnivggt": dict(inputs=["images", "depth", "mask", "depth_gt_index", "camera_gt_index"],
                     camera_gt_index=[], depth_gt_index="all view indices for sparse rings; [] for 0",
                     intrinsics="omitted; camera tokens require paired extrinsics",
                     extrinsics="omitted", depth="BSHW1 axial meters; upstream divides by valid window mean",
                     mask="BSHW, depth > 0; zero tensor at ring 0 (aggregator requires depth.device)",
                     geometry="predicted world_points transformed by decoded OpenCV T_cam_world; invert once for poses"),
    "lingbot_map": dict(inputs=["images"], causal=True, num_frame_for_scale=1, num_frame_per_block=1,
                        use_sdpa=True, geometry="depth unprojected with predicted K; decoded pose is T_world_cam"),
    "lingbot_depth": dict(inputs=["image", "depth_in", "intrinsics"], apply_mask=True,
                          preprocessing="BCHW RGB [0,1], HW meters missing=0, K rows divided by W,H",
                          attention="upstream SDPA on the single packed RGB + valid-depth token sequence",
                          geometry="MDM points and axial depth; masked triangles absent; no pose output"),
}


def use_sources():
    for name, local in PACKAGES.items():
        if not (ROOT / name).is_dir() and local.is_dir():
            sys.path.insert(0, str(local))


@dataclass(frozen=True)
class Observation:
    image: torch.Tensor       # CHW float [0,1]
    depth: torch.Tensor       # HW axial meters, missing = 0
    K: torch.Tensor           # 3x3 OpenCV calibration


class Packet:
    def __init__(self, path):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != PACKET_SHA:
            raise ValueError("OQ01 packet SHA-256 differs from Gate M1")
        self.tar = tarfile.open(fileobj=io.BytesIO(gzip.decompress(data)), mode="r:")
        self.meta = json.load(self.tar.extractfile("manifest.json"))
        self.K = np.asarray(self.meta["K"], dtype=np.float32)
        self.windows = [w for w in self.meta["windows"] if w["split"] == "evaluation"]
        self.route = self.meta["cam0"]
        assert tuple(self.meta["size"]) == HW[::-1] and len(self.windows) == 13
        assert len(self.route) == len(set(self.route)) == 352
        assert all(len(w["frames"]) == 3 for w in self.windows)
        assert all(f["scan_end"] <= f["timestamp"] for f in self.meta["frames"].values())

    def depth(self, name, ring):
        z = np.zeros(HW, "f4")
        if ring:
            obs = arrays(self.tar, f"obs/{name}.npz")
            if "idx" + str(ring) not in obs:
                obs = decode(obs, arrays(self.tar, f"extra/{name}.npz"))
            z.flat[obs["idx" + str(ring)]] = obs["z" + str(ring)]
        return z

    def observation(self, name, ring):
        data = np.frombuffer(self.tar.extractfile(f"rgb/{name}.jpg").read(), "u1")
        rgb = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert rgb.shape == (*HW, 3)
        return Observation(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255),
                           torch.from_numpy(self.depth(name, ring)), torch.from_numpy(self.K.copy()))

    def truth(self, names):
        return np.stack([self.meta["frames"][name]["T_world_cam"] for name in names])


def map_views(frames, ring):
    views = []
    for f in frames:
        mean = f.image.new_tensor([.485, .456, .406])[:, None, None]
        std = f.image.new_tensor([.229, .224, .225])[:, None, None]
        view = dict(img=((f.image - mean) / std)[None], data_norm_type=["dinov2"], intrinsics=f.K[None])
        if ring:
            # The upstream implementation expands depth_z[..., None] itself.
            view.update(depth_z=f.depth[None], is_metric_scale=torch.tensor([True]))
        views.append(view)
    return views


def omni_inputs(frames, ring, device):
    depth = torch.stack([f.depth for f in frames])[None].to(device)
    return dict(images=torch.stack([f.image for f in frames])[None].to(device),
                depth=depth[..., None], mask=depth > 0,
                depth_gt_index=list(range(len(frames))) if ring else [], camera_gt_index=[])


def mdm_inputs(frame, device):
    k = frame.K.clone()
    k[0] /= HW[1]
    k[1] /= HW[0]
    return dict(image=frame.image[None].to(device), depth_in=frame.depth.to(device),
                intrinsics=k[None].to(device), apply_mask=True, use_fp16=device.type == "cuda")


def numpy(t):
    return t.detach().float().cpu().numpy()


def homogeneous(rt):
    out = np.broadcast_to(np.eye(4), (*rt.shape[:-2], 4, 4)).copy()
    out[..., :3, :] = rt
    return out


def omni_output(pred, want_points):
    from omnivggt.utils.pose_enc import pose_encoding_to_extri_intri
    rt, _ = pose_encoding_to_extri_intri(pred["pose_enc"].float(), HW)
    w2c = homogeneous(numpy(rt[0]))
    points = None
    if want_points:
        world = numpy(pred["world_points"][0])
        points = np.einsum("sij,shwj->shwi", w2c[:, :3, :3], world) + w2c[:, None, None, :3, 3]
    return points, np.linalg.inv(w2c)


def ling_output(pred, want_points):
    from lingbot_map.utils.geometry import depth_to_cam_coords_points
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
    rt, k = pose_encoding_to_extri_intri(pred["pose_enc"].float(), HW, build_intrinsics=want_points)
    points = None
    if want_points:
        points = depth_to_cam_coords_points(numpy(pred["depth"][0, 0, ..., 0]), numpy(k[0, 0]))
    return points, homogeneous(numpy(rt[0, 0]))


class Adapter:
    """The model boundary receives only observations. Targets stay with the scorer."""
    def __init__(self, name, model, device):
        self.name, self.model, self.device = name, model, device

    def stream(self, frames, point_frames):
        self.model.clean_kv_cache()
        try:
            for i, f in enumerate(frames):
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    pred = self.model(images=f.image[None, None].to(self.device), num_frame_for_scale=1,
                                      num_frame_per_block=1, causal_inference=True)
                yield ling_output(pred, i < point_frames)
                del pred
        finally:
            self.model.clean_kv_cache()

    def window(self, frames, ring, want_points=True):
        if self.name == "mapanything":
            out = self.model.infer(map_views(frames, ring), ignore_pose_inputs=True,
                                   use_amp=self.device.type == "cuda", minibatch_size=1,
                                   apply_mask=False, mask_edges=False)
            xyz = np.stack([numpy(v["pts3d_cam"][0]) for v in out]) if want_points else None
            poses = np.stack([numpy(v["camera_poses"][0]) for v in out])
        elif self.name == "omnivggt":
            pred = self.model.inference(**omni_inputs(frames, ring, self.device))
            xyz, poses = omni_output(pred, want_points)
        elif self.name == "lingbot_map":
            samples = list(self.stream(frames, len(frames)))
            xyz, poses = (np.stack(seq) for seq in zip(*samples))
        else:
            maps = []
            for f in frames:
                out = self.model.infer(**mdm_inputs(f, self.device))
                points, depth = numpy(out["points"][0]), numpy(out["depth"][0])
                assert points.shape == (*HW, 3) and depth.shape == HW
                np.testing.assert_array_equal(points[..., 2], depth)
                maps.append(points)
            xyz, poses = np.stack(maps), None
        if want_points:
            assert xyz.shape == (len(frames), *HW, 3)
            if self.name != "lingbot_depth":
                assert np.isfinite(xyz).all()
            else:
                assert not np.isnan(xyz).any()
        if poses is not None:
            assert poses.shape == (len(frames), 4, 4) and np.isfinite(poses).all()
        return xyz, poses


def mdm_single_image_block(block):
    """A one-sequence block-diagonal attention mask has no cross-sequence entries."""
    from mdm.model.utils import wrap_dinov2_attention_with_sdpa

    def unwrap(module, args):
        sequences, = args
        assert not module.training and isinstance(sequences, list) and len(sequences) == 1
        assert sequences[0].shape[0] == 1
        return (sequences[0],)

    wrap_dinov2_attention_with_sdpa(block.attn)
    block.register_forward_pre_hook(unwrap)
    block.register_forward_hook(lambda module, args, out: [out])


def local_dino(cache_dir, architecture):
    """Resolve only the expected Torch Hub architecture from the pinned local checkout."""
    load = torch.hub.load

    def from_local(repo_or_dir, model, **kwargs):
        if (repo_or_dir, model) != ("facebookresearch/dinov2", architecture):
            raise ValueError(f"Unexpected Torch Hub request {repo_or_dir}/{model}")
        return load(str(cache_dir / f"dinov2-{DINO_REV}"), model, source="local", pretrained=False)

    return patch.object(torch.hub, "load", from_local)


def load_adapter(name, cache_dir, device):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, load_model
    repo, rev, files = CHECKPOINTS[name]
    directory = Path(snapshot_download(repo, revision=rev, cache_dir=str(cache_dir),
                                       local_files_only=True, allow_patterns=list(files)))
    weights = directory / files[-1]
    if name == "mapanything":
        from mapanything.models.mapanything import MapAnything
        config = json.loads((directory / "config.json").read_text())
        assert config["encoder_config"]["data_norm_type"] == "dinov2"
        config["encoder_config"]["torch_hub_pretrained"] = False
        with local_dino(cache_dir, "dinov2_vitg14"):
            model = MapAnything(**config)
        # Its safetensors file stores one copy of each shared DPT weight.
        load_model(model, str(weights), strict=True)
    elif name == "omnivggt":
        from omnivggt.models.omnivggt import OmniVGGT
        # Its constructor requests an extra pretrained DINO. The full
        # OmniVGGT state below strictly replaces every backbone parameter.
        with local_dino(cache_dir, "dinov2_vitl14_reg"):
            model = OmniVGGT()
        model.load_state_dict(load_file(str(weights)), strict=True)
    elif name == "lingbot_map":
        from lingbot_map.models.gct_stream import GCTStream
        model = GCTStream(img_size=518, patch_size=14, enable_3d_rope=True, max_frame_num=352,
                          kv_cache_sliding_window=16, kv_cache_scale_frames=1,
                          kv_cache_cross_frame_special=True, kv_cache_include_scale_frames=True,
                          use_sdpa=True, camera_num_iterations=4)
        ck = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
        missing, extra = model.load_state_dict(ck.get("model", ck), strict=False)
        if missing:
            raise ValueError(f"Missing LingBot-Map weights: {missing}")
        print(f"LingBot-Map: {len(extra)} unused checkpoint tensors", flush=True)
    else:
        from mdm.model.v2 import MDMModel
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        model = MDMModel(**ck["model_config"])
        model.load_state_dict(ck["model"], strict=True)
        for block in model.encoder.backbone.blocks:
            mdm_single_image_block(block)
    return Adapter(name, model.eval().requires_grad_(False).to(device), device)


def mesh_cast(xyz, origins, dirs):
    """Use the locked caster, retaining exactly the valid TL–BR triangles of a masked mesh."""
    valid = np.isfinite(xyz).all(-1)
    if valid.all():
        return cast(xyz, origins, dirs)
    first = np.full(len(origins), np.nan)
    tl, br = xyz[:-1, :-1], xyz[1:, 1:]
    diagonal = valid[:-1, :-1] & valid[1:, 1:]
    for middle, keep in ((xyz[1:, :-1], diagonal & valid[1:, :-1]),
                         (xyz[:-1, 1:], diagonal & valid[:-1, 1:])):
        a, b, c = tl[keep], middle[keep], br[keep]
        for start in range(0, len(a), 8192):
            s = slice(start, start + 8192)
            # Columns (a,a), (b,c), (c,c) encode one triangle. All connectors
            # between consecutive collapsed columns have exactly zero area.
            top = np.stack((a[s], b[s], c[s]), axis=1).reshape(-1, 3)
            bottom = np.stack((a[s], c[s], c[s]), axis=1).reshape(-1, 3)
            first = np.fmin(first, cast(np.stack((top, bottom)), origins, dirs))
    return first


def log_residuals(depth, xyz):
    z = xyz[..., 2]
    valid = (depth > 0) & (z > 0) & np.isfinite(z)
    return np.log(depth[valid].astype("f8")) - np.log(z[valid].astype("f8"))


def summarize(pred, ref, oz, dz, unsupported):
    result = stats(pred, ref, oz, dz)
    result["unsupported_n"] = int(unsupported.sum())
    result["unsupported_capped_cm"] = (stats(pred[unsupported], ref[unsupported],
                                             oz[unsupported], dz[unsupported])["capped_cm"]
                                         if unsupported.any() else None)
    return result


def task_a(adapter, packet):
    rings = RINGS
    if adapter.name == "lingbot_depth":
        rings = RINGS[1:]
    if adapter.name == "lingbot_map":
        rings = (0,)
    blocks, pooled = [], defaultdict(list)
    for block in packet.windows:
        names = block["frames"]
        targets = arrays(packet.tar, "score/" + block["id"] + ".npz")
        o, d, ref = (targets[key][targets["frustum"]] for key in ("origin", "direction", "reference"))
        target_xyz = o + ref[:, None] * d
        uv = np.rint((target_xyz @ packet.K.T)[:, :2] / target_xyz[:, 2:]).astype(int)
        for ring in rings:
            frames = [packet.observation(n, ring) for n in names]
            xyz, poses = adapter.window(frames, ring)
            raw = xyz[-1]
            truth = packet.truth(names) if poses is not None else None
            unsupported = frames[-1].depth.numpy()[uv[:, 1], uv[:, 0]] == 0
            row = dict(block=block["id"], rings=ring, pose_m_deg=None,
                       scales={"raw": 1.0}, scale_observations={}, diagnostic_pose_m_deg={})
            if poses is not None:
                row["pose_m_deg"] = pose_pairs(poses, truth, 1.0)
            # At zero rings diagnostics use external observed 16/8-ring rasters
            # only after inference. The unsuffixed per_frame fields use 16.
            for diag_ring in ((ring,) if ring else (16, 8)):
                labels = [("per_frame", -1)]
                if adapter.name == "lingbot_map":
                    labels.append(("prefix", 0))
                for label, index in labels:
                    if not ring and diag_ring == 8:
                        label += "_8"
                    observed = frames[index].depth.numpy() if ring else packet.depth(names[index], diag_ring)
                    r = log_residuals(observed, xyz[index])
                    scale = float(np.exp(np.median(r))) if len(r) else None
                    row["scales"][label] = scale
                    row["scale_observations"][label] = dict(rings=diag_ring, frame=names[index],
                                                            used=len(r), observed=int((observed > 0).sum()))
                    if poses is not None and scale is not None:
                        row["diagnostic_pose_m_deg"][label] = pose_pairs(poses, truth, scale)
            with np.errstate(invalid="ignore"):
                meshes = {"native": raw, "K": calibrated(raw, packet.K)}
            for mode, scale in row["scales"].items():
                for renderer, mesh in meshes.items():
                    label = renderer if mode == "raw" else f"{mode}_{renderer}"
                    pred = (mesh_cast(mesh * scale, o, d) if scale is not None
                            else np.full(len(ref), np.nan))
                    sample = (pred, ref, o[:, 2], d[:, 2], unsupported)
                    row[label] = summarize(*sample)
                    pooled[f"{ring}/{label}"].append(sample)
            blocks.append(row)
        print(adapter.name, block["id"], "scored", flush=True)
    metrics = {k: summarize(*(np.concatenate(s) for s in zip(*rows))) for k, rows in pooled.items()}
    assert len(blocks) == 13 * len(rings) and all(v["n"] == 1104 for v in metrics.values())
    return dict(blocks=blocks, pooled_frustum=metrics,
                diagnostic_scale_policy="median log-ratio on positive finite predictions at observed pixels; "
                                        "no support gives null scale and all diagnostic rays are misses",
                relative_pose_pairs=["0-1", "1-2", "0-2"])


def rigid_overlap(local, world):
    """Exact SE(3) rigid alignment via SO(3) rotation averaging + centroid shift (collinear-safe)."""
    m = np.einsum("nij,nkj->ik", world[:, :3, :3], local[:, :3, :3])
    u, _, vt = np.linalg.svd(m)
    rot = u @ np.diag([1., 1., np.sign(np.linalg.det(u @ vt))]) @ vt
    transform = np.eye(4)
    transform[:3, :3] = rot
    transform[:3, 3] = world[:, :3, 3].mean(0) - rot @ local[:, :3, 3].mean(0)
    return transform


def sliding_route(names, infer):
    """Commit each novel pose once, including the short final window."""
    world = np.empty((len(names), 4, 4), dtype="f8")
    for start in range(0, len(names), 8):
        end = min(start + 12, len(names))
        local = np.asarray(infer(names[start:end]), dtype="f8")
        assert local.shape == (end - start, 4, 4) and np.isfinite(local).all()
        if start == 0:
            world[:end] = local
        else:
            align = rigid_overlap(local[:4], world[start:start + 4])
            world[start + 4:end] = align @ local[4:]
        if end == len(names):
            break
    return world


def task_b(adapter, packet):
    if adapter.name == "lingbot_depth":
        return None
    names, device = packet.route, adapter.device
    result = []
    streaming = adapter.name == "lingbot_map"
    for ring in ((0,) if streaming else (16, 8, 4, 0)):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        if streaming:
            first, poses = [], []
            frames = (packet.observation(n, 0) for n in names)
            for xyz, pose in adapter.stream(frames, point_frames=10):
                poses.append(pose)
                if xyz is not None:
                    assert xyz.shape == (*HW, 3)
                    first.append(xyz)
            poses = np.stack(poses)
            assert len(first) == 10 and poses.shape == (352, 4, 4)
        else:
            def infer(window):
                frames = [packet.observation(n, ring) for n in window]
                return adapter.window(frames, ring, want_points=False)[1]
            poses = sliding_route(names, infer)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - start) * 1000 / len(names)
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
        truth = packet.truth(names)
        row = dict(rings=ring, protocol="causal_single_frame_stream" if streaming else "sliding_window_W12_overlap4_SE3",
                   causal=streaming, frames=len(names), wall_ms_per_frame=elapsed, peak_alloc_GiB=peak,
                   **trajectory(poses, truth))
        if streaming:
            residuals = [log_residuals(packet.depth(n, 16), x) for n, x in zip(names[:10], first)]
            residuals = np.concatenate(residuals)
            scale = float(np.exp(np.median(residuals))) if len(residuals) else None
            prefix_metrics = None
            if scale is not None:
                scaled = poses.copy()
                scaled[:, :3, 3] *= scale
                prefix_metrics = trajectory(scaled, truth)
            row.update(prefix_frames=10, prefix_rings=16, prefix_scale=scale,
                       prefix_scaled=prefix_metrics, prefix_observations=len(residuals),
                       timing_scope="decode, inference, copy poses and first 10 geometry maps; excludes scoring")
        else:
            row.update(window=12, overlap=4, stride=8,
                       timing_scope="decode including repeated frames, inference, copy poses and chain; excludes scoring",
                       alignment="four predicted overlap poses, SO(3) rotation average + centroid shift")
        result.append(row)
        print(adapter.name, "route", ring, flush=True)
    return result


def atomic_json(path, result):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as tmp:
        try:
            json.dump(result, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=CHECKPOINTS, default=list(CHECKPOINTS))
    p.add_argument("--packet", type=Path, default=PACKET)
    p.add_argument("--out_dir", type=Path, default=ROOT / "runs/token-field-sota-bench/results")
    p.add_argument("--cache_dir", type=Path, default=CACHE_DIR)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()
    device = torch.device(args.device)
    use_sources()
    packet = Packet(args.packet)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for name in args.models:
            dest = args.out_dir / f"{name}.json"
            repo, revision, files = CHECKPOINTS[name]
            identity = dict(model=name, packet_sha256=PACKET_SHA, checkpoint_repo=repo, checkpoint_revision=revision,
                            checkpoint_files=list(files), evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            bundle_sha256=os.environ.get("SOTA_BUNDLE_SHA256"), device=args.device)
            if dest.exists():
                old = json.loads(dest.read_bytes())
                if old.get("complete") and all(old.get(k) == v for k, v in identity.items()):
                    print("Skipping complete", name, flush=True)
                    continue
                raise ValueError(f"Result provenance mismatch or incomplete JSON at {dest}. Use another --out_dir.")
            torch.manual_seed(1701)
            model = load_adapter(name, args.cache_dir, device)
            windows = task_a(model, packet)
            route = task_b(model, packet)
            atomic_json(dest, dict(**identity, complete=True, input_contract=CONTRACT[name], gt_pose_inputs=False,
                                   image_hw=HW, pytorch=str(torch.__version__),
                                   gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                   windows=windows, trajectory=route))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        packet.tar.close()


if __name__ == "__main__":
    main()
