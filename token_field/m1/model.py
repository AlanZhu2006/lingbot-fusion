"""Checkpoint-exact SDPA trunk with metric residuals at native token and pose boundaries."""

from functools import partial
import importlib.util
import math
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open

from .packet import ARMS, apply_arm_mask, slice_packet

ASSETS = Path("/home/asus/Research/Nav-graph-blind/.workspace-assets")
DEFAULT_WEIGHTS = ASSETS / "models/abot_recon/abot_recon.safetensors"
if importlib.util.find_spec("abot_recon") is None:
    sys.path.append(os.environ.get("ABOT_SOURCE", str(ASSETS / "third_party/ABot-Recon")))
if importlib.util.find_spec("omegaconf") is None:
    sys.path.append("/home/asus/miniconda3/envs/pi3x/lib/python3.10/site-packages")

from abot_recon.model import RELATIVE_CAMERA_HEAD, disable_unavailable_packaged_flash_attention
from abot_recon.modeling.streaming.network import (
    ABotReconNetwork,
    depth_from_log_z,
    homogenize_points,
)
from abot_recon.modeling.streaming.kv_state import StreamingKVState


def load_native(weights=DEFAULT_WEIGHTS, max_frames=4096, enable_confidence=False):
    net = ABotReconNetwork(
        pos_type="rope100",
        decoder_size="large",
        load_vggt=False,
        freeze_encoder=False,
        freeze_prediction_heads=False,
        use_global_points=False,
        train_conf=False,
        enable_confidence=enable_confidence,
        confidence_only_train=False,
        init_conf_decoder_from_point=False,
        num_dec_blk_not_to_checkpoint=0,
        causal_global_attn=True,
        use_packaged_flash_attn=False,
        camera_pose_mode="relative_adjacent",
        relative_camera_head_cfg=RELATIVE_CAMERA_HEAD,
        point_z_log_max=10.0,
        use_paged_kv=False,
        global_pos_encoding="rope3d",
        rope3d_config=dict(theta=10000.0, max_seq_len=max_frames, fhw_dim=[20, 22, 22]),
        local_window_frames=12,
        memory_mode="streaming",
        num_reference_frames=0,
        num_summary_tokens=0,
        infer_mode="stream",
        gate_layers=list(range(36)),
    )
    with safe_open(str(weights), framework="pt", device="cpu") as file:
        state = {
            k: file.get_tensor(k)
            for k in file.keys()
            if enable_confidence or not k.startswith(("conf_decoder.", "conf_head."))
        }
        net.load_state_dict(state, strict=True, assign=True)
    disable_unavailable_packaged_flash_attention(net)
    return net.requires_grad_(False).eval()


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=16.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    in_features = property(lambda self: self.base.in_features)
    out_features = property(lambda self: self.base.out_features)
    bias = property(lambda self: self.base.bias)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x)) * self.scale


def zero_linear(din, dout):
    layer = nn.Linear(din, dout)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def rays(K, h, w):
    v, u = torch.meshgrid(
        torch.arange(h, device=K.device), torch.arange(w, device=K.device), indexing="ij"
    )

    def component(axis, pixels):
        return (pixels - K[..., axis, 2, None, None]) / K[..., axis, axis, None, None]

    return torch.stack((component(0, u), component(1, v)), dim=-1)


class MetricPatchAdapter(nn.Module):
    def __init__(self, embed_dim=1024, hidden_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(5, 128, 7, 2, 3), nn.GELU(), nn.Conv2d(128, hidden_dim, 7, 7)
        )
        self.stats = nn.Sequential(
            nn.Linear(11, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.missing_depth_embed = nn.Parameter(torch.zeros(hidden_dim))
        self.out_proj = zero_linear(hidden_dim, embed_dim)

    def forward(self, p):
        z = p.sparse_depth
        b, n, h, w = z.shape
        if h % 14 or w % 14:
            raise ValueError("input resolution must be divisible by 14")
        hit = (z > 1e-3) & torch.isfinite(z)
        safe = torch.where(hit, z.clamp(1e-3, 1e3), torch.ones_like(z))
        logz = torch.where(hit, safe.log(), 0.0)
        rel = torch.where(hit, logz - p.u_ref[..., None, None], 0.0)
        ray = rays(p.K, h, w) * p.has_K[..., None, None, None]
        pixels = torch.cat((ray, torch.stack((hit, logz, rel), -1)), -1)
        pixel_features = (
            self.conv(pixels.flatten(0, 1).permute(0, 3, 1, 2).contiguous())
            .flatten(2)
            .transpose(1, 2)
        )

        def tile(x):
            return (
                x.reshape(b * n, h // 14, 14, w // 14, 14)
                .permute(0, 1, 3, 2, 4)
                .reshape(b * n, -1, 196)
            )

        counts = tile(hit).sum(-1)
        present = counts > 0
        # A finite sentinel above the largest admitted log depth avoids inf-inf on empty tiles.
        ordered = tile(torch.where(hit, logz, 32.0)).sort(-1).values

        def quantile(q, offset=0.0):
            ix = (counts - 1).clamp_min(0) * q
            a = ordered.gather(-1, ix.long()[..., None])[..., 0] - offset
            bval = ordered.gather(-1, ix.ceil().long()[..., None])[..., 0] - offset
            return torch.where(present, torch.lerp(a, bval, ix - ix.floor()), 0.0)

        med = quantile(0.5)
        expand = lambda x: x.reshape(b * n, 1).expand_as(med)
        stats = torch.stack(
            (
                present,
                counts / 196,
                torch.where(present, ordered[..., 0], 0.0),
                med,
                quantile(0.5, expand(p.u_ref)),
                quantile(0.75) - quantile(0.25),
                expand(14 / p.K[..., 0, 0] * p.has_K),
                expand(14 / p.K[..., 1, 1] * p.has_K),
                expand(p.u_ref),
                expand(p.lidar_valid),
                expand(p.has_K),
            ),
            -1,
        )
        summary = self.stats(stats) + (~present)[..., None] * self.missing_depth_embed
        return self.out_proj(pixel_features + summary)


class MotionTokenAdapter(nn.Module):
    def __init__(self, num_registers=5, embed_dim=1024, hidden_dim=256):
        super().__init__()
        self.shape = (num_registers, embed_dim)
        self.mlp = nn.Sequential(nn.Linear(14, hidden_dim), nn.GELU())
        self.out_proj = zero_linear(hidden_dim, num_registers * embed_dim)

    def forward(self, p):
        x = torch.cat(
            (
                p.imu_rotvec,
                p.imu_acc_v,
                p.imu_acc_p,
                p.imu_dt,
                torch.stack((p.imu_valid, p.u_ref, p.valid_frac, p.lidar_valid), -1),
            ),
            -1,
        )
        return self.out_proj(self.mlp(x)).reshape(-1, *self.shape)


class ZeroReadout(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.hidden = nn.Linear(din, 128)
        self.out = zero_linear(128, dout)

    def forward(self, x):
        return self.out(torch.nn.functional.gelu(self.hidden(x)))


class MetricScaleHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.beta_z = nn.Parameter(torch.zeros(()))
        self.rho_z = ZeroReadout(dim, 1)

    def forward(self, registers, anchor):
        return self.beta_z * anchor + self.rho_z(registers.mean(1)).reshape_as(anchor)


class MetricPoseModulator(nn.Module):
    def __init__(self):
        super().__init__()
        self.beta_t = nn.Parameter(torch.zeros(()))
        self.rho_t = ZeroReadout(512, 1)
        self.dt_res = ZeroReadout(512, 3)

    def forward(self, pair, anchor):
        return self.beta_t * anchor + self.rho_t(pair)[:, 0], self.dt_res(pair)


class MetricPoseComposer(nn.Module):
    def __init__(self):
        super().__init__()
        self.modulator = MetricPoseModulator()

    def forward(self, head, feat, anchor, state=None):
        desc = head._describe_frames(feat)
        tokens = feat[:, :, head.num_pose_tokens :]
        b, n = desc.shape[:2]
        eye = torch.eye(4, device=feat.device, dtype=feat.dtype).expand(b, 4, 4).clone()
        poses, adj, scales, residuals = [], [], [], []
        if state is None:
            prev, prev_tokens, pose = desc[:, 0], tokens[:, 0], eye
            index = torch.zeros(b, dtype=torch.long, device=feat.device)
            buffer = None
            poses.append(eye)
            adj.append(eye)
            scales.append(feat.new_zeros(b))
            residuals.append(feat.new_zeros(b, 3))
            start = 1
        else:
            prev, prev_tokens, pose, index = (
                state[k]
                for k in (
                    "previous_descriptor",
                    "previous_frame_tokens",
                    "previous_pose",
                    "previous_index",
                )
            )
            buffer = state.get("rotation_feature_buffer")
            start = 0
        for j in range(start, n):
            cur = desc[:, j]
            pair = head.pair_mlp(torch.cat((prev, cur, cur - prev, cur * prev), -1))
            base = head.delta_t_head(pair.float())
            R = head._quat_to_mat(head.delta_q_head(pair.float()))
            corr, buffer = head.rot_correction(prev, cur, prev_tokens, tokens[:, j], buffer)
            s, dt = self.modulator(pair, anchor[:, j])
            delta = eye.clone()
            delta[:, :3, :3] = R @ head._rotvec_to_mat(corr.float())
            delta[:, :3, 3] = (base + dt) * s.clamp(-4.0, 4.0).exp()[:, None]
            pose = pose @ delta
            poses.append(pose)
            adj.append(delta)
            scales.append(s)
            residuals.append(dt)
            prev, prev_tokens, index = cur, tokens[:, j], index + 1
        state = dict(
            previous_descriptor=prev.detach(),
            previous_frame_tokens=prev_tokens.detach(),
            previous_pose=pose.detach(),
            previous_index=index.detach(),
        )
        if buffer is not None:
            state["rotation_feature_buffer"] = buffer.detach()
        return dict(
            camera_poses=torch.stack(poses, 1),
            adj_rel_poses=torch.stack(adj, 1),
            s_pose=torch.stack(scales, 1),
            dt_res=torch.stack(residuals, 1),
            camera_state=state,
        )


class MetricABot(nn.Module):
    def __init__(self, weights=DEFAULT_WEIGHTS, arm="spatial_ray_imu", max_frames=4096):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.network = net = load_native(weights, max_frames)
        for block in net.decoder:
            for name in ("qkv", "proj"):
                setattr(block.attn, name, LoRALinear(getattr(block.attn, name)))
        self.patch_adapter = MetricPatchAdapter()
        self.motion_adapter = MotionTokenAdapter()
        self.scale_head = MetricScaleHead(net.point_head.proj.in_features)
        self.pose_composer = MetricPoseComposer()
        self.trainable_parameter_summary()

    def trainable_parameter_summary(self):
        counts, allowed = {}, set()
        for module in self.modules():
            if isinstance(module, LoRALinear):
                params = [module.A.weight, module.B.weight]
            elif isinstance(
                module,
                (MetricPatchAdapter, MotionTokenAdapter, MetricScaleHead, MetricPoseModulator),
            ):
                params = list(module.parameters())
            else:
                continue
            name = type(module).__name__
            counts[name] = counts.get(name, 0) + sum(p.numel() for p in params)
            allowed.update(map(id, params))
        assert sum(isinstance(m, LoRALinear) for m in self.modules()) == 72
        assert counts["LoRALinear"] == 3538944
        assert {id(p) for p in self.parameters() if p.requires_grad} == allowed
        return counts

    def _decode(
        self,
        patch,
        registers,
        b,
        n,
        h,
        w,
        *,
        long_sequence_parallel,
        streaming_inference,
        carry,
        ckpt,
    ):
        assert long_sequence_parallel
        net = self.network
        x = torch.cat((registers, patch), 1)
        width = x.shape[1]
        pos = net._build_pos_grid(b, n, h, w, x.device).reshape(b * n, width, 2)
        fused, new_carry, cache = [], [], {}
        mask = None
        for i, block in enumerate(net.decoder):
            if i % 2 == 0:
                x, pos = x.reshape(b * n, width, -1), pos.reshape(b * n, width, 2)
                op = partial(block, xpos=pos, attn_mask=None, past_key_values=None, use_cache=False)
                x = checkpoint(op, x, use_reentrant=False) if ckpt else op(x)
            else:
                x, pos = x.reshape(b, n * width, -1), pos.reshape(b, n * width, 2)
                attn = block.attn
                if carry is not None:
                    x, kv = net._global_attn_stream_packed(
                        x, pos, carry[i // 2], block, attn, b, n, h, w, cache
                    )
                else:
                    if mask is None:
                        mask = attn.compute_streaming_attn_bias(
                            t_past=0,
                            num_new_frames=n,
                            tokens_per_frame=width,
                            dtype=x.dtype,
                            device=x.device,
                            temporal_window_frames=12,
                            kv_carry_meta=None,
                        )

                    def global_block(hid, blk=block, positions=pos, bias=mask):
                        out, kv = blk.attn.stream_chunk_forward(
                            blk.norm1(hid),
                            pos_q=positions,
                            past_key_values=None,
                            num_new_frames=n,
                            chunk_key_positions=positions,
                            kv_carry_meta=None,
                            cached_streaming_attn_bias=bias,
                            image_hw=(h, w),
                            patch_start_idx=net.patch_start_idx,
                        )
                        hid = hid + blk.ls1(out)
                        return hid + blk.ls2(blk.mlp(blk.norm2(hid))), kv

                    x, kv = (
                        checkpoint(global_block, x, use_reentrant=False)
                        if ckpt
                        else global_block(x)
                    )
                if streaming_inference:
                    new_carry.append(kv)
            if i >= 34:
                fused.append(x.reshape(b * n, width, -1))
        return torch.cat(fused, -1), pos.reshape(b * n, width, 2), new_carry

    def _forward(self, imgs, p, carry, state, streaming, ckpt, penultimate):
        net = self.network
        b, n, _, h, w = imgs.shape
        p = apply_arm_mask(p, self.arm)
        images = (imgs - net.image_mean) / net.image_std
        patch = net.encoder(images.flatten(0, 1), is_training=True)["x_norm_patchtokens"]
        reg = net.register_token.repeat(b, n, 1, 1).flatten(0, 1)
        patch = patch + self.patch_adapter(p).to(patch.dtype)
        reg = reg + self.motion_adapter(p).to(reg.dtype)
        hidden, pos, carry = self._decode(
            patch,
            reg,
            b,
            n,
            h,
            w,
            long_sequence_parallel=True,
            streaming_inference=streaming,
            carry=carry,
            ckpt=ckpt,
        )

        def decode(head):
            return (
                checkpoint(head, hidden, xpos=pos, use_reentrant=False)
                if ckpt
                else head(hidden, xpos=pos)
            )

        point, camera = decode(net.point_decoder), decode(net.camera_decoder)
        with torch.autocast(imgs.device.type, enabled=False):
            point = point.float()
            xy, l_theta = (
                net.point_head([point[:, 5:]], (h, w)).reshape(b, n, h, w, 3).split([2, 1], -1)
            )
            anchor = p.u_ref * p.lidar_valid
            a = self.scale_head(point[:, :5], anchor)
            z = depth_from_log_z(l_theta + a[..., None, None, None], net.point_z_log_max)
            local = torch.cat((xy * z, z), -1)
            out = self.pose_composer(
                net.camera_head, camera.float().reshape(b, n, -1, camera.shape[-1]), anchor, state
            )
            world = torch.einsum(
                "bnij,bnhwj->bnhwi", out["camera_poses"], homogenize_points(local)
            )[..., :3]
            out.update(points=world, local_points=local, xy=xy, l_theta=l_theta, a_t=a, z_m=z)
            if penultimate:
                out["penultimate"] = hidden.reshape(b, n, *hidden.shape[1:])
        return out, carry

    def forward_clip(self, imgs, packet, *, return_penultimate=False, gradient_checkpointing=True):
        return self._forward(
            imgs,
            packet,
            None,
            None,
            False,
            self.training and gradient_checkpointing,
            return_penultimate,
        )[0]

    forward = forward_clip

    @torch.no_grad()
    def iter_stream(self, frames, *, return_penultimate=False):
        carry = state = None
        for image, packet in frames:
            out, kv = self._forward(image, packet, carry, state, True, False, return_penultimate)
            carry = kv if carry is not None else self.network._postprocess_stream_carry(kv)
            assert all(isinstance(k, StreamingKVState) for k in carry)
            state = out["camera_state"]
            yield out

    def stream_sequence(self, imgs, packet, *, return_penultimate=False):
        frames = (
            (imgs[:, i : i + 1], slice_packet(packet, i, i + 1)) for i in range(imgs.shape[1])
        )
        parts = list(self.iter_stream(frames, return_penultimate=return_penultimate))
        return {
            k: (parts[-1][k] if k == "camera_state" else torch.cat([p[k] for p in parts], 1))
            for k in parts[0]
        }
