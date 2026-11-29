"""Checkpoint-exact SDPA trunk with metric residuals at native token and pose boundaries."""

from dataclasses import dataclass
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

from .packet import slice_packet

ASSETS = Path("/home/asus/Research/Nav-graph-blind/.workspace-assets")
DEFAULT_WEIGHTS = ASSETS / "models/abot_recon/abot_recon.safetensors"
if importlib.util.find_spec("abot_recon") is None:
    sys.path.append(
        os.environ.get("ABOT_SOURCE", str(ASSETS / "third_party/ABot-Recon"))
    )
if importlib.util.find_spec("omegaconf") is None:
    sys.path.append("/home/asus/miniconda3/envs/pi3x/lib/python3.10/site-packages")

from abot_recon.model import (
    RELATIVE_CAMERA_HEAD,
    disable_unavailable_packaged_flash_attention,
)
from abot_recon.modeling.streaming.network import (
    ABotReconNetwork,
    depth_from_log_z,
    homogenize_points,
)
from abot_recon.modeling.streaming.rope3d import apply_rotary_emb
from abot_recon.modeling.pi3.models.layers.attention import _sdpa_math_ctx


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
        torch.arange(h, device=K.device),
        torch.arange(w, device=K.device),
        indexing="ij",
    )

    def component(axis, pixels):
        return (pixels - K[..., axis, 2, None, None]) / K[..., axis, axis, None, None]

    return torch.stack((component(0, u), component(1, v)), dim=-1)


class MetricPatchAdapter(nn.Module):
    def __init__(self, embed_dim=1024, hidden_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 128, 7, 2, 3), nn.GELU(), nn.Conv2d(128, hidden_dim, 7, 7)
        )
        self.stats = nn.Sequential(
            nn.Linear(10, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.missing_depth_embed = nn.Parameter(torch.zeros(hidden_dim))
        self.out_proj = zero_linear(hidden_dim, embed_dim)

    def forward(self, p):
        z = p.sparse_depth
        b, n, h, w = z.shape
        if h % 14 or w % 14:
            raise ValueError("input resolution must be divisible by 14")
        hit = (z > 1e-3) & torch.isfinite(z) & (p.lidar_valid[..., None, None] > 0.5)
        safe = torch.where(hit, z, torch.ones_like(z))
        logz = torch.where(hit, safe.log(), 0.0)
        rel = torch.where(hit, logz - p.u_ref[..., None, None], 0.0)
        ray = rays(p.K, h, w) * p.has_K[..., None, None, None]
        pixels = torch.cat((ray, torch.stack((hit, rel), -1)), -1)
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
        ordered = tile(torch.where(hit, rel, torch.finfo(z.dtype).max)).sort(-1).values

        def quantile(q):
            ix = (counts - 1).clamp_min(0) * q
            a = ordered.gather(-1, ix.long()[..., None])[..., 0]
            bval = ordered.gather(-1, ix.ceil().long()[..., None])[..., 0]
            return torch.where(present, torch.lerp(a, bval, ix - ix.floor()), 0.0)

        med = quantile(0.5)
        expand = lambda x: x.reshape(b * n, 1).expand_as(med)
        stats = torch.stack(
            (
                present,
                counts / 196,
                torch.where(present, ordered[..., 0], 0.0),
                med,
                quantile(0.75) - quantile(0.25),
                expand(14 / p.K[..., 0, 0] * p.has_K),
                expand(14 / p.K[..., 1, 1] * p.has_K),
                expand(p.valid_frac),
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
        self.mlp = nn.Sequential(nn.Linear(13, hidden_dim), nn.GELU())
        self.out_proj = zero_linear(hidden_dim, num_registers * embed_dim)

    def forward(self, p):
        x = torch.cat(
            (
                p.imu_rotvec / 0.10,
                p.imu_acc_v,
                p.imu_acc_p,
                p.imu_dt / math.log(2),
                torch.stack((p.imu_valid, p.valid_frac, p.lidar_valid), -1),
            ),
            -1,
        )
        hidden = self.mlp(x)
        return self.out_proj(hidden).reshape(-1, *self.shape), hidden * p.imu_valid[
            ..., None
        ]


class ZeroReadout(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.hidden = nn.Linear(din, 128)
        self.out = zero_linear(128, dout)

    def forward(self, x):
        return self.out(torch.nn.functional.gelu(self.hidden(x)))


@dataclass(frozen=True)
class ScaleState:
    N: torch.Tensor
    D: torch.Tensor


def causal_scale(z, ell, lidar_valid, state=None):
    """Group observed residuals by frame, preserving exact order statistics."""
    b, n = z.shape[:2]
    hit = (
        (z > 1e-3) & torch.isfinite(z) & (lidar_valid[..., None, None] > 0.5)
    ).flatten(2)
    frame, pixel = hit.flatten(0, 1).nonzero(as_tuple=True)
    shape = (b * n, -1)
    residual = z.reshape(shape)[frame, pixel].log() - ell.reshape(shape)[frame, pixel]
    by_value = residual.argsort()
    order = by_value[frame[by_value].argsort(stable=True)]
    ordered = torch.cat((residual[order], ell.new_zeros(1)))
    count = hit.sum(-1).flatten()
    first = count.cumsum(0) - count
    middle = (count - 1).clamp_min(0)
    median = torch.lerp(ordered[first + middle // 2], ordered[first + count // 2], 0.5)
    median = torch.where(count > 0, median, 0.0).reshape(b, n)
    count = count.reshape(b, n).to(ell.dtype)
    weights = 0.75 * count / (count + 16)
    N, D = (ell.new_zeros(b), ell.new_zeros(b)) if state is None else (state.N, state.D)
    values = []
    for w, value in zip(weights.unbind(1), median.unbind(1)):
        N = (1 - w) * N + w * value
        D = (1 - w) * D + w
        values.append(N / D.clamp_min(1e-8))
    return torch.stack(values, 1), ScaleState(N, D)


@dataclass(frozen=True)
class StreamState:
    kv: list
    camera: dict
    scale: ScaleState
    frames: int


class MetricPoseComposer(nn.Module):
    def __init__(self):
        super().__init__()
        self.rho_t = ZeroReadout(512, 1)
        self.dt_res = ZeroReadout(512, 3)
        self.rot_res_head = ZeroReadout(512 + 256, 3)

    def rotation_residual(self, pair, motion):
        head = self.rot_res_head
        return head(torch.cat((pair, motion), -1)) - head(
            torch.cat((pair, torch.zeros_like(motion)), -1)
        )

    def forward(self, head, feat, anchor, motion, state=None):
        desc = head._describe_frames(feat)
        tokens = feat[:, :, head.num_pose_tokens :]
        b, n = desc.shape[:2]
        eye = torch.eye(4, device=feat.device, dtype=feat.dtype).expand(b, 4, 4).clone()
        poses, adj, scales, residuals = [], [], [], []
        bases, quats, corrections, rotations = [], [], [], []
        if state is None:
            prev, prev_tokens, pose = desc[:, 0], tokens[:, 0], eye
            index = torch.zeros(b, dtype=torch.long, device=feat.device)
            buffer = None
            poses.append(eye)
            adj.append(eye)
            scales.append(feat.new_zeros(b))
            residuals.append(feat.new_zeros(b, 3))
            bases.append(feat.new_zeros(b, 3))
            quats.append(eye[:, :3, :3])
            corrections.append(feat.new_zeros(b, 3))
            rotations.append(feat.new_zeros(b, 3))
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
            corr, buffer = head.rot_correction(
                prev, cur, prev_tokens, tokens[:, j], buffer
            )
            s = anchor[:, j] + self.rho_t(pair)[:, 0]
            dt = self.dt_res(pair)
            dr = self.rotation_residual(pair, motion[:, j])
            bases.append(base)
            quats.append(R)
            corrections.append(corr)
            rotations.append(dr)
            delta = eye.clone()
            delta[:, :3, :3] = head._rotvec_to_mat(dr) @ (
                R @ head._rotvec_to_mat(corr.float())
            )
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
            b=torch.stack(bases, 1),
            R_q=torch.stack(quats, 1),
            c=torch.stack(corrections, 1),
            d_R=torch.stack(rotations, 1),
            camera_state=state,
        )


def continued_attention(att, x, past, seen, n, width, h, w):
    """Apply absolute-frame RoPE to the bounded raw KV cache and the incoming chunk."""
    b, length, dim = x.shape
    heads = att.num_heads
    q, k, v = (
        att.qkv(x).reshape(b, length, 3, heads, dim // heads).transpose(1, 3).unbind(2)
    )
    kv = tuple(new.reshape(b, heads, n, width, -1) for new in (k, v))
    if past is not None:
        kv = tuple(torch.cat((old, new), 2) for old, new in zip(past, kv))
    k, v = (value.flatten(2, 3) for value in kv)
    prev = kv[0].shape[2] - n
    start = seen - prev
    freqs = att.rope3d_embed(
        seen + n - start, h // 14, w // 14, 5, x.device, f_start=start, f_end=seen + n
    )
    q = apply_rotary_emb(att.q_norm(q).to(v.dtype), freqs[:, :, -length:])
    k = apply_rotary_emb(att.k_norm(k).to(v.dtype), freqs)
    with _sdpa_math_ctx():
        # Match single-exposure SDPA reductions and avoid materializing a dense
        # pixel-token attention mask for the entire continued chunk.
        pieces = []
        for j, query in enumerate(q.split(width, 2)):
            end = prev + j + 1
            visible = slice(max(0, end - 12) * width, end * width)
            pieces.append(
                torch.nn.functional.scaled_dot_product_attention(
                    query.contiguous(),
                    k[:, :, visible].contiguous(),
                    v[:, :, visible].contiguous(),
                )
            )
        out = torch.cat(pieces, 2)
    out = att._apply_output_gate(x, out.transpose(1, 2).reshape_as(x))
    return att.proj_drop(att.proj(out)), kv


class MetricABot(nn.Module):
    def __init__(self, weights=DEFAULT_WEIGHTS, arm="spatial_ray_imu", max_frames=4096):
        super().__init__()
        if arm != "spatial_ray_imu":
            raise ValueError(arm)
        self.arm = arm
        self.network = net = load_native(weights, max_frames)
        for block in net.decoder:
            for name in ("qkv", "proj"):
                setattr(block.attn, name, LoRALinear(getattr(block.attn, name)))
        self.patch_adapter = MetricPatchAdapter()
        self.motion_adapter = MotionTokenAdapter()
        self.rho_z = ZeroReadout(net.point_head.proj.in_features, 1)
        self.register_buffer("g", torch.zeros(()))
        self.pose_composer = MetricPoseComposer()
        self.trainable_parameter_summary()

    def trainable_parameter_summary(self):
        counts, allowed = {}, set()
        for module in self.modules():
            if isinstance(module, LoRALinear):
                params = [module.A.weight, module.B.weight]
            elif isinstance(
                module,
                (MetricPatchAdapter, MotionTokenAdapter, MetricPoseComposer),
            ):
                params = list(module.parameters())
            elif module is self.rho_z:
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
        seen,
        ckpt,
    ):
        assert long_sequence_parallel
        net = self.network
        x = torch.cat((registers, patch), 1)
        width = x.shape[1]
        pos = net._build_pos_grid(b, n, h, w, x.device).reshape(b * n, width, 2)
        fused, new_carry = [], []
        mask = None
        for i, block in enumerate(net.decoder):
            if i % 2 == 0:
                x, pos = x.reshape(b * n, width, -1), pos.reshape(b * n, width, 2)
                op = partial(
                    block,
                    xpos=pos,
                    attn_mask=None,
                    past_key_values=None,
                    use_cache=False,
                )
                x = checkpoint(op, x, use_reentrant=False) if ckpt else op(x)
            else:
                x, pos = x.reshape(b, n * width, -1), pos.reshape(b, n * width, 2)
                attn = block.attn
                past = carry[i // 2] if carry is not None else None
                prev = past[0].shape[2] if past is not None else 0
                if mask is None and not streaming_inference:
                    mask = attn.compute_memory_attn_bias(
                        t_past=prev,
                        num_new_frames=n,
                        tokens_per_frame=width,
                        dtype=x.dtype,
                        device=x.device,
                    )

                def global_block(hid, blk=block, positions=pos, bias=mask, kv_in=past):
                    att = blk.attn
                    xn = blk.norm1(hid)
                    if not streaming_inference or (seen == 0 and n == 1):
                        out, kv = att.stream_chunk_forward(
                            xn,
                            pos_q=positions,
                            past_key_values=None,
                            num_new_frames=n,
                            chunk_key_positions=positions,
                            cached_streaming_attn_bias=bias,
                            image_hw=(h, w),
                            patch_start_idx=net.patch_start_idx,
                        )
                    else:
                        out, kv = continued_attention(
                            att, xn, kv_in, seen, n, width, h, w
                        )
                    hid = hid + blk.ls1(out)
                    return hid + blk.ls2(blk.mlp(blk.norm2(hid))), kv

                x, kv = (
                    checkpoint(global_block, x, use_reentrant=False)
                    if ckpt
                    else global_block(x)
                )
                if streaming_inference:
                    new_carry.append(
                        tuple(v[:, :, -11:].detach().contiguous() for v in kv)
                    )
            if i >= 34:
                fused.append(x.reshape(b * n, width, -1))
        return torch.cat(fused, -1), pos.reshape(b * n, width, 2), new_carry

    def _forward(self, imgs, p, state, streaming, ckpt, penultimate):
        net = self.network
        b, n, _, h, w = imgs.shape
        seen = state.frames if state is not None else 0
        images = (imgs - net.image_mean) / net.image_std
        patch = net.encoder(images.flatten(0, 1), is_training=True)[
            "x_norm_patchtokens"
        ]
        reg = net.register_token.repeat(b, n, 1, 1).flatten(0, 1)
        if streaming and n > 1:
            # Sensor convolutions and the small register MLP use the same batch
            # width at every exposure, including across stream chunk boundaries.
            packets = [slice_packet(p, i, i + 1) for i in range(n)]
            patch_delta = torch.stack(
                [self.patch_adapter(f) for f in packets], 1
            ).flatten(0, 1)
            deltas, embeddings = zip(*(self.motion_adapter(f) for f in packets))
            register_delta = torch.stack(deltas, 1).flatten(0, 1)
            motion = torch.cat(embeddings, 1)
        else:
            patch_delta = self.patch_adapter(p)
            register_delta, motion = self.motion_adapter(p)
        patch = patch + patch_delta.to(patch.dtype)
        reg = reg + register_delta.to(reg.dtype)
        hidden, pos, carry = self._decode(
            patch,
            reg,
            b,
            n,
            h,
            w,
            long_sequence_parallel=True,
            streaming_inference=streaming,
            carry=state.kv if state is not None else None,
            seen=seen,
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
                net.point_head([point[:, 5:]], (h, w))
                .reshape(b, n, h, w, 3)
                .split([2, 1], -1)
            )
            anchor, scale = causal_scale(
                p.sparse_depth,
                l_theta[..., 0],
                p.lidar_valid,
                state.scale if state is not None else None,
            )
            a = self.g * anchor + self.rho_z(point[:, :5].mean(1)).reshape(b, n)
            z = depth_from_log_z(
                l_theta + a[..., None, None, None], net.point_z_log_max
            )
            local = torch.cat((xy * z, z), -1)
            out = self.pose_composer(
                net.camera_head,
                camera.float().reshape(b, n, -1, camera.shape[-1]),
                self.g * anchor.detach(),
                motion.float(),
                state.camera if state is not None else None,
            )
            world = torch.einsum(
                "bnij,bnhwj->bnhwi", out["camera_poses"], homogenize_points(local)
            )[..., :3]
            out.update(
                m_t=anchor,
                points=world,
                local_points=local,
                xy=xy,
                l_theta=l_theta,
                a_t=a,
                z_m=z,
            )
            if penultimate:
                out["penultimate"] = hidden.reshape(b, n, *hidden.shape[1:])
        camera_state = out.pop("camera_state")
        return out, StreamState(
            carry,
            camera_state,
            ScaleState(scale.N.detach(), scale.D.detach()),
            seen + n,
        )

    def forward_clip(
        self, imgs, packet, *, return_penultimate=False, gradient_checkpointing=True
    ):
        return self._forward(
            imgs,
            packet,
            None,
            False,
            self.training and gradient_checkpointing,
            return_penultimate,
        )[0]

    forward = forward_clip

    def forward_chunk(self, imgs, packet, state=None, *, return_penultimate=False):
        return self._forward(
            imgs,
            packet,
            state,
            True,
            self.training and torch.is_grad_enabled(),
            return_penultimate,
        )

    @torch.no_grad()
    def iter_stream(self, frames, *, return_penultimate=False):
        state = None
        for image, packet in frames:
            out, state = self.forward_chunk(
                image, packet, state, return_penultimate=return_penultimate
            )
            yield out

    def stream_sequence(self, imgs, packet, *, return_penultimate=False):
        frames = (
            (imgs[:, i : i + 1], slice_packet(packet, i, i + 1))
            for i in range(imgs.shape[1])
        )
        parts = list(self.iter_stream(frames, return_penultimate=return_penultimate))
        return {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}
