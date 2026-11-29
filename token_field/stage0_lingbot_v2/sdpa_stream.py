"""Pure-PyTorch differentiable frame-masked SDPA runner for LingBot-Map 2.0 + layer-11 export."""

import torch
import torch.nn.functional as F

from lingbot_map2.aggregator.base import finish_global, unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.utils.pose_enc import decode_predictions


def compress_layer11_tokens(tokens_b1pc, patch_h, patch_w, grid=(4, 4), special=5):
    """Compress [1, F, 5+H*W, C] layer-11 post-global hidden state into [F, 5+grid_h*grid_w, C].

    Preserves the 5 native special tokens plus adaptive-averaged 4x4 spatial cells whose
    centers retain the original (patch_h, patch_w) normalized RoPE extent.
    """
    b, frames, total, dim = tokens_b1pc.shape
    assert b == 1 and total == special + patch_h * patch_w
    spec = tokens_b1pc[0, :, :special]  # [F, 5, C]
    patches = tokens_b1pc[0, :, special:].reshape(frames, patch_h, patch_w, dim)
    pooled = F.adaptive_avg_pool2d(
        patches.permute(0, 3, 1, 2).contiguous(), grid
    ).permute(0, 2, 3, 1).reshape(frames, grid[0] * grid[1], dim)
    return torch.cat((spec, pooled), dim=1)  # [F, 5 + gh*gw, C]


def _build_packed_sdpa_mask(num_frames, patches, special, scale_frames, window, device):
    """Exact causal visibility mask for packed [patches_all_frames | specials_all_frames] order.

    Every frame t attends to:
      - all patches + specials of frames in [0, scale_frames) if t < scale_frames (init bidirectional)
      - otherwise: all patches of anchors [0, scale_frames), window [max(scale_frames, t-window+1), t],
        plus specials of ALL frames [0, t].
    """
    p = patches - special
    n_patch_tok = num_frames * p
    total = num_frames * patches
    q_frame = torch.cat([
        torch.arange(num_frames, device=device).repeat_interleave(p),
        torch.arange(num_frames, device=device).repeat_interleave(special),
    ])
    k_frame = q_frame
    k_is_special = torch.zeros(total, dtype=torch.bool, device=device)
    k_is_special[n_patch_tok:] = True

    qf = q_frame[:, None]
    kf = k_frame[None, :]
    in_init = (qf < scale_frames) & (kf < scale_frames)
    causal = kf <= qf
    in_anchor = kf < scale_frames
    in_window = kf >= torch.clamp(qf - (window - 1), min=scale_frames)
    visible = in_init | (causal & (k_is_special[None, :] | in_anchor | in_window))
    return visible[None, None]  # [1, 1, total, total]


class SDPACausalStream:
    """Exact pure-PyTorch SDPA streaming engine matching LingBot-Map 2.0's PagedKVCache semantics.

    Supports arbitrary scale_frames (A=8 native, A=1 strict causal, A=3 Task A), exports
    layer-11 1024-d post-global hidden states, and requires zero FlashInfer dependency.
    """

    def __init__(self, native, *, scale_frames=8, window=64, dtype=torch.bfloat16, export_layer11=True):
        self.native = native
        self.scale_frames = int(scale_frames)
        self.window = int(window)
        self.dtype = dtype
        self.export_layer11 = export_layer11
        self._pending = []
        self._count = 0
        self._patch_kv = None   # list[layer] of list[(frame_idx, k[H,P,D], v[H,P,D])]
        self._special_kv = None # list[layer] of list[(k[H,5,D], v[H,5,D])]
        self._camera = None
        self.layer11_compressed = []

    @property
    def ready(self):
        return self._count >= self.scale_frames

    @torch.inference_mode()
    def step(self, image_11chw, *, depth=True):
        """Feed one preprocessed [1, 1, 3, H, W] float32 RGB tensor on model device."""
        if not self.ready and len(self._pending) + 1 < self.scale_frames:
            self._pending.append(image_11chw)
            return None
        images = torch.cat([*self._pending, image_11chw], dim=1) if self._pending else image_11chw
        self._pending.clear()
        count, height, width = images.shape[1], images.shape[-2], images.shape[-1]
        patch_h, patch_w = height // 16, width // 16
        agg = self.native.aggregator
        needed = {4, 11, 17, 23} if (depth and self.native.depth_head is not None) else {23}
        features = {}
        dev = images.device
        use_amp = (dev.type == "cuda") and (self.dtype in (torch.bfloat16, torch.float16))
        with torch.autocast(dev.type, dtype=self.dtype, enabled=use_amp):
            tokens, spatial, temporal = agg.embed(images, self._count)
            patches, channels = tokens.shape[-2:]
            n_layers = len(agg.global_blocks)
            if self._patch_kv is None:
                self._patch_kv = [[] for _ in range(n_layers)]
                self._special_kv = [[] for _ in range(n_layers)]
            for layer, block in enumerate(agg.global_blocks):
                frame_tokens = agg.frame_blocks[layer](
                    tokens.reshape(count, patches, channels), pos=spatial
                ).reshape(1, count, patches, channels)
                packed, query, key, value = prepare_global(block, frame_tokens, temporal)
                # Unpack [1, H, count, patches, D] -> split specials[:5] and patches[5:]
                uk = unpack_tokens(key, count, patches, 5)
                uv = unpack_tokens(value, count, patches, 5)
                kv_dtype = self.dtype if dev.type == "cuda" else uk.dtype
                for f_i in range(count):
                    f_idx = self._count + f_i
                    self._patch_kv[layer].append(
                        (f_idx, uk[0, :, f_i, 5:].to(kv_dtype), uv[0, :, f_i, 5:].to(kv_dtype))
                    )
                    self._special_kv[layer].append(
                        (uk[0, :, f_i, :5].to(kv_dtype), uv[0, :, f_i, :5].to(kv_dtype))
                    )
                # Evict patch pages outside anchors [0, A) U window [t-W+1, t]
                newest = self._count + count - 1
                win_start = max(self.scale_frames, newest + 1 - self.window)
                self._patch_kv[layer] = [
                    item for item in self._patch_kv[layer]
                    if item[0] < self.scale_frames or item[0] >= win_start
                ]
                if self._count == 0:
                    output = F.scaled_dot_product_attention(query, key, value)
                    output = output[0].transpose(0, 1)
                else:
                    k_patches = torch.cat([x[1] for x in self._patch_kv[layer]], dim=1)
                    v_patches = torch.cat([x[2] for x in self._patch_kv[layer]], dim=1)
                    k_spec = torch.cat([x[0] for x in self._special_kv[layer]], dim=1)
                    v_spec = torch.cat([x[1] for x in self._special_kv[layer]], dim=1)
                    k_all = torch.cat((k_patches, k_spec), dim=1).unsqueeze(0)
                    v_all = torch.cat((v_patches, v_spec), dim=1).unsqueeze(0)
                    output = F.scaled_dot_product_attention(
                        query.to(k_all.dtype), k_all, v_all
                    )[0].transpose(0, 1)
                tokens = finish_global(block, packed, output)
                tokens = unpack_tokens(tokens, count, patches, 5)
                if layer == 11 and self.export_layer11:
                    self.layer11_compressed.append(
                        compress_layer11_tokens(tokens, patch_h, patch_w).float().cpu()
                    )
                if layer in needed:
                    features[layer] = torch.cat((frame_tokens, tokens), dim=-1)
        with torch.autocast(dev.type, enabled=False):
            poses, self._camera = self.native.camera_head(features[23].float(), self._camera)
            out = {"pose_enc": poses}
            if depth and self.native.depth_head is not None:
                d_pred, d_conf = self.native.depth_head(
                    [features[i].float() for i in (4, 11, 17, 23)],
                    images=images.float(),
                    patch_start_idx=5,
                )
                out.update(depth=d_pred, depth_conf=d_conf)
        res = decode_predictions(out, (height, width), output_device="cpu")
        res["frame_indices"] = list(range(self._count, self._count + count))
        self._count += count
        return res


def forward_packed_differentiable(native, images_1nchw, *, scale_frames=8, window=64):
    """Single-pass differentiable packed frame-masked SDPA forward over [1, N, 3, H, W].

    Used to prove exact numerical equivalence with sequential SDPACausalStream (and future training).
    Note: CameraHead is replayed chronologically frame-by-frame after init to avoid lines 29-32 leakage.
    """
    _, count, _, height, width = images_1nchw.shape
    agg = native.aggregator
    tokens, spatial, temporal = agg.embed(images_1nchw, 0)
    patches, channels = tokens.shape[-2:]
    mask = _build_packed_sdpa_mask(count, patches, 5, scale_frames, window, images_1nchw.device)
    features = {}
    for layer, block in enumerate(agg.global_blocks):
        frame_tokens = agg.frame_blocks[layer](
            tokens.reshape(count, patches, channels), pos=spatial
        ).reshape(1, count, patches, channels)
        packed, query, key, value = prepare_global(block, frame_tokens, temporal)
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        output = output[0].transpose(0, 1)
        tokens = finish_global(block, packed, output)
        tokens = unpack_tokens(tokens, count, patches, 5)
        if layer in (4, 11, 17, 23):
            features[layer] = torch.cat((frame_tokens, tokens), dim=-1)
    # Chronological CameraHead replay: init prefix together, then singleton steps
    f23 = features[23].float()
    poses_all = []
    init_n = min(scale_frames, count)
    p_init, bank = native.camera_head(f23[:, :init_n], None)
    poses_all.append(p_init[-1])
    for t in range(init_n, count):
        p_t, bank = native.camera_head(f23[:, t : t + 1], bank)
        poses_all.append(p_t[-1])
    pose_enc = torch.cat(poses_all, dim=1)
    return pose_enc, features
