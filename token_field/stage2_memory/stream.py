"""Causal LingBot v2 page selection and same-query attention measurements."""

from contextlib import nullcontext
import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from lingbot_map2.aggregator.base import finish_global, unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.utils.pose_enc import decode_predictions


def restores(arm, layer):
    return layer >= {"D": 24, "U12": 12, "F24": 0}[arm]


def read_ranges(t, restore, selection=None):
    """Chronological half-open patch intervals. Specials are appended separately."""
    end = t + 1
    cut = max(8, end - 64)
    if cut == 8 or restore and selection is None:
        return [(0, end)]
    ranges = [(0, 8)]
    if restore and selection is not None:
        a, b = max(8, selection[0]), min(cut, selection[1])
        if a < b:
            ranges.append((a, b))
    return ranges + [(cut, end)]


class Pages:
    """Patch ring (or full chronological array), plus independently owned compact specials."""

    def __init__(self, example, capacity, patches, full):
        self.full, self.patches, self.capacity = full, patches, capacity
        _, heads, _, dim = example.shape
        slots = capacity if full else min(capacity, 72)
        self.patch = example.new_empty((2, heads, slots * patches, dim))
        self.special = example.new_empty((2, heads, capacity * 5, dim))

    def slot(self, t):
        return t if self.full or t < 8 else 8 + (t - 8) % 64

    def write(self, start, count, k, v):
        if start + count > self.capacity:
            raise IndexError("stream capacity exceeded")
        p = self.patches
        for i, x in enumerate((k[0], v[0])):
            for j in range(count):
                s = self.slot(start + j) * p
                self.patch[i, :, s : s + p].copy_(x[:, j * p : (j + 1) * p])
            self.special[i, :, start * 5 : (start + count) * 5].copy_(x[:, count * p :])

    def read(self, ranges, t, specials=True):
        # An interval of live positions can wrap once in the physical ring.
        pieces = []
        p = self.patches
        for a, b in ranges:
            while a < b:
                slot = self.slot(a)
                count = min(b - a, self.patch.shape[2] // p - slot)
                pieces.append(self.patch[:, :, slot * p : (slot + count) * p])
                a += count
        if specials:
            pieces.append(self.special[:, :, : (t + 1) * 5])
        if not pieces:
            pieces.append(self.patch[:, :, :0])
        packed = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=2)
        return packed[0:1], packed[1:2]


def partial(q, k, v, bias=None):
    """Per-head O and natural-log Z. CUDA production reads use Flash SDPA's LSE."""
    if k.shape[-2] == 0:
        return torch.zeros_like(q, dtype=torch.float32), q.new_full(
            q.shape[:-1], -math.inf, dtype=torch.float32
        )
    with torch.autocast(q.device.type, enabled=False):
        if q.is_cuda and q.dtype == torch.bfloat16 and bias is None:
            out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)
            return out.float(), lse[..., : q.size(-2)]
        scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(q.shape[-1])
        if bias is not None:
            scores += bias
        return scores.softmax(-1) @ v.float(), scores.logsumexp(-1)


def merge(first, second):
    a, la = first
    b, lb = second
    total = torch.logaddexp(la, lb)
    return (la - total).exp()[..., None] * a + (lb - total).exp()[..., None] * b, total


def sample_rows(height, width):
    grid = [
        ((2 * i + 1) * height // 8) * width + (2 * j + 1) * width // 8 for i in range(4) for j in range(4)
    ]
    return list(range(height * width, height * width + 5)) + grid


def compare_reads(q, bank, t, source):
    """[head, query, statistic] on fixed Q and K/V. Source is a subset of retired patches."""
    cut = max(8, t + 1 - 64)
    a, b = (min(cut, max(8, x)) for x in source)
    live = partial(q, *bank.read(read_ranges(t, False), t))
    target = partial(q, *bank.read([(a, b)], t, False))
    other = partial(q, *bank.read([(8, a), (b, cut)], t, False))
    total = torch.logaddexp(live[1], torch.logaddexp(target[1], other[1]))
    p_target = (target[1] - total).exp()
    p_retired = p_target + (other[1] - total).exp()
    restored = fused(q, *bank.read([(0, t + 1)], t)).float()
    delta = torch.linalg.vector_norm(restored - live[0], dim=-1)
    return torch.stack((p_retired, p_target, delta), dim=-1)[0]


def fused(q, k, v):
    ctx = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if q.is_cuda else nullcontext()
    with ctx:
        return F.scaled_dot_product_attention(q, k, v)


def attention_inputs(block, tokens, temporal):
    packed, query, key, value = prepare_global(block, tokens, temporal)
    # CUDA autocast can promote Q/K normalization and RoPE to FP32. Round only
    # after RoPE, at the same boundary as the archived attention call.
    dtype = torch.bfloat16 if value.is_cuda else value.dtype
    return packed, query.to(dtype), key.to(dtype), value.to(dtype)


class Stream:
    """One model clock, one set of per-layer KV pages and one chronological camera bank."""

    def __init__(self, native, arm, capacity, diagnostic_start, source, *, shadow=False):
        self.native, self.arm, self.capacity = native, arm, capacity
        self.diag_start, self.source, self.shadow = diagnostic_start, source, shadow
        self.t = 0
        self.camera = None
        self.banks = []
        self.observations = []
        self.parity = []

    @torch.inference_mode()
    def step(self, images, *, selection=None):
        """First call consumes frames 0..7 together. Disposable calls use the next scratch slot."""
        start = self.t
        count, h, w = images.shape[1], *images.shape[-2:]
        end = start + count - 1
        if count != (8 if start == 0 else 1) or end >= self.capacity:
            raise ValueError("invalid causal arrival")
        if selection is not None and not (self.arm == "D" and self.shadow and start == 300):
            raise ValueError("place replay requires the D shadow immediately before frame 300")
        agg = self.native.aggregator
        obs = []
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            tokens, spatial, temporal = agg.embed(images, start)
            length, channels = tokens.shape[-2:]
            for layer, block in enumerate(agg.global_blocks):
                local = agg.frame_blocks[layer](tokens.reshape(count, length, channels), pos=spatial)
                local = local.reshape(1, count, length, channels)
                packed, q, k, v = attention_inputs(block, local, temporal)
                active = restores(self.arm, layer)
                if start == 0:
                    self.banks.append(Pages(k, self.capacity, length - 5, active or self.shadow))
                bank = self.banks[layer]
                bank.write(start, count, k, v)
                replay = selection is not None and layer >= 12
                if start == 0:
                    out = fused(q, k, v)
                else:
                    keys, values = bank.read(read_ranges(end, active or replay, selection), end)
                    out = fused(q, keys, values)
                    del keys, values
                if end >= self.diag_start and bank.full and selection is None:
                    obs.append(compare_reads(q[:, :, sample_rows(h // 16, w // 16)], bank, end, self.source))
                if self.arm == "F24" and end == 72:
                    # Actual post-RoPE singleton camera and patch queries at the first eviction.
                    sub = q[:, :, [length - 5, 0]]
                    lk, lv = bank.read(read_ranges(end, False), end)
                    rk, rv = bank.read([(8, 9)], end, False)
                    full_k, full_v = bank.read([(0, 73)], end)
                    with torch.autocast(images.device.type, enabled=False):
                        fp32_ref = F.scaled_dot_product_attention(sub.float(), full_k.float(), full_v.float())
                        fp32_out, _ = merge(partial(sub.float(), lk, lv), partial(sub.float(), rk, rv))
                        bf16_out, _ = merge(partial(sub, lk, lv), partial(sub, rk, rv))
                        bf16_ref = fused(sub, full_k, full_v).float()
                        self.parity.append(
                            torch.stack(
                                [
                                    (fp32_out - fp32_ref).abs().amax(),
                                    (bf16_out - bf16_ref).abs().amax(),
                                    (bf16_ref - fp32_ref).abs().amax(),
                                ]
                            )
                            .cpu()
                            .tolist()
                        )
                tokens = unpack_tokens(finish_global(block, packed, out[0].transpose(0, 1)), count, length, 5)
        with torch.autocast(images.device.type, enabled=False):
            poses, camera = self.native.camera_head(torch.cat((local, tokens), dim=-1).float(), self.camera)
        if selection is None:
            if obs:
                self.observations.append(torch.stack(obs).cpu().numpy())
            self.t += count
            self.camera = camera
        return decode_predictions({"pose_enc": poses}, (h, w), output_device="cpu")["poses_c2w"]
