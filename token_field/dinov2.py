"""Offline inference for unchunked DINOv2 B/14 and L/14 checkpoints."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, d // 64, 64).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, d))


class Mlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim)
        self.mlp = Mlp(dim)
        self.ls1 = LayerScale(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1.gamma * self.attn(self.norm1(x))
        return x + self.ls2.gamma * self.mlp(self.norm2(x))


def unit(x):
    return F.normalize(x, dim=-1)


class DINOv2(nn.Module):
    def __init__(self, state):
        super().__init__()
        d = state['cls_token'].shape[-1]
        depth = {768: 12, 1024: 24}[d]
        self.cls_token = nn.Parameter(torch.empty(1, 1, d))
        self.mask_token = nn.Parameter(torch.empty(1, d))
        self.pos_embed = nn.Parameter(torch.empty_like(state['pos_embed']))
        self.register_tokens = None
        if 'register_tokens' in state:
            self.register_tokens = nn.Parameter(torch.empty_like(state['register_tokens']))
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, d, 14, stride=14)
        self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
        self.norm = nn.LayerNorm(d, eps=1e-6)

    def layers(self, rgb):
        """Single CHW RGB. Accept uint8 or floating point in [0,1]."""
        if rgb.ndim != 3 or rgb.shape[0] != 3 or any(s % 14 for s in rgb.shape[1:]):
            raise ValueError("expected CHW RGB with both dimensions divisible by 14")
        rgb = rgb.float() / 255 if rgb.dtype == torch.uint8 else rgb
        mean = rgb.new_tensor([.485, .456, .406])[:, None, None]
        std = rgb.new_tensor([.229, .224, .225])[:, None, None]
        patches = self.patch_embed.proj(((rgb - mean) / std)[None])
        _, d, h, w = patches.shape
        side = math.isqrt(self.pos_embed.shape[1] - 1)
        pos = self.pos_embed[:, 1:].reshape(1, side, side, d).permute(0, 3, 1, 2)
        if (h, w) != (side, side):
            if self.register_tokens is None:
                pos = F.interpolate(pos.float(), scale_factor=((h + .1) / side, (w + .1) / side),
                                    mode='bicubic', align_corners=False)
            else:
                pos = F.interpolate(pos.float(), size=(h, w), mode='bicubic',
                                    align_corners=False, antialias=True)
        tokens = (patches + pos).flatten(2).transpose(1, 2)
        prefix = [self.cls_token + self.pos_embed[:, :1]]
        if self.register_tokens is not None:
            prefix.append(self.register_tokens)
        x = torch.cat([*prefix, tokens], dim=1)
        last = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i >= len(self.blocks) - 4:
                norm = self.norm(x)
                last.append(norm[0, -h*w:].reshape(h, w, d))
        return last, norm[0, 0]

    @torch.inference_mode()
    def extract_features(self, image_rgb_tensor):
        layers, cls = self.layers(image_rgb_tensor)
        last = layers[-1]
        # Standard positive GeM, p=3, on LayerNorm patch activations.
        gem = last.clamp_min(1e-6).pow(3).mean((0, 1)).pow(1/3)
        quad = torch.cat([part.mean((0, 1)) for row in last.tensor_split(2, 0)
                          for part in row.tensor_split(2, 1)])
        return dict(patch_last=unit(last), patch_last4=unit(torch.stack(layers).mean(0)),
                    cls_token=unit(cls), gem_global=unit(gem), quad4=unit(quad))


class SaladHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.dust_bin = nn.Parameter(torch.ones(()))
        self.token_features = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 256))

        def branch(out):
            return nn.Sequential(nn.Conv2d(768, 512, 1), nn.Dropout(.3), nn.ReLU(),
                                 nn.Conv2d(512, out, 1))
        self.cluster_features = branch(128)
        self.score = branch(64)

    def forward(self, patches, cls):
        x = patches.permute(2, 0, 1)[None]
        scores = self.score(x).flatten(2)[0]
        k, n = scores.shape
        scores = torch.cat([scores, self.dust_bin.expand(1, n)])
        log_mass = -math.log(n + k)
        rows = x.new_full((k+1,), log_mass)
        rows[-1] += math.log(n-k)
        v = x.new_zeros(n)
        for _ in range(3):
            u = rows - torch.logsumexp(scores + v, dim=1)
            v = log_mass - torch.logsumexp(scores + u[:, None], dim=0)
        weights = (scores + u[:, None] + v - log_mass)[:-1].exp()
        pooled = self.cluster_features(x).flatten(2)[0] @ weights.T
        return unit(torch.cat([unit(self.token_features(cls)), F.normalize(pooled, dim=0).flatten()]))


class Salad(nn.Module):
    def __init__(self, state):
        super().__init__()
        prefix = 'backbone.model.'
        self.backbone = nn.Module()
        self.backbone.model = DINOv2({k[len(prefix):]: v for k, v in state.items()
                                     if k.startswith(prefix)})
        self.aggregator = SaladHead()

    def forward(self, rgb):
        patches, cls = self.backbone.model.layers(rgb)
        return self.aggregator(patches[-1], cls)


def load_model(path, salad=False):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = Salad(state) if salad else DINOv2(state)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)
