"""Execute LingBot's SDPA stream and replay the differentiable suffix of global block 11."""

import sys
from pathlib import Path
import torch

# Use the upstream optional-dependency fallback for this CPU-only SDPA experiment.
sys.modules.setdefault("flashinfer", None)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/lingbot-map"))
from lingbot_map.models.gct_stream import GCTStream  # noqa: E402

BLOCK = 11
READOUT = (4, 11, 17, 23)


def load_model():
    model = GCTStream(
        img_size=518,
        patch_size=14,
        enable_3d_rope=True,
        max_frame_num=64,
        kv_cache_sliding_window=16,
        kv_cache_scale_frames=2,
        kv_cache_cross_frame_special=True,
        kv_cache_include_scale_frames=True,
        use_sdpa=True,
        camera_num_iterations=4,
    )
    state = torch.load(
        ROOT / "weights/lingbot-map.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    missing, _ = model.load_state_dict(
        state.get("model", state), strict=False, assign=True
    )
    assert not missing, missing
    return model.eval().requires_grad_(False).float()


def depth(model, layers, image):
    return model._predict_depth(layers, image, model.aggregator.patch_start_idx)[
        "depth"
    ][0, :, :, :, 0]


@torch.no_grad()
def forward(model, image, capture=False):
    agg = model.aggregator
    previous = dict(agg.kv_cache)
    layers, _ = model._aggregate_features(
        image, num_frame_for_scale=2, num_frame_per_block=image.shape[1]
    )
    z = depth(model, layers, image)
    if not capture:
        return z
    assert image.shape[1] == 1
    assert (agg.aa_order, agg.aa_block_size) == (["frame", "global"], 1)
    pos = agg._get_positions(1, 1, *image.shape[-2:], device=image.device)
    return Replay(model, image, previous, layers, agg._cached_pos3d, pos), z[0]


class Replay:
    def __init__(self, model, image, before, layers, pos3d, pos):
        self.model, self.image, self.before, self.layers = model, image, before, layers
        self.pos3d, self.pos = pos3d, pos
        self.offset = model.aggregator.patch_start_idx
        self.width = layers[1].shape[-1] // 2

    def read(self, value, key=None):
        """Read the amended previous-frame cache. Each replay privately appends this frame."""
        agg = self.model.aggregator
        cache = {**self.before, f"v_{BLOCK}": value}
        if key is not None:
            cache[f"k_{BLOCK}"] = key
        first = self.layers[1][..., : self.width].contiguous()
        _, _, count, width = first.shape
        tokens = first.reshape(1, count, width)
        layers = [self.layers[0]]
        for idx in range(BLOCK, len(agg.global_blocks)):
            if idx != BLOCK:
                tokens, _, per_frame = agg._process_frame_attention(
                    tokens, 1, 1, count, width, idx, pos=self.pos
                )
                first = per_frame[0]
            tokens = agg.global_blocks[idx](
                tokens.reshape(1, count, width),
                pos=self.pos3d,
                num_patches=count - self.offset,
                num_special=self.offset,
                num_frames=1,
                enable_3d_rope=agg.enable_3d_rope,
                kv_cache=cache,
                global_idx=idx,
                num_frame_per_block=1,
                num_frame_for_scale=2,
                num_register_tokens=agg.num_register_tokens,
            )
            if idx in READOUT:
                layers.append(
                    torch.cat((first, tokens.reshape(1, 1, count, width)), dim=-1)
                )
        return depth(self.model, layers, self.image)[0]


if __name__ == "__main__":
    import time
    import numpy as np

    torch.set_num_threads(8)
    start = time.monotonic()
    print("loading", flush=True)
    model = load_model()
    print("loaded", time.monotonic() - start, flush=True)
    f = sorted((ROOT / "runs/long-oxford/events").glob("*/observations.npz"))[0]
    im = torch.from_numpy(np.load(f)["rgb"]).permute(0, 3, 1, 2)[None].float() / 255
    print("A", forward(model, im[:, :2]).shape, time.monotonic() - start, flush=True)
    replay, z = forward(model, im[:, 2:3], True)
    v = replay.before[f"v_{BLOCK}"].detach().requires_grad_()
    z2 = replay.read(v)
    grad = torch.autograd.grad(z2.log().mean(), v)[0]
    print(
        "identity max",
        float((z - z2).abs().max()),
        "gradient",
        float(grad.norm()),
        "duration",
        time.monotonic() - start,
        flush=True,
    )
