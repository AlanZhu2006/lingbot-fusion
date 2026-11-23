"""Cache causal LingBot depth and fixed projections of its native DPT input patch tokens."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party/lingbot-map"))
from lingbot_map.models.gct_stream import GCTStream  # noqa: E402
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--weights", type=Path, default=ROOT / "weights/lingbot-map.pt")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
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
    ck = torch.load(args.weights, map_location="cpu", mmap=True, weights_only=True)
    state = ck.get("model", ck)
    missing, extra = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"missing checkpoint parameters: {missing[:8]}")
    print("checkpoint loaded", len(extra), "unused tensors", flush=True)
    del ck, state
    model.eval().cuda().requires_grad_(False)
    native_dir = args.output.parent / "native_tokens"
    native_dir.mkdir(parents=True, exist_ok=True)
    token_list = []
    full_tokens = []
    proj = None
    offset_value = None

    def hook(module, inputs, kwargs):
        nonlocal proj, offset_value
        layers = inputs[0]
        offset = kwargs["patch_start_idx"]
        offset_value = int(offset)
        full_tokens.append(
            torch.stack(
                [a.detach().to(device="cpu", dtype=torch.float16)[0] for a in layers],
                dim=1,
            )
        )
        t = layers[-1][:, :, offset:, :].float()
        if proj is None:
            gen = torch.Generator().manual_seed(6143)
            proj = (
                torch.randn(t.shape[-1], 32, generator=gen).to(t) / t.shape[-1] ** 0.5
            )
        token_list.append((F.layer_norm(t, (t.shape[-1],)) @ proj).cpu().float())

    descriptors = []

    def image_descriptor(module, inputs, output):
        image_tokens = (
            output["x_norm_patchtokens"] if isinstance(output, dict) else output
        )
        # Independent-image tokens precede all cross-frame attention and temporal caching.
        descriptors.append(F.normalize(image_tokens.float().mean(dim=1), dim=-1).cpu())

    image_handle = model.aggregator.patch_embed.register_forward_hook(image_descriptor)
    handle = model.depth_head.register_forward_pre_hook(hook, with_kwargs=True)
    for event in sorted(args.events.iterdir()):
        dest = args.output / (event.name + ".npz")
        native = native_dir / (event.name + ".pt")
        if dest.exists() and native.exists():
            continue
        obs = np.load(event / "observations.npz")
        rgb = torch.from_numpy(obs["rgb"]).permute(0, 3, 1, 2).float().div(255)
        h, w = rgb.shape[-2:]
        descriptors.clear()
        token_list.clear()
        full_tokens.clear()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.inference_streaming(
                rgb, num_scale_frames=2, output_device=torch.device("cpu")
            )
        feats = torch.cat(token_list, dim=1)[0].reshape(len(rgb), h // 14, w // 14, -1)
        depths = pred["depth"][0, ..., 0].float().numpy()
        if (
            feats.shape[:3] != (len(rgb), h // 14, w // 14)
            or not np.isfinite(depths).all()
            or depths.min() <= 0
        ):
            raise ValueError(event.name)
        token_tmp = native.with_suffix(".partial.pt")
        torch.save(
            {
                "tokens": torch.cat(full_tokens)[3:7].contiguous().clone(),
                "offset": offset_value,
                "shape": (h, w),
            },
            token_tmp,
        )
        token_tmp.replace(native)
        tmp = dest.with_suffix(".partial.npz")
        poses, _ = pose_encoding_to_extri_intri(
            pred["pose_enc"].float(), build_intrinsics=False
        )
        np.savez_compressed(
            tmp,
            c2w=poses[0].numpy(),
            image_descriptor=torch.cat(descriptors).numpy().astype("f2"),
            depth=depths.astype("f2"),
            features=feats.numpy().astype("f2"),
        )
        tmp.replace(dest)
        print(event.name, depths.shape, tuple(feats.shape), flush=True)
    handle.remove()
    image_handle.remove()


if __name__ == "__main__":
    main()
