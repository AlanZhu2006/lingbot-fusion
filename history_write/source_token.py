"""Write the actual pre-QKV latent patch tokens of the two A keyframes."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from stream import BLOCK, ROOT, forward, load_model
from experiment import image_hash, prepare_event
from fit import Editor, fit
from lingbot_map.layers.rope import apply_rotary_emb


class SourceTokens:
    def capture(self, model, frames):
        agg = model.aggregator
        self.attn = agg.global_blocks[BLOCK].attn
        self.offset = agg.patch_start_idx

        def save(module, args):
            self.tokens = args[0].detach()

        handle = self.attn.qkv.register_forward_pre_hook(save)
        try:
            prediction = forward(model, frames)
        finally:
            handle.remove()
        self.positions = agg._cached_pos3d
        return prediction

    def project(self, cache, delta):
        batch, length, width = self.tokens.shape
        source = self.tokens.view(batch, 2, length // 2, width)
        changed = torch.cat(
            (source[:, :, : self.offset], source[:, :, self.offset :] + delta[None]),
            dim=2,
        )
        qkv = self.attn.qkv(changed.flatten(1, 2)).view(
            batch, length, 3, self.attn.num_heads, self.attn.head_dim
        )
        _, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        k = apply_rotary_emb(self.attn.k_norm(k), self.positions)
        new = {}
        for kind, data in (("k", k), ("v", v)):
            key = f"{kind}_{BLOCK}"
            base = cache[key]
            new[key] = torch.cat(
                (data.reshape_as(base[:, :, :2]), base[:, :, 2:]), dim=2
            )
        return new


class TokenEditor(Editor):
    def predict(self, b, delta):
        cache = self.source.project(b.before, delta)
        return b.read(cache[f"v_{BLOCK}"], cache[f"k_{BLOCK}"])


def run(model, root, event, out, intervening=None):
    source = SourceTokens()
    meta, frames, _, _, scale, addr, a_idx, b, b_idx, measure = prepare_event(
        model, root, event, source, intervening
    )
    editor = TokenEditor("history", b, a_idx, b_idx, addr.count)
    editor.source = source
    zero = torch.zeros(editor.shape)
    baseline = source.project(b.before, zero)
    assert all(torch.equal(t, b.before[k]) for k, t in baseline.items()), (
        "pre-QKV replay mismatch"
    )
    code, basis, receipt = fit(editor, b, measure)
    agg = model.aggregator
    cache, counter = dict(agg.kv_cache), agg.total_frames_processed
    delta = editor.routed(code, basis, a_idx)
    patches = source.project(cache, delta)
    for key, value in patches.items():
        assert torch.equal(value[:, :, 2:], cache[key][:, :, 2:])
        assert torch.equal(
            value[:, :, :2, : b.offset], cache[key][:, :, :2, : b.offset]
        )
    c = frames[:, 5:6]

    def read(change):
        agg.kv_cache, agg.total_frames_processed = {**cache, **change}, counter
        return forward(model, c)[0] * scale

    frozen, written, restored = read({}), read(patches), read({})
    assert torch.equal(frozen, restored)
    d = out / event.name
    d.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        d / "c-depth-m.npz", frozen=frozen.numpy(), token=written.numpy()
    )
    # Persist scene edits and the mapping from historical patch index to its spatial cell.
    active = torch.unique(a_idx[a_idx < addr.count])
    np.savez_compressed(
        d / "token-edit.npz",
        cell=active.numpy(),
        code=code[active].numpy(),
        basis=basis.numpy(),
        patch_cell=a_idx.numpy(),
        null_cell=addr.count,
    )
    result = dict(
        event=event.name,
        c_sha256=image_hash(c),
        scale=scale,
        branch=receipt,
        block=BLOCK,
        c_time=meta["times"][5],
        projected_zero_is_native=True,
        arrivals_before_c=counter,
        full_patch_frames=int(cache[f"k_{BLOCK}"].shape[2]),
        evicted_specials_present=cache.get(f"k_{BLOCK}_special") is not None,
        restore_max_m=float((frozen - restored).abs().max()),
        c_change_m=float((written - frozen).abs().mean()),
        k_change_norm=float((patches[f"k_{BLOCK}"] - cache[f"k_{BLOCK}"]).norm()),
        v_change_norm=float((patches[f"v_{BLOCK}"] - cache[f"v_{BLOCK}"]).norm()),
    )
    (d / "receipt.json").write_text(json.dumps(result, indent=2))
    print(
        event.name,
        "chosen",
        receipt["chosen"],
        "C change",
        result["c_change_m"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "runs/long-oxford")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/history-write/source"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    model = load_model()
    events = sorted((args.root / "events").iterdir())
    for event in events[args.start : args.limit]:
        if (args.output / event.name / "receipt.json").exists():
            continue
        start = time.monotonic()
        run(model, args.root, event, args.output)
        print("seconds", round(time.monotonic() - start, 1), flush=True)
