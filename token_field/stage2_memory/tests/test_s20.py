import io
import tarfile

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from token_field.stage2_memory import probe, score, stream


@pytest.mark.parametrize("retired,bias", [(0, False), (1, True), (17, False)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_split_lse_matches_dense(retired, bias, dtype):
    gen = torch.Generator().manual_seed(203)

    def rand(n):
        return torch.randn(1, 3, n, 64, generator=gen).to(dtype)

    q, k, v = rand(7), rand(21 + retired), rand(21 + retired)
    b = torch.zeros(k.shape[-2])
    if bias:
        b[-1] = np.log(11)
    live = stream.partial(q, k[:, :, :21], v[:, :, :21])
    old = stream.partial(q, k[:, :, 21:], v[:, :, 21:], b[21:])
    output, lse = stream.merge(live, old)
    dense = F.scaled_dot_product_attention(q, k, v, attn_mask=b[None, None, None, :])
    err = (output - dense.float()).abs().max().item()
    print(f"{dtype} retired={retired} bias={bias} dense/split max_abs={err:.9g}")
    assert err < (1e-6 if dtype == torch.float32 else 0.006)
    expected = (q.float() @ k.float().transpose(-1, -2) / 8 + b).logsumexp(-1)
    torch.testing.assert_close(lse, expected)
    if retired == 0:
        assert torch.equal(output, live[0])


@pytest.mark.parametrize(
    "arm,layer,restores", [("D", 23, False), ("U12", 11, False), ("U12", 12, True), ("F24", 0, True)]
)
def test_actual_page_read_at_first_eviction(arm, layer, restores):
    capacity, patches = 80, 576
    bank = stream.Pages(torch.zeros(1, 1, 1, 2), capacity, patches, stream.restores(arm, layer))
    for t in range(capacity):
        patch = torch.full((1, 1, patches, 2), t, dtype=torch.float32)
        special = torch.full((1, 1, 5, 2), -1 - t, dtype=torch.float32)
        kv = torch.cat((patch, special), dim=2)
        bank.write(t, 1, kv, kv)
        kv.fill_(999)
        actual = bank.read(stream.read_ranges(t, restores), t)[0][0, 0, :, 0]
        ids = list(range(t + 1))
        if not restores:
            ids = [i for i in ids if i < 8 or i > t - 64]
        expected = [i for i in ids for _ in range(576)] + [-1 - i for i in range(t + 1) for _ in range(5)]
        assert actual.tolist() == expected
    assert bank.special.untyped_storage().nbytes() == bank.special.numel() * bank.special.element_size()
    assert bank.special.untyped_storage().data_ptr() != bank.patch.untyped_storage().data_ptr()


def test_diagnostic_source_mass_and_packed_camera():
    rows = stream.sample_rows(18, 32)
    assert rows[:5] == list(range(576, 581)) and len(set(rows[5:])) == 16
    q = torch.zeros(1, 2, 21, 64)
    bank = stream.Pages(q, 90, 1, True)
    for t in range(90):
        k = torch.zeros(1, 2, 6, 64)
        v = k.clone()
        v[:, :, 0] = 1 if t in range(8, 26) else 0
        bank.write(t, 1, k, v)
    obs = stream.compare_reads(q, bank, 89, (12, 16))
    for k, val in enumerate((18 / 540, 4 / 540, 8 * 18 / 540)):
        torch.testing.assert_close(obs[..., k], torch.full_like(obs[..., k], val))


def test_oq_inputs_and_archived_locked_gauge():
    frames, ids = probe.oq_inputs()
    assert frames.shape == (352, 288, 512, 3) and frames.dtype == np.uint8
    assert len(set(ids)) == 352
    with tarfile.open(score.ARCHIVE) as tar:
        with np.load(io.BytesIO(tar.extractfile("artifacts/oq01_A8.npz").read())) as f:
            truth = score.oq_truth(ids)
            np.testing.assert_allclose(truth, f["truth"], atol=3e-5)
            result = score.oq_score(f["poses_c2w"], truth)
    print("Archive re-score", result)
    for key, expected in score.ARCHIVE_CHECK.items():
        assert result[key] == pytest.approx(expected, abs=0.0006)


def test_hilti_stride_restarts_with_no_truth_filter():
    for n, last in [(2207, 2200), (2283, 2280)]:
        ids = list(probe.sample_indices(n))
        assert ids == list(range(0, last + 1, 10))
    assert len(probe.sample_indices(2207)) == 221
    assert len(probe.sample_indices(2283)) == 229


def test_frozen_gauge_and_seam_exclusion():
    i = np.arange(160)
    p = np.tile(np.eye(4), (len(i), 1, 1))
    p[:, :3, 3] = np.stack((i * 1.4, np.sin(i), np.cos(i)), axis=1)
    p[:, :3, :3] = Rotation.from_euler("z", i / 5).as_matrix()
    r = Rotation.from_euler("x", 37, degrees=True).as_matrix()
    g = p.copy()
    g[:, :3, 3] = 3 * p[:, :3, 3] @ r.T + [30, 12, 4]
    g[:, :3, :3] = r @ p[:, :3, :3]
    session = np.array(["A"] * 80 + ["B"] * 80)
    pred_copy = p.copy()
    m = score.hilti_score(p, g, session)
    assert m["B"]["rmse_m"] < 1e-10
    assert m["B"]["rpe10_deg"] < 1e-10
    assert m["B"]["pairs"] == 78
    assert m["B_after64"]["frames"] == 16
    g[80:] = g[80:][::-1]
    n = score.hilti_score(p, g, session)
    assert n["gauge"] == m["gauge"] and n["B"]["rmse_m"] > 100
    np.testing.assert_array_equal(p, pred_copy)


def test_branch_checks_both_pose_components_in_both_directions():
    base = dict(rmse_m=10.0, closure_m=10.0, closure_deg=10.0)
    arms = {"D": base, "U12": dict(base), "F24": dict(base)}
    for key, changed in (("rmse_m", 12.0), ("closure_m", 8.0), ("closure_deg", 12.0)):
        arms["U12"] = dict(base, **{key: changed})
        assert score.decision(arms)["branch"] == "S2-1"
    arms["U12"] = dict(base, closure_deg=11.99)
    assert score.decision(arms)["branch"] == "place-conditioned read"


def test_shadow_disposable_read_replaces_only_the_uncommitted_tail():
    # Same pre-step history for both masks, including all specials exactly once.
    b = stream.Pages(torch.zeros(1, 1, 1, 1), 301, 1, True)
    for t in range(300):
        x = torch.full((1, 1, 6, 1), float(t))
        b.write(t, 1, x, x)
    for first in (30, 100):
        x = torch.full((1, 1, 6, 1), float(first + 300))
        b.write(300, 1, x, x)
        kv, _ = b.read(stream.read_ranges(300, True, (first, first + 16)), 300)
        values = kv.flatten()
        ids = list(range(8)) + list(range(first, first + 16)) + list(range(237, 300)) + [first + 300]
        assert values[:88].tolist() == ids
        assert values[88:].tolist() == [v for v in list(range(300)) + [first + 300] for _ in range(5)]


@torch.inference_mode()
def test_small_native_blocks_short_replay_and_disposable_camera():
    """Reduced-width CPU fixture exercises the real projection, RoPE, FFN and camera API."""
    from types import SimpleNamespace
    from lingbot_map2.layers.block import Block
    from lingbot_map2.heads.camera_head import CameraHead
    from token_field.stage0_lingbot_v2.sdpa_stream import SDPACausalStream

    class SmallAggregator:
        def __init__(self):
            self.frame_blocks = [Block(8, 1).eval() for _ in range(24)]
            self.global_blocks = [Block(8, 1).eval() for _ in range(24)]
            self.token_basis = torch.randn(1, 1, 9, 8)
            self.frequencies = torch.randn(9, 4)

        def embed(self, images, start):
            n = images.shape[1]
            tokens = images.mean(dim=(2, 3, 4))[:, :, None, None] * self.token_basis
            phase = (torch.arange(start, start + n)[:, None, None] + 1) * self.frequencies
            return tokens, None, torch.polar(torch.ones_like(phase), phase)

    torch.manual_seed(203)
    native = SimpleNamespace(
        aggregator=SmallAggregator(),
        camera_head=CameraHead(dim_in=16, num_heads=1, trunk_depth=1).eval(),
        depth_head=None,
    )
    native.camera_head.pose_branch.fc2.weight[-2:].zero_()
    native.camera_head.pose_branch.fc2.bias[-2:].fill_(0.25)
    frames = torch.rand(1, 301, 3, 32, 32)
    ref_full = SDPACausalStream(native, window=80, export_layer11=False)
    full = stream.Stream(native, "F24", 80, 1000, (30, 46))
    baseline = stream.Stream(native, "D", 301, 1000, (30, 46))
    shadow = stream.Stream(native, "D", 301, 1000, (30, 46), shadow=True)
    maxima = []
    for t in range(301):
        image = frames[:, t : t + 1]
        if t < 80:
            expected = ref_full.step(image, depth=False)
        if t < 7:
            continue
        batch = frames[:, :8] if t == 7 else image
        if t < 80:
            diff = np.max(np.abs(full.step(batch) - expected["poses_c2w"]))
            maxima.append(float(diff))
            assert diff < 1e-6
        if t == 300:
            old_camera = [dict(row) for row in shadow.camera]
            near = shadow.step(batch, selection=(30, 46))
            far = shadow.step(batch, selection=(100, 116))
            np.testing.assert_array_equal(near, shadow.step(batch, selection=(30, 46)))
            assert shadow.t == 300 and np.isfinite(far).all()
            for old, new in zip(old_camera, shadow.camera):
                assert all(new[key] is value for key, value in old.items())
        np.testing.assert_array_equal(baseline.step(batch), shadow.step(batch))
    print("CPU reduced-width native blocks: 80-frame never-evict max pose discrepancy", max(maxima))


def test_post_rope_fp32_norm_and_bf16_values_enter_flash_in_one_dtype():
    from lingbot_map2.layers.block import Block
    from lingbot_map2.aggregator.stream import prepare_global

    class FloatNorm(torch.nn.LayerNorm):
        def forward(self, x):
            return super().forward(x.float())

    block = Block(64, 1).eval()
    block.attn.q_norm = FloatNorm(64)
    block.attn.k_norm = FloatNorm(64)
    tokens = torch.randn(1, 1, 21, 64)
    freqs = torch.polar(torch.ones(21, 32), torch.randn(21, 32))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        p, q, k, v = prepare_global(block, tokens, freqs)
        assert q.dtype == k.dtype == torch.float32 and v.dtype == torch.bfloat16
        pp, qq, kk, vv = stream.attention_inputs(block, tokens, freqs)
    torch.testing.assert_close(pp, p)
    torch.testing.assert_close(qq, q.bfloat16())
    torch.testing.assert_close(kk, k.bfloat16())
    torch.testing.assert_close(vv, v)
    bank = stream.Pages(kk, 80, 16, True)
    assert bank.patch.dtype == bank.special.dtype == torch.bfloat16


def test_partial_report_keeps_finished_D_and_rejects_bad_shadow(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(dir=score.OUT) as directory:
        dest = Path(directory)
        names = [f"cam0_{i:04d}" for i in range(352)]
        p = score.oq_truth(names)
        np.savez(dest / "oq01_input.npz", ids=names)
        np.savez(dest / "oq01_D.npz", poses_c2w=p)
        score.write_json(
            dest / "oq01_D.json", dict(peak_allocated_bytes=1234, peak_reserved_bytes=5678, ms_frame=5)
        )
        score.write_json(dest / "oq01_shadow_check.json", dict(max_abs_pose_vs_D=0.4))
        monkeypatch.setattr(score, "OUT", dest)
        score.build_report("interrupted fixture")
        import json

        r = json.loads((dest / "s20_report.json").read_text())
        assert r["oq01"]["arms"]["D"]["peak_allocated_bytes"] == 1234
        assert "place_replay" not in r["oq01"] and r["branch"] == "undetermined"
        assert r["status"] == "interrupted fixture"
