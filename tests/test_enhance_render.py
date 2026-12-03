"""tests/test_enhance_render.py — LUT 封顶/空间降采样 + cov3d 缓存清理回归。

- LUTNet.in_max=0、sample_size=0 与旧实现逐元素等价；
- in_max>0 按封顶输入计算；sample_size>0 与「先降采样再旧 forward」一致；
- 大分辨率且未开降采样时告警一次；
- cov3d 缓存可显式清理，清理后重算正确，内存管家 release_caches 会自动清理。
"""
from __future__ import annotations

import warnings

import pytest
import torch

import memguard
import render
from enhance import LUTNet
from render import GaussianSet, clear_cov_caches, quat_to_matrix


def _legacy_lut_forward(model: LUTNet, frames: torch.Tensor) -> torch.Tensor:
    """旧版 forward：不封顶，直接 3D CNN + 低秩头。"""
    h = model.net(frames.transpose(1, 2)).flatten(1)
    return model.head(h).reshape(-1, model.lut_size ** 3, 3)


def test_lut_in_max_zero_matches_legacy() -> None:
    torch.manual_seed(7)
    model = LUTNet(9).eval()
    frames = torch.rand(2, 5, 3, 16, 16) * 1.2          # 含 >1 的值
    with torch.no_grad():
        new = model(frames)
        old = _legacy_lut_forward(model, frames)
    assert new.shape == old.shape == (2, 9 ** 3, 3)
    assert torch.allclose(new, old, rtol=1e-6, atol=1e-7)


def test_lut_in_max_caps_input() -> None:
    torch.manual_seed(8)
    model = LUTNet(9, in_max=0.5).eval()
    frames = torch.rand(2, 5, 3, 16, 16) * 1.4
    with torch.no_grad():
        capped = model(frames)
        expected = _legacy_lut_forward(model, frames.clamp(max=0.5))
        below = model(frames.clamp(max=0.5))
    assert capped.shape == (2, 9 ** 3, 3)
    assert torch.allclose(capped, expected, rtol=1e-6, atol=1e-7)
    # 已低于上限的输入：封顶不改变结果（数值上与不封顶一致）
    assert torch.allclose(below, expected, rtol=1e-6, atol=1e-7)


def test_lut_sample_size_zero_matches_legacy() -> None:
    torch.manual_seed(11)
    model = LUTNet(9, sample_size=0).eval()
    frames = torch.rand(1, 5, 3, 64, 96)
    with torch.no_grad():
        new = model(frames)
        old = _legacy_lut_forward(model, frames)
    assert model.sample_size == 0
    assert new.shape == old.shape == (1, 9 ** 3, 3)
    assert torch.allclose(new, old, rtol=1e-6, atol=1e-7)


def test_lut_sample_size_downsample_matches() -> None:
    torch.manual_seed(12)
    model = LUTNet(9, sample_size=64).eval()
    frames = torch.rand(1, 5, 3, 96, 128)
    with torch.no_grad():
        out = model(frames)
        resized = model._resize_input(frames)
        expected = _legacy_lut_forward(model, resized)
    assert max(resized.shape[-2:]) == 64                # 长边降到 64
    assert tuple(resized.shape[-2:]) == (48, 64)        # 保比例 96:128
    assert out.shape == (1, 9 ** 3, 3)
    assert torch.allclose(out, expected, rtol=1e-6, atol=1e-7)


def test_lut_sample_size_noop_when_small() -> None:
    torch.manual_seed(13)
    model = LUTNet(9, sample_size=64).eval()
    frames = torch.rand(1, 5, 3, 48, 64)               # 长边已 ≤ 64
    with torch.no_grad():
        out = model(frames)
        expected = _legacy_lut_forward(model, frames)
    assert torch.allclose(out, expected, rtol=1e-6, atol=1e-7)


def test_lut_warns_large_input_without_sample() -> None:
    model = LUTNet(9)
    with pytest.warns(RuntimeWarning, match="OOM"):
        model._maybe_warn_oom(4320, 7680, 5)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model._maybe_warn_oom(4320, 7680, 5)            # 只告警一次
        LUTNet(9, sample_size=256)._maybe_warn_oom(4320, 7680, 5)  # 开了降采样不告警
    assert not rec


def test_apply_lut_streamed_matches_full_frame() -> None:
    """8K 调色流式：按行带分块的结果与整帧 grid_sample 一致，auto 小图不改变行为。"""
    from enhance import _identity_lut, apply_lut, apply_lut_streamed

    torch.manual_seed(21)
    frames = torch.rand(1, 3, 3, 40, 56)
    lut = _identity_lut(9)
    full = apply_lut(frames, lut)
    # off / auto 且未达阈值：与整帧逐元素一致（旧行为）
    assert torch.equal(apply_lut_streamed(frames, lut, mode="off"), full)
    assert torch.equal(apply_lut_streamed(frames, lut, mode="auto", long_side=4096), full)
    # on / auto 达到阈值：按行带流式，数值一致
    assert torch.allclose(apply_lut_streamed(frames, lut, mode="on", rows=7), full,
                          rtol=1e-6, atol=1e-6)
    assert torch.allclose(apply_lut_streamed(frames, lut, mode="auto", long_side=50), full,
                          rtol=1e-6, atol=1e-6)
    # 行长不小于图高时退化为整帧
    assert torch.equal(apply_lut_streamed(frames, lut, mode="on", rows=64), full)
    with pytest.raises(ValueError, match="stream_window"):
        apply_lut_streamed(frames, lut, mode="bogus")


def _expected_cov(g: GaussianSet) -> torch.Tensor:
    R = quat_to_matrix(g.quat)
    S = torch.diag_embed(g.scales)
    return R @ S @ S.transpose(-1, -2) @ R.transpose(-1, -2)


def test_cov_cache_clear_and_recompute() -> None:
    torch.manual_seed(9)
    g = GaussianSet(256)
    with torch.no_grad():
        first = g.cov3d()
        assert g._cov_cache is not None
        assert torch.equal(g.cov3d(), first)            # 命中缓存
        g.quat.data.normal_()                           # 参数变化 -> 缓存失效
        mutated = g.cov3d()
        assert torch.allclose(mutated, _expected_cov(g), rtol=1e-5, atol=1e-6)

        g.clear_cov_cache()
        assert g._cov_cache is None
        recomputed = g.cov3d()                          # 清理后重算
        assert torch.allclose(recomputed, _expected_cov(g), rtol=1e-5, atol=1e-6)
        assert g._cov_cache is not None                 # 重算后再次缓存


def test_clear_cov_caches_covers_all_sets() -> None:
    a, b = GaussianSet(64), GaussianSet(64)
    with torch.no_grad():
        a.cov3d()
        b.cov3d()
    assert clear_cov_caches() >= 2
    assert a._cov_cache is None and b._cov_cache is None


def test_release_caches_clears_cov_cache() -> None:
    """内存管家压力路径（release_caches）应自动清理已注册的 cov 缓存。"""
    g = GaussianSet(64)
    with torch.no_grad():
        g.cov3d()
    assert g._cov_cache is not None
    memguard.release_caches()
    assert g._cov_cache is None
    assert render.clear_cov_caches in memguard._CACHE_CLEARERS
