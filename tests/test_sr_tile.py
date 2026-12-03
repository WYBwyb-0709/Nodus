"""tests/test_sr_tile.py — SR 空间分块（tile + overlap + 羽化融合）回归。

- 分块/整帧输出形状一致，画质 PSNR 达标（fp32 下 ≥ 40dB，128/64 实测≈90dB）；
- tile_mode=off / 图像小于块 / auto 未超阈值 时与旧整帧实现逐元素一致；
- auto 阈值边界（=阈值不分块，阈值+1 分块）、on 强制分块；
- 块起点全为偶数（否则 stride-2 下采样网格错位、分块不再等价）。
"""
from __future__ import annotations

import math

import pytest
import torch

from enhance import CascadeSR, VideoSRFlow, _feather_1d, _tile_starts
from flow import RectifiedFlow

MOE_KW = dict(n_experts=2, top_k=2, d_style=8)


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    rng = float(a.max() - a.min())
    mse = float(((a - b) ** 2).mean())
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10(max(rng, 1e-12) ** 2 / mse)


def _model(seed: int = 3) -> VideoSRFlow:
    torch.manual_seed(seed)
    return VideoSRFlow(base_ch=8, window=4, moe_kw=MOE_KW).eval()


def _inputs(h: int, w: int, t: int = 4, seed: int = 4):
    torch.manual_seed(seed)
    x_t = torch.rand(1, t, 3, h, w)
    lr_up = torch.rand(1, t, 3, h, w)
    return x_t, lr_up


def test_tile_starts_even_and_cover() -> None:
    starts = _tile_starts(200, 64, 16)
    assert all(s % 2 == 0 for s in starts)
    assert starts[0] == 0 and starts[-1] + 64 == 200
    assert _tile_starts(64, 256, 32) == [0]          # 块比图像大：单块
    assert _tile_starts(200, 64, 0) == [0, 64, 128, 136]


def test_feather_weights_positive_and_ramped() -> None:
    w = _feather_1d(64, 16, True, True, torch.device("cpu"), torch.float32)
    assert float(w.min()) > 0.0                       # 不为 0，避免 acc=0
    assert float(w[0]) < float(w[8]) < 1.0            # 左侧斜坡上升（覆盖前 16 像素）
    assert float(w[16]) == 1.0                        # 斜坡之后为满权重
    assert float(w[-1]) < float(w[-9])
    edge = _feather_1d(64, 16, False, False, torch.device("cpu"), torch.float32)
    assert torch.allclose(edge, torch.ones(64))       # 贴图像边：全 1


def test_tiled_matches_untiled_quality() -> None:
    """PixelNorm + 无效带羽化：重叠 ≥ 2×感受野半径时，分块与整帧几乎逐像素一致。"""
    model = _model()
    x_t, lr_up = _inputs(192, 256)
    t = torch.full((1,), 0.5)
    with torch.no_grad():
        ref = model(x_t, lr_up, t)
        tiled = model(x_t, lr_up, t, tile=128, tile_overlap=64)
    assert tiled.shape == ref.shape
    assert _psnr(ref, tiled) >= 40.0
    assert float((ref - tiled).abs().max()) < 5e-3


def test_tiled_is_deterministic() -> None:
    """分块推理无随机性：同一输入两次结果逐元素一致。"""
    model = _model(seed=7)
    x_t, lr_up = _inputs(192, 256)
    t = torch.full((1,), 0.6)
    with torch.no_grad():
        a = model(x_t, lr_up, t, tile=128, tile_overlap=64)
        b = model(x_t, lr_up, t, tile=128, tile_overlap=64)
    assert torch.equal(a, b)


def test_tiled_noop_below_tile() -> None:
    """图像任一维不超过块长：完全不分块，输出与整帧逐元素一致。"""
    model = _model(seed=5)
    x_t, lr_up = _inputs(32, 48)
    t = torch.full((1,), 0.3)
    with torch.no_grad():
        ref = model(x_t, lr_up, t)
        out = model(x_t, lr_up, t, tile=64, tile_overlap=16)
    assert torch.equal(ref, out)


def test_tiled_shapes_non_square_and_odd_overlap() -> None:
    model = _model(seed=6)
    x_t, lr_up = _inputs(48, 104)
    t = torch.full((1,), 0.7)
    with torch.no_grad():
        out = model(x_t, lr_up, t, tile=40, tile_overlap=9)
    assert out.shape == x_t.shape
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("mode,threshold,expect_tile", [
    ("off", 0, False),
    ("auto", 64, False),          # 输出长边 = 64 → 不超过阈值
    ("auto", 62, True),           # 64 > 62 → 分块
    ("on", 1 << 20, True),        # on 忽略阈值
])
def test_tile_plan_modes(mode: str, threshold: int, expect_tile: bool) -> None:
    sr = CascadeSR(8, 4, 1, moe_kw=MOE_KW, tile_mode=mode, tile_size=32,
                   tile_overlap=8, tile_threshold=threshold)
    tile, overlap = sr.tile_plan(16, 32)           # 该级输出 32x64，长边 64
    assert (tile > 0) == expect_tile
    if expect_tile:
        assert tile == 32 and overlap == 8


def test_tile_plan_threshold_boundary() -> None:
    """auto 阈值是「输出长边 > threshold」：等号不分块，+1 分块。"""
    sr = CascadeSR(8, 4, 1, moe_kw=MOE_KW, tile_mode="auto", tile_size=32,
                   tile_threshold=640)
    assert sr.tile_plan(160, 320)[0] == 0          # 2*320 = 640 → 不分块
    assert sr.tile_plan(160, 321)[0] == 32         # 2*321 = 642 > 640 → 分块


def test_cascade_auto_vs_off_equivalent() -> None:
    """auto 走分块、off 走整帧：同级权重下输出应一致（PSNR ≥ 40dB）。"""
    torch.manual_seed(9)
    kw = dict(base_ch=8, window=4, n_stages=2, moe_kw=MOE_KW)
    on = CascadeSR(tile_mode="auto", tile_size=128, tile_overlap=64,
                   tile_threshold=64, **kw).eval()
    off = CascadeSR(tile_mode="off", **kw).eval()
    off.load_state_dict(on.state_dict())
    flow = RectifiedFlow()
    frames = torch.rand(4, 3, 72, 96)              # 第二级输入 144x192 > 128 → 分块
    style = torch.tensor([1])
    torch.manual_seed(42)                          # RectifiedFlow 内部 randn 用同一噪声
    hr_on = on(frames, flow, steps=2, style=style)
    torch.manual_seed(42)
    hr_off = off(frames, flow, steps=2, style=style)
    assert hr_on.shape == hr_off.shape == (4, 3, 288, 384)
    assert _psnr(hr_off, hr_on) >= 40.0
