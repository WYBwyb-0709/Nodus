"""tests/test_utils.py — 工具层（IO / 优化器 / 旋转 / PNG / 视频编码）。"""
from __future__ import annotations

import subprocess

import numpy as np
import pytest
import torch

from utils import (EMA, Timer, apply_determinism, concat_mp4, count_parameters,
                   encode_frames_to_mp4, ffmpeg_bin, load_checkpoint, make_optimizer,
                   overlap_blend, read_json, rot6d_to_matrix, save_checkpoint,
                   set_seed, write_json, write_png)


def _ffmpeg_ok() -> bool:
    try:
        return subprocess.run([ffmpeg_bin(), "-version"], capture_output=True,
                              timeout=20).returncode == 0
    except Exception:
        return False


FFMPEG = _ffmpeg_ok()


def test_json_roundtrip(tmp_path) -> None:
    p = tmp_path / "a.json"
    write_json({"中文": [1, 2.5, None]}, p)
    assert read_json(p) == {"中文": [1, 2.5, None]}
    assert read_json(tmp_path / "missing.json") is None


def test_write_png_is_valid(tmp_path) -> None:
    arr = (np.random.rand(8, 6, 3) * 255).astype(np.uint8)
    out = write_png(tmp_path / "x.png", arr)
    head = out.read_bytes()[:8]
    assert head == b"\x89PNG\r\n\x1a\n"
    import imageio.v2 as imageio
    back = imageio.imread(out)
    assert back.shape[:2] == (8, 6) and np.array_equal(back[..., :3], arr)


def test_write_png_float_input(tmp_path) -> None:
    arr = np.zeros((4, 4, 3), dtype=np.float32) + 0.5
    out = write_png(tmp_path / "f.png", arr)
    assert out.stat().st_size > 50


def test_checkpoint_roundtrip(tmp_path) -> None:
    p = tmp_path / "ck.pth"
    save_checkpoint({"step": 3, "model": {"w": torch.zeros(2)}}, p)
    ck = load_checkpoint(p)
    assert ck["step"] == 3
    assert torch.equal(ck["model"]["w"], torch.zeros(2))
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pth")


def test_make_optimizer_and_ema() -> None:
    m = torch.nn.Linear(4, 4)
    opt = make_optimizer(m.parameters(), lr=1e-3)
    assert opt.param_groups[0]["lr"] == 1e-3
    ema = EMA(m, decay=0.5)
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)
    assert ema.state_dict()             # 可序列化（G7 断点续训需要）


def test_rot6d_matrix_roundtrip() -> None:
    from utils import matrix_to_rot6d
    R = rot6d_to_matrix(torch.tensor([[1.0, 0, 0, 0, 1.0, 0]]))
    assert R.shape == (1, 3, 3)
    back = matrix_to_rot6d(R)
    assert torch.allclose(R, rot6d_to_matrix(back), atol=1e-5)


def test_overlap_blend_endpoints() -> None:
    prev = torch.zeros(4, 2, 2)
    cur = torch.ones(4, 2, 2)
    out = overlap_blend(prev, cur, 2)
    assert out.shape == (4 + 4 - 2, 2, 2)         # 交叠 2 帧被融合
    assert float(out[0].mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(out[-1].mean()) == pytest.approx(1.0, abs=1e-6)
    mids = [float(out[i].mean()) for i in range(2, 4)]
    assert mids[0] < mids[1]                      # 交叠区单调过渡


def test_count_parameters_and_seed() -> None:
    set_seed(0)
    a = torch.randn(3)
    set_seed(0)
    assert torch.equal(a, torch.randn(3))
    assert count_parameters(torch.nn.Linear(3, 5)) == 3 * 5 + 5


def test_timer() -> None:
    with Timer() as t:
        sum(range(1000))
    assert t.elapsed() >= 0.0


@pytest.mark.skipif(not FFMPEG, reason="未安装 ffmpeg")
def test_encode_and_concat(tmp_path) -> None:
    frames = (np.full((48, 64, 3), i * 4 % 255, dtype=np.uint8) for i in range(6))
    part1 = tmp_path / "a.mp4"
    encode_frames_to_mp4(frames, part1, 6, (64, 48))
    assert part1.stat().st_size > 0
    part2 = tmp_path / "b.mp4"
    encode_frames_to_mp4((np.zeros((48, 64, 3), np.uint8) for _ in range(3)),
                         part2, 6, (64, 48))
    out = tmp_path / "all.mp4"
    concat_mp4([part1, part2], out)
    assert out.stat().st_size > part1.stat().st_size
    with pytest.raises(FileNotFoundError):
        concat_mp4([part1, tmp_path / "missing.mp4"], out)


@pytest.mark.skipif(not FFMPEG, reason="未安装 ffmpeg")
def test_encode_rejects_bad_frames(tmp_path) -> None:
    bad = (np.zeros((10, 10, 3), np.uint8) for _ in range(2))
    with pytest.raises(ValueError):
        encode_frames_to_mp4(bad, tmp_path / "bad.mp4", 6, (64, 48))


def test_apply_determinism_toggle() -> None:
    """deterministic 开关：开=强制确定性（warn_only），关=恢复旧行为。"""
    import os

    apply_determinism(True)
    assert torch.are_deterministic_algorithms_enabled() is True
    assert torch.is_deterministic_algorithms_warn_only_enabled() is True
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False

    apply_determinism(False)
    assert torch.are_deterministic_algorithms_enabled() is False
    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is False
    # 入口模块在 import torch 之前就把 cuBLAS 工作区固定了（CPU 环境无副作用）
    import gen  # noqa: F401
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
