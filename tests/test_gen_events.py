"""生成进程 → GUI 的事件契约测试。

回归：`Message.event(kind: Event, **payload)` 的第一个形参已经叫 kind，
资产事件里再传 `kind=kind`（资产类别）会直接 TypeError，生成流程在
资产阶段必崩。这里锁死 payload 结构，GUI 端 `p.get("kind")` 依赖它。
"""
from __future__ import annotations

import queue

import pytest


@pytest.fixture(scope="module")
def gen_mod():
    return pytest.importorskip("gen")


def test_asset_ready_event_payload(gen_mod) -> None:
    from ipc import Event

    class Dummy:
        logq = queue.Queue()

    d = Dummy()
    gen_mod.GenerationPipeline._emit_asset_ready(d, "characters", "角色1", "assets/char.stl")

    msg = d.logq.get_nowait()
    assert msg.kind == Event.ASSET_READY.value
    assert msg.payload == {"kind": "characters", "name": "角色1",
                           "path": "assets/char.stl"}


def test_asset_ready_event_is_json_friendly(gen_mod) -> None:
    """队列在 spawn 模式下要能 pickle；payload 保持纯 str。"""
    import pickle

    from ipc import Event

    class Dummy:
        logq = queue.Queue()

    d = Dummy()
    gen_mod.GenerationPipeline._emit_asset_ready(d, "props", "路灯", "p/light.stl")
    msg = d.logq.get_nowait()
    clone = pickle.loads(pickle.dumps(msg))
    assert clone.kind == Event.ASSET_READY.value and clone.payload["name"] == "路灯"


def _write_bin_stl(path, tris) -> None:
    import struct

    import numpy as np

    tris = np.asarray(tris, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<3f", 0.0, 0.0, 0.0))
            f.write(t.astype("<f4").tobytes())
            f.write(b"\0\0")


def test_sample_stl_points_returns_n_by_3(gen_mod, tmp_path) -> None:
    """回归：权重广播写错时 reshape 必崩（460992 → (392,3)）。"""
    import numpy as np

    tris = [[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[1, 1, 1], [2, 1, 1], [1, 2, 1]]]
    stl = tmp_path / "two_tris.stl"
    _write_bin_stl(stl, tris)

    pts = gen_mod.GenerationPipeline._sample_stl_points(stl, 1000)
    assert tuple(pts.shape) == (1000, 3)
    arr = pts.cpu().numpy()
    assert np.isfinite(arr).all()
    # 两个三角形分别位于 z=0 与 z=1 平面
    assert set(np.round(np.unique(arr[:, 2]), 4).tolist()) <= {0.0, 1.0}
    assert (arr[:, 0] >= -1e-6).all() and (arr[:, 0] <= 2 + 1e-6).all()


def test_sample_stl_points_empty_or_zero(gen_mod, tmp_path) -> None:
    stl = tmp_path / "empty.stl"
    _write_bin_stl(stl, [])
    assert tuple(gen_mod.GenerationPipeline._sample_stl_points(stl, 8).shape) == (8, 3)

    stl2 = tmp_path / "one.stl"
    _write_bin_stl(stl2, [[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
    assert tuple(gen_mod.GenerationPipeline._sample_stl_points(stl2, 0).shape) == (0, 3)
