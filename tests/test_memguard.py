"""tests/test_memguard.py — 内存管家（4GB 机器兜底）。

覆盖：探测容错、预算换算、分辨率封顶、压力回调、清缓存、install() 写回配置。
"""
from __future__ import annotations

import subprocess
import sys

import pytest

import memguard
from cfg import ConfigError, load_cfg


# ---------------------------------------------------------------- 基础工具

def test_format_bytes() -> None:
    assert memguard.format_bytes(0) == "0 B"
    assert memguard.format_bytes(1023) == "1023 B"
    assert memguard.format_bytes(1024) == "1 KB"
    assert memguard.format_bytes(memguard.GiB) == "1.0 GB"
    assert memguard.format_bytes(3 * memguard.GiB + 512 * memguard.MiB) == "3.5 GB"
    assert memguard.format_bytes(-5) == "0 B"          # 负数不崩


def test_system_memory_sane() -> None:
    st = memguard.system_memory()
    if not st.known:
        pytest.skip("本机无法读取内存（既无 psutil 也无系统接口）")
    assert st.total > 0
    assert 0 <= st.available <= st.total
    assert 0 <= st.percent <= 100
    assert st.used == st.total - st.available
    assert st.source in ("psutil", "win32", "procfs")


def test_import_does_not_pull_torch() -> None:
    """GUI 会导入本模块；内存管家不能因此把 torch 拉起来（省内存/启动时间）。"""
    code = "import sys, memguard; assert 'torch' not in sys.modules, 'imported torch'"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("aggressive", [False, True])
def test_release_caches_returns_dict(aggressive: bool) -> None:
    r = memguard.release_caches(aggressive=aggressive)
    assert set(r) == {"before", "after", "freed"}
    assert r["freed"] >= 0


def test_release_caches_collects_garbage_once(monkeypatch) -> None:
    calls: list[int] = []
    real = memguard.gc.collect
    monkeypatch.setattr(memguard.gc, "collect", lambda: (calls.append(1), real())[1])
    memguard.release_caches(aggressive=True)
    assert calls == [1]


def test_tune_runtime_never_raises() -> None:
    out = memguard.tune_runtime(max_threads=2)
    assert set(out) == {"threads", "interop"}
    assert out["threads"] >= 0


# ---------------------------------------------------------------- 预算换算

def test_budget_unknown_memory_changes_nothing() -> None:
    b = memguard.compute_budget(0, 0, cfg_workers=8, cfg_batch=16)
    assert b.workers == 8 and b.batch_size == 16
    assert b.level == "ok" and b.max_tier == "8K"
    assert b.notes and "不介入" in b.notes[0]


def test_budget_caps_workers_and_batch_on_4gb() -> None:
    total = 4 * memguard.GiB
    b = memguard.compute_budget(total, int(total * 0.6), cfg_workers=8, cfg_batch=16,
                               max_workers=4)
    assert b.workers <= 4                     # max_workers 硬上限
    assert b.workers < 8                      # 被可用内存压下来
    assert 1 <= b.batch_size <= 16
    assert b.max_tier in ("1080p", "2K", "4K", "8K", "16K")
    assert b.max_pixels >= memguard._MIN_RENDER_PIXELS


def test_budget_tight_limit_forces_single_sample() -> None:
    total = 4 * memguard.GiB
    b = memguard.compute_budget(total, 700 * memguard.MiB, cfg_workers=8, cfg_batch=16,
                               mem_limit_gb=1.0, max_workers=4)
    assert b.limit == memguard.GiB          # 显式上限优先于物理内存
    assert b.workers == 0
    assert b.batch_size == 1
    assert b.level in ("tight", "critical")


def test_budget_critical_level_on_low_available() -> None:
    total = 4 * memguard.GiB
    b = memguard.compute_budget(total, 100 * memguard.MiB)
    assert b.level == "critical"
    assert any("极低" in n for n in b.notes)
    assert b.describe()                      # 描述文本可生成


def test_suggest_max_tier_scales_with_memory() -> None:
    tiers = [memguard.suggest_max_tier(n * memguard.GiB)
             for n in (1, 4, 8, 32)]
    assert tiers == sorted(tiers, key=lambda t: ["1080p", "2K", "4K", "8K", "16K"].index(t))
    assert memguard.suggest_max_tier(1 * memguard.GiB) == "1080p"
    assert memguard.suggest_max_tier(64 * memguard.GiB) == "16K"


# ---------------------------------------------------------------- 分辨率

def test_cap_resolution_keeps_aspect_and_even() -> None:
    w, h = memguard.cap_resolution(7680, 4320, 230_400)
    assert (w, h) == (640, 360)              # 16:9 缩到 360p 兜底
    assert w % 2 == 0 and h % 2 == 0
    assert abs((w / h) - (7680 / 4320)) < 0.02


def test_cap_resolution_never_upscales() -> None:
    assert memguard.cap_resolution(1280, 720, 10 ** 9) == (1280, 720)
    assert memguard.cap_resolution(0, 0, 100) == (0, 0)      # 脏输入原样返回


# ---------------------------------------------------------------- 巡检

class _FakeStatus:
    """替身：只要能回答 known/total/available/describe 就够了。"""

    def __init__(self, total: int, available: int):
        self.total = total
        self.available = available
        self.used = total - available
        self.process_rss = 0
        self.percent = 100.0 * self.used / max(1, total)
        self.source = "fake"

    known = property(lambda self: self.total > 0)

    def describe(self) -> str:
        return f"fake total={self.total} avail={self.available}"

    def as_dict(self) -> dict:
        return {"total": self.total, "available": self.available}


def test_guard_fires_once_per_pressure_episode(monkeypatch) -> None:
    total = 4 * memguard.GiB
    state = {"status": _FakeStatus(total, 200 * memguard.MiB)}
    monkeypatch.setattr(memguard, "system_memory", lambda: state["status"])

    seen: list[str] = []
    guard = memguard.MemoryGuard(interval=0.01, on_pressure=lambda s: seen.append("p"),
                                 on_recover=lambda s: seen.append("r"))
    guard.check_once()
    guard.check_once()                       # 仍在压力中：不再重复回调
    assert seen == ["p"]
    assert guard.pressure_events == 1

    state["status"] = _FakeStatus(total, int(total * 0.5))
    guard.check_once()                       # 恢复 -> 重新武装
    assert seen == ["p", "r"]
    state["status"] = _FakeStatus(total, 100 * memguard.MiB)
    guard.check_once()
    assert seen == ["p", "r", "p"]


def test_guard_survives_callback_exception(monkeypatch) -> None:
    monkeypatch.setattr(memguard, "system_memory",
                        lambda: _FakeStatus(4 * memguard.GiB, 10 * memguard.MiB))

    def boom(_s):
        raise RuntimeError("回调里炸了也不能影响训练")

    guard = memguard.MemoryGuard(interval=0.01, on_pressure=boom)
    guard.check_once()                       # 不应抛出
    assert guard.pressure_events == 1


def test_guard_unknown_memory_does_nothing(monkeypatch) -> None:
    monkeypatch.setattr(memguard, "system_memory", lambda: _FakeStatus(0, 0))
    guard = memguard.MemoryGuard(interval=0.01, on_pressure=lambda s: pytest.fail("不该触发"))
    guard.check_once()
    assert guard.pressure_events == 0


# ---------------------------------------------------------------- install()

def _cfg_with_memory_settings(tmp_path, monkeypatch, **system):
    """造一份低内存的假环境 + 一份写了 system/train/gen 的配置。"""
    monkeypatch.setattr(memguard, "system_memory",
                        lambda: _FakeStatus(3 * memguard.GiB,
                                            int(1.2 * memguard.GiB)))
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "train:\n  num_workers: 8\n  batch_size: 16\n"
        "gen:\n  adaptive_resolution: false\n  resolution: [7680, 4320]\n"
        "  max_tier: 8K\n", encoding="utf-8")
    cfg = load_cfg(str(cfg_file))
    for k, v in system.items():
        cfg.set(f"system.{k}", v)
    return cfg


def test_install_clamps_cfg_and_reports(tmp_path, monkeypatch) -> None:
    cfg = _cfg_with_memory_settings(tmp_path, monkeypatch, max_workers=3)
    shared: dict = {}
    logs: list[str] = []
    b = memguard.install(cfg, log=logs.append, shared=shared, start_guard=False)

    assert cfg.train["num_workers"] == b.workers <= 3
    assert cfg.train["batch_size"] == b.batch_size >= 1
    # 固定分辨率模式：8K 被压到预算允许的单帧像素数
    w, h = cfg.gen["resolution"]
    assert w * h <= b.max_pixels
    assert cfg.gen["max_tier"] == b.max_tier
    assert shared["mem_budget"]["level"] == b.level
    assert "mem_pressure" in shared
    assert any("[mem]" in line for line in logs)
    memguard.stop_guard()


def test_install_respects_auto_downscale_off(tmp_path, monkeypatch) -> None:
    cfg = _cfg_with_memory_settings(tmp_path, monkeypatch, auto_downscale=False)
    before = dict(cfg.train.to_dict())
    memguard.install(cfg, start_guard=False)
    assert cfg.train["num_workers"] == before["num_workers"]
    assert cfg.train["batch_size"] == before["batch_size"]
    assert cfg.gen["resolution"] == [7680, 4320]
    assert cfg.gen["max_tier"] == "8K"
    memguard.stop_guard()


def test_install_unknown_memory_is_noop(monkeypatch) -> None:
    monkeypatch.setattr(memguard, "system_memory", lambda: _FakeStatus(0, 0))
    cfg = load_cfg()
    before = dict(cfg.train.to_dict())
    b = memguard.install(cfg, start_guard=False)
    assert not b.total
    assert cfg.train["num_workers"] == before["num_workers"]
    memguard.stop_guard()


def test_system_section_defaults_validate() -> None:
    """cfg 里新增的 system 段必须能通过校验，并且 bool 键不可填数字。"""
    cfg = load_cfg()
    assert cfg.get("system", {})["max_workers"] >= 0
    with pytest.raises(ConfigError):
        cfg.set("system.max_workers", -1)
    with pytest.raises(ConfigError):
        cfg.set("system.reserve_ratio", 2.0)
    cfg.set("system.guard", False)           # bool 键接受布尔值
    assert cfg.get("system", {})["guard"] is False
