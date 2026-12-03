"""tests/test_cfg.py — 配置校验与读写（E1–E4）。"""
from __future__ import annotations

import pytest
import yaml

from cfg import Cfg, ConfigError, cfg_summary, load_cfg, save_cfg


def test_load_default_project_cfg() -> None:
    cfg = load_cfg()
    assert cfg.gen["fps"] == 60
    assert cfg.gen["resolution"] == [7680, 4320]
    assert cfg.model["moe"]["n_experts"] == 8


@pytest.mark.parametrize("dotted,value", [
    ("gen.fps", 0),            # 低于下限
    ("gen.fps", 9999),         # 高于上限
    ("train.batch_size", 0),
    ("gen.style", "不存在的风格"),
])
def test_invalid_values_rejected(dotted: str, value) -> None:
    cfg = load_cfg()
    with pytest.raises(ConfigError):
        cfg.set(dotted, value)


def test_style_registry_matches_moe() -> None:
    """cfg 的 gen.style 白名单必须与 moe.STYLE_NAMES 一致（防两处漂移）。"""
    from cfg import _enum_values
    from moe import STYLE_NAMES

    assert list(_enum_values("gen.style")) == list(STYLE_NAMES)


def test_bad_style_rejected_and_not_written() -> None:
    cfg = load_cfg()
    before = cfg.gen["style"]
    with pytest.raises(ConfigError):
        cfg.set("gen.style", "没有这个风格")
    assert cfg.gen["style"] == before          # 失败不落脏值


def test_missing_path_key_message() -> None:
    cfg = Cfg({"data_dir": "./data"})
    assert cfg.path("data_dir").is_absolute()
    with pytest.raises(ConfigError) as e:
        cfg.path("nope_dir")
    assert "可用路径项" in str(e.value)


def test_bad_yaml_reports_line(tmp_path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("gen:\n  fps: [1,\n", encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_cfg(p)
    assert "第" in str(e.value) or "语法错误" in str(e.value)


def test_unknown_keys_warn_not_fail(tmp_path) -> None:
    p = tmp_path / "cfg.yaml"
    p.write_text("gen:\n  fps: 30\n  not_a_key: 1\n", encoding="utf-8")
    cfg = load_cfg(p)
    assert any("未知键" in w for w in cfg._warnings)
    assert cfg.gen["fps"] == 30


def test_save_roundtrip_only_diff(tmp_path) -> None:
    src = tmp_path / "cfg.yaml"
    src.write_text("gen:\n  fps: 30\n", encoding="utf-8")
    cfg = load_cfg(src)
    cfg.set("gen.style", "动漫")
    out = save_cfg(cfg, src)
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert data["gen"]["fps"] == 30
    assert data["gen"]["style"] == "动漫"
    assert "model" not in data          # 默认值不写入
    cfg2 = load_cfg(src)
    assert cfg2.gen["style"] == "动漫"
    assert "gen" in cfg_summary(cfg2)


def test_path_env_and_user_expansion(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NODUS_TEST_ROOT", str(tmp_path))
    cfg = Cfg({"data_dir": "$NODUS_TEST_ROOT/sub"})
    assert cfg.path("data_dir") == tmp_path / "sub"
    assert cfg.path("data_dir", create=True).is_dir()


@pytest.mark.parametrize("text,needle", [
    ("gen: null\n", "gen 应为键值映射"),
    ("gen:\n  open_domain: 1.0\n", "gen.open_domain 应为键值映射"),
    ("train:\n  batch_size: null\n", "train.batch_size"),
])
def test_section_structure_rejected(tmp_path, text: str, needle: str) -> None:
    """回归：`gen: null` 曾能通过校验，之后 cfg.gen["fps"] 直接 TypeError。"""
    p = tmp_path / "cfg.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_cfg(p)
    assert needle in str(e.value)


def test_null_section_rejected_even_when_not_strict(tmp_path) -> None:
    """结构错误必须始终拒绝，strict=False 也不能返回带 None 段的 Cfg。"""
    p = tmp_path / "cfg.yaml"
    p.write_text("gen: null\n", encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_cfg(p, strict=False)
    assert "gen" in str(e.value)


def test_color_defaults_cover_project_cfg(tmp_path) -> None:
    """回归：cfg.yaml 里的 model.color.in_max/sample_size 不在默认结构时会误报未知键。"""
    cfg = load_cfg()
    color = cfg.model["color"]
    assert color["in_max"] == 0.0        # 0 = 不封顶（原行为）
    assert color["sample_size"] == 256   # 默认 256：先把全局调色统计降到 256 再估 LUT
    assert not [w for w in cfg._warnings if "in_max" in w or "sample_size" in w]


def test_deterministic_default_on_and_overridable(tmp_path) -> None:
    """deterministic 顶层开关：默认 true，可显式关掉，类型错误要被拒绝。"""
    cfg = load_cfg()
    assert cfg["deterministic"] is True
    assert not [w for w in cfg._warnings if "deterministic" in w]

    p = tmp_path / "cfg.yaml"
    p.write_text("deterministic: false\n", encoding="utf-8")
    assert load_cfg(p)["deterministic"] is False

    p2 = tmp_path / "bad.yaml"
    p2.write_text('deterministic: "yes"\n', encoding="utf-8")   # 字符串不是 bool
    with pytest.raises(ConfigError) as e:
        load_cfg(p2)
    assert "deterministic" in str(e.value)


def test_sr_tile_and_stream_defaults_present() -> None:
    """8K 显存相关配置必须在默认结构里，否则项目 cfg.yaml 会被标成未知键。"""
    cfg = load_cfg()
    sr = cfg.model["sr"]
    assert sr["tile_mode"] == "auto"
    assert sr["tile_size"] == 256 and sr["tile_overlap"] == 64
    assert sr["tile_threshold"] == 4096
    assert cfg.gen["stream_window"] == "auto"
    assert not [w for w in cfg._warnings
                if "tile_" in w or "stream_window" in w]


def test_sr_tile_mode_and_overlap_validated(tmp_path) -> None:
    p = tmp_path / "cfg.yaml"
    p.write_text("model:\n  sr:\n    tile_mode: fast\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="tile_mode"):
        load_cfg(p)

    p2 = tmp_path / "cfg2.yaml"
    p2.write_text("model:\n  sr:\n    tile_overlap: 99999\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_cfg(p2)
