"""tests/test_selfcheck_cli.py — 自检与命令行入口（F7、F2–F4）。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from cfg import load_cfg
from selfcheck import collect_checks, format_report


def test_collect_checks_shape() -> None:
    checks = collect_checks(load_cfg(), ROOT / "cfg.yaml")
    names = [c[0] for c in checks]
    for expected in ("解释器", "配置文件", "PyTorch", "ffmpeg", "依赖",
                     "分词器", "权重", "可写目录"):
        assert expected in names
    assert all(isinstance(ok, bool) and msg for _, ok, msg in checks)
    report = format_report(checks)
    assert "Nodus 自检" in report
    assert ("OK  " in report) or ("FAIL" in report)


def test_check_never_raises_on_broken_cfg(tmp_path) -> None:
    p = tmp_path / "cfg.yaml"
    p.write_text("gen:\n  fps: 1\n", encoding="utf-8")
    checks = collect_checks(load_cfg(p), p)
    names = [name for name, _, _ in checks]
    # 项数固定：解释器/配置文件/PyTorch/内存/ffmpeg/依赖/分词器/权重/可写目录
    assert len(checks) == 9
    assert "内存" in names


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "main.py"), *args],
                          capture_output=True, text=True, encoding="utf-8",
                          cwd=ROOT, timeout=600,
                          env={**__import__("os").environ,
                               "PYTHONIOENCODING": "utf-8"})


def test_version_cli() -> None:
    r = _run("--version")
    assert r.returncode == 0 and "v15" in (r.stdout + r.stderr)


def test_check_cli() -> None:
    r = _run("--check")
    out = r.stdout
    assert "Nodus 自检" in out
    # 退出码必须严格反映 FAIL 行（提醒 ⚠ 不算失败）
    assert r.returncode == (0 if "[FAIL]" not in out else 1)


def test_untrained_env_reports_warnings_not_failures(tmp_path) -> None:
    """新装环境没有分词器/权重：应是 ⚠ 提醒，而不是 FAIL。"""
    from selfcheck import check_tokenizer, check_weights

    cfg = load_cfg()
    cfg.set("data_dir", str(tmp_path / "data"))
    cfg.set("weights_dir", str(tmp_path / "weights"))
    for fn in (check_tokenizer, check_weights):
        msg = fn(cfg)                       # 不抛异常
        assert msg.startswith("⚠") and "尚未训练" in msg
    report = format_report([("分词器", True, check_tokenizer(cfg)),
                            ("权重", True, check_weights(cfg))])
    assert "FAIL" not in report and "2 项提醒" in report


def test_check_cli_broken_cfg_returns_2(tmp_path) -> None:
    p = tmp_path / "cfg.yaml"
    p.write_text("gen:\n  fps: 0\n", encoding="utf-8")   # 低于范围下限
    r = _run("--cfg", str(p), "--check")
    assert r.returncode == 2
    assert "配置错误" in (r.stdout + r.stderr)


def test_gen_requires_script(tmp_path) -> None:
    r = _run("--gen", "no_such_project_xyz")
    assert r.returncode != 0
    assert "剧本" in (r.stdout + r.stderr)


def test_script_must_exist(tmp_path) -> None:
    r = _run("--gen", "proj", "--script", str(tmp_path / "nope.txt"))
    assert r.returncode != 0
    assert "找不到剧本文件" in (r.stdout + r.stderr)


def test_help_lists_crawl() -> None:
    r = _run("--help")
    out = r.stdout + r.stderr
    assert "--crawl" in out and "--check" in out


def test_crawl_sources_listed_offline(monkeypatch) -> None:
    from crawl_sources import ALL_SOURCES

    assert {"bilibili", "youku", "tencent", "iqiyi"} <= set(ALL_SOURCES)
    assert {"bing", "baidu", "sogou"} <= set(ALL_SOURCES)


def test_crawl_report_missing_state(tmp_path) -> None:
    from crawl import crawl_report

    assert crawl_report(tmp_path) == {}
    (tmp_path / "report.json").write_text(json.dumps({"downloaded": 3}),
                                          encoding="utf-8")
    assert crawl_report(tmp_path)["downloaded"] == 3


def test_check_config_three_states(tmp_path) -> None:
    """回归：有告警时仍打印「校验通过」且不列问题。"""
    import copy

    from cfg import DEFAULTS, Cfg
    from selfcheck import check_config

    warn_cfg = tmp_path / "warn.yaml"
    warn_cfg.write_text("gen:\n  fps: 30\n  not_a_key: 1\n", encoding="utf-8")
    msg = check_config(load_cfg(warn_cfg), warn_cfg)
    assert msg.startswith("⚠") and "通过但有" in msg
    assert "not_a_key" in msg

    clean = tmp_path / "clean.yaml"
    clean.write_text("gen:\n  fps: 30\n", encoding="utf-8")
    assert "校验通过" in check_config(load_cfg(clean), clean)

    bad = Cfg(copy.deepcopy(DEFAULTS))
    bad["gen"]["fps"] = 0
    with pytest.raises(RuntimeError) as e:
        check_config(bad)
    assert "gen.fps" in str(e.value)


@pytest.mark.parametrize("path", ["gui.py", "main.py", "train.py", "gen.py"])
def test_modules_compile(path: str) -> None:
    import py_compile

    py_compile.compile(str(ROOT / path), doraise=True)
