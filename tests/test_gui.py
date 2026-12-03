"""tests/test_gui.py — GUI 组件级测试（离屏 Qt，不启动主窗口进程）。

MainWindow 会创建 mp.Manager 与 QSettings，这里只测可在离屏环境安全
构造的部分：主题 QSS、loss 画布（限频/抽稀）、图像预览等比缩放。
"""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

import gui as gui_mod  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_theme_uses_endfield_colors() -> None:
    qss = gui_mod.make_qss("whatever", "whatever")
    assert gui_mod.EN_YELLOW in qss
    assert gui_mod.EN_ORANGE in qss
    assert "QTabBar::tab:selected" in qss
    for name in ("EN_INK", "EN_PANEL", "EN_RAISED", "EN_LINE", "EN_TEXT", "EN_DIM"):
        assert getattr(gui_mod, name)


def test_loss_canvas_throttle_and_downsample(app) -> None:
    canvas = gui_mod.LossCanvas()
    for i in range(gui_mod.LossCanvas.MAX_POINTS * 2 + 10):
        canvas.add_point("llm", i, 1.0 / (i + 1))
    xs, _ = canvas.curves["llm"]
    assert len(xs) <= canvas.MAX_POINTS
    assert canvas._dirty
    canvas.maybe_draw()
    assert not canvas._dirty          # 重绘后清标记
    canvas.maybe_draw()               # 二次调用不应抛异常
    canvas.clear()
    assert canvas.curves == {}


def test_image_view_scales_on_resize(app, tmp_path) -> None:
    from utils import write_png
    arr = (np.random.rand(32, 64, 3) * 255).astype(np.uint8)
    p = write_png(tmp_path / "t.png", arr)
    view = gui_mod.ImageView()
    assert view.set_image(p)
    view.resize(160, 90)
    view.clear_image()
    assert view.pixmap().isNull() or view.pixmap() is None
    assert not view.set_image(tmp_path / "missing.png")


def test_crawl_worker_is_picklable() -> None:
    import pickle

    pickle.dumps(gui_mod._crawl_worker)      # Windows spawn 需要模块级可 pickle


def test_public_api_present() -> None:
    for name in ("MainWindow", "run_gui", "LossCanvas", "STLViewer", "ImageView",
                 "make_qss", "ENDFIELD_QSS"):
        assert hasattr(gui_mod, name)


def test_ui_font_resolves_cjk(app) -> None:
    """界面字体必须是本机存在且带中文字形的字体（否则整屏豆腐块）。"""
    from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics

    installed = {f.lower() for f in QFontDatabase.families()}
    if not any(n.lower() in installed for n in gui_mod.UI_FONT_STACK):
        pytest.skip("本机没有候选中文字体")
    fam = gui_mod.ui_font_family()
    assert fam and fam.lower() in installed
    assert QFontMetrics(QFont(fam)).inFont("中")
    assert f'font-family: "{fam}"' in gui_mod.make_qss()
    assert gui_mod.install_ui_font(app) == fam


def test_ui_strings_have_glyphs(app) -> None:
    """GUI 里的符号/图标必须能被界面字体渲染（emoji 会变豆腐块）。"""
    from pathlib import Path as _P

    from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics

    installed = {f.lower() for f in QFontDatabase.families()}
    if not any(n.lower() in installed for n in gui_mod.UI_FONT_STACK):
        pytest.skip("本机没有候选中文字体")
    font = QFont(gui_mod.ui_font_family())
    fm = QFontMetrics(font)
    src = _P(gui_mod.__file__).read_text(encoding="utf-8")
    checked = 0
    for ch in sorted({c for c in src if ord(c) > 0x2000}):
        if 0x4E00 <= ord(ch) <= 0x9FFF:        # 汉字
            continue
        if 0x3000 <= ord(ch) <= 0x303F or 0xFF00 <= ord(ch) <= 0xFFEF:   # 中文标点
            continue
        checked += 1
        assert fm.inFont(ch), f"字体缺字形：{ch!r} (U+{ord(ch):04X})"
    assert checked > 5


def test_main_window_builds_all_tabs(app, tmp_path, monkeypatch) -> None:
    """主窗口必须能离屏构造：漏改 API（如 QTextEdit 上没有的方法）会在此暴露。"""
    from PySide6.QtCore import QSettings

    # 把 QSettings 落到临时 INI，避免污染注册表里的用户配置
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path))

    win = gui_mod.MainWindow()
    try:
        assert win.tabs.count() == 6
        titles = [win.tabs.tabText(i) for i in range(win.tabs.count())]
        assert titles == ["剧本", "资产审阅", "训练监控", "生成与播放", "审阅中心", "系统"]
        assert win.shared["gui_attached"] is True          # A11 契约
        assert win.train_log.document().maximumBlockCount() == 5000
        for i in range(win.tabs.count()):                  # 每页都能渲染出图
            win.tabs.setCurrentIndex(i)
            app.processEvents()
            pix = win.grab()
            assert not pix.isNull() and pix.width() > 0
    finally:
        win.timer.stop()
        win.close()
        win.deleteLater()
        win.manager.shutdown()
        app.processEvents()


def test_stop_all_sets_abort_without_pause() -> None:
    """回归：停止按钮曾同时写 gen_pause，导致共享状态残留暂停标志。"""
    class _Stub:
        _review_pending = False
        _review_req_id = ""
        _proc_names = {"train": "train_proc", "gen": "gen_proc",
                       "crawl": "crawl_proc"}
        train_proc = gen_proc = crawl_proc = None
        _stop_proc = gui_mod.MainWindow._stop_proc
        _stop_all = gui_mod.MainWindow._stop_all

        def __init__(self, shared):
            self.shared = shared

        def _procs(self):
            return {}

    shared = {"train_stop": False, "gen_pause": False, "gen_abort": False,
              "crawl_stop": False, "gui_attached": True}
    stub = _Stub(shared)
    stub._stop_all()
    assert shared["gen_abort"] is True
    assert shared["gen_pause"] is False          # 停止不再双写 pause
    assert shared["train_stop"] is True and shared["crawl_stop"] is True


def test_pause_can_be_cleared_and_resume_wiring(tmp_path) -> None:
    """暂停只写 gen_pause；开始/恢复前会清掉暂停，且恢复能装配 resume_from。"""
    class _Edit:
        def text(self):
            return "proj"

    class _Script:
        def toPlainText(self):
            return "剧本"

    class _Cfg:
        def path(self, key):
            return tmp_path

    class _Stub:
        _pause_generation = gui_mod.MainWindow._pause_generation
        _clear_gen_flags = gui_mod.MainWindow._clear_gen_flags
        _resume_generation = gui_mod.MainWindow._resume_generation

        def __init__(self, shared):
            self.shared = shared
            self.cfg = _Cfg()
            self.project_edit = _Edit()
            self.script_edit = _Script()
            self.started = 0

        def _start_generation(self, text):
            self.started += 1

    shared = {"gen_pause": False, "gen_abort": False, "gen_resume_from": ""}
    stub = _Stub(shared)
    stub._pause_generation()
    assert shared["gen_pause"] is True
    stub._clear_gen_flags()
    assert shared["gen_pause"] is False and shared["gen_abort"] is False

    ckpt = tmp_path / "proj" / "checkpoints" / "latest.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("x", encoding="utf-8")
    stub._resume_generation()
    assert shared["gen_resume_from"].endswith("latest.ckpt")
    assert stub.started == 1
