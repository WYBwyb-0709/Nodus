"""gui.py — PySide6 图形界面（主进程）。

六个选项卡：剧本、资产审阅、训练监控、生成与播放、审阅中心、系统。
- 《明日方舟：终末地》工业机能风主题：黄/黑/白警戒配色、棱角化控件、
  HUD 式粗边框与警示条纹（磁带盒未来主义）。
- v15 审阅中心：预选要确认的生成环节；环节到达时**非阻塞**提示
  （自动切页 + 状态栏 + 页签高亮），由用户裁决（通过 / 打回 / 编辑）。
- 内置 STL 预览器（pyvistaqt，缺失时降级）、视频播放器、loss 曲线。
- 训练/生成/爬取在独立子进程运行，通过 Queue 通信，GUI 不阻塞；
  关闭窗口时先设置停止标志、再 join、最后 terminate/kill（A10）。

对应技术文档 §3（v15 视觉与交互重设计）。
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QSpinBox, QSplitter, QTabWidget, QTextEdit,
    QVBoxLayout, QWidget,
)

import ipc
import memguard
from cfg import ConfigError, cfg_summary, load_cfg, save_cfg
from gates import REVIEW_STAGES, ReviewGate
from ipc import Event, Message, make_shared_state, push_feedback

# ---------------------------------------------------------------- 终末地工业风主题
# 配色取自终末地视觉体系：警戒黄（#FFD400）+ 工业黑（#1B1B1E）+ 面板灰白
EN_INK    = "#141416"   # 最深底色（窗口）
EN_PANEL  = "#1E1E22"   # 面板底
EN_RAISED = "#2A2A30"   # 控件底
EN_LINE   = "#3A3A40"   # 分隔线
EN_YELLOW = "#FFD400"   # 警戒黄主 accent
EN_ORANGE = "#FF6A00"   # 警示橙（危险/打回）
EN_RED    = "#FF3B30"   # 危险红（内存吃紧等硬告警）
EN_TEXT   = "#F2F2EE"   # 主文字（微暖白）
EN_DIM    = "#9A9A92"   # 次要文字

ENDFIELD_QSS = f"""
__UI_FONT_RULE__
QWidget {{ background: {EN_INK}; color: {EN_TEXT}; font-size: 14px; }}
QMainWindow, QDialog {{ background: {EN_INK}; }}

/* ---- 选项卡：棱角 HUD 页签，选中为警戒黄块 + 黑字 ---- */
QTabWidget::pane {{ border: 2px solid {EN_LINE}; background: {EN_PANEL}; }}
QTabBar::tab {{
    background: {EN_PANEL}; color: {EN_DIM}; padding: 9px 22px;
    border: 1px solid {EN_LINE}; border-bottom: none; margin-right: 2px;
    font-weight: bold; letter-spacing: 2px;
}}
QTabBar::tab:selected {{
    background: {EN_YELLOW}; color: #111; border-color: {EN_YELLOW};
}}
QTabBar::tab:hover:!selected {{ color: {EN_TEXT}; border-color: {EN_YELLOW}; }}

/* ---- 按钮：直角工业按键，主按钮黄底黑字 ---- */
QPushButton {{
    background: {EN_RAISED}; color: {EN_TEXT};
    border: 2px solid {EN_LINE}; border-left: 4px solid {EN_YELLOW};
    border-radius: 0px; padding: 7px 16px; font-weight: bold;
}}
QPushButton:hover {{ border-color: {EN_YELLOW}; background: #33333A; }}
QPushButton:pressed {{ background: {EN_YELLOW}; color: #111; }}
QPushButton:disabled {{ color: {EN_DIM}; border-left-color: {EN_LINE}; }}

/* ---- 输入/列表：深色面板 + 细黄焦点框 ---- */
QTextEdit, QLineEdit, QListWidget, QSpinBox, QComboBox, QDoubleSpinBox {{
    background: {EN_PANEL}; color: {EN_TEXT};
    border: 1px solid {EN_LINE}; border-radius: 0px; padding: 5px;
    selection-background-color: {EN_YELLOW}; selection-color: #111;
}}
QTextEdit:focus, QLineEdit:focus, QListWidget:focus, QSpinBox:focus,
QComboBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {EN_YELLOW}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{
    background: {EN_RAISED}; border: 1px solid {EN_YELLOW};
    selection-background-color: {EN_YELLOW}; selection-color: #111;
}}

/* ---- 分组框：HUD 铭牌式标题 ---- */
QGroupBox {{
    border: 2px solid {EN_LINE}; margin-top: 14px; padding-top: 10px;
    background: {EN_PANEL};
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 10px; top: 2px;
    background: {EN_YELLOW}; color: #111; padding: 2px 10px;
    font-weight: bold; letter-spacing: 2px;
}}

/* ---- 进度条：警示条纹风格 ---- */
QProgressBar {{
    background: {EN_PANEL}; border: 2px solid {EN_LINE};
    border-radius: 0px; text-align: center; color: {EN_TEXT}; height: 18px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {EN_YELLOW}, stop:1 {EN_ORANGE});
}}

/* ---- 滚动条与分隔 ---- */
QScrollBar:vertical {{ background: {EN_PANEL}; width: 12px; border: none; }}
QScrollBar::handle:vertical {{ background: {EN_LINE}; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {EN_YELLOW}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QSplitter::handle {{ background: {EN_LINE}; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border: 2px solid {EN_LINE};
    background: {EN_PANEL}; border-radius: 0px;
}}
QCheckBox::indicator:checked {{ background: {EN_YELLOW}; border-color: {EN_YELLOW}; }}
QToolTip {{ background: {EN_RAISED}; color: {EN_TEXT}; border: 1px solid {EN_YELLOW}; }}
QStatusBar {{ background: {EN_PANEL}; color: {EN_DIM}; border-top: 1px solid {EN_LINE}; }}
"""


def _luminance(hex_color: str) -> float:
    c = QColor(hex_color)
    return 0.299 * c.redF() + 0.587 * c.greenF() + 0.114 * c.blueF()


# 中文字体候选：QSS 的 font-family **不支持**逗号回退列表（写了也只会取到一个
# 名字，取不到就整条失效 -> 全界面变成"豆腐块"）。必须在运行时用
# QFontDatabase 选中本机真实存在的字体，再写进样式表。
UI_FONT_STACK = ("Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC",
                 "Source Han Sans SC", "PingFang SC", "Hiragino Sans GB",
                 "WenQuanYi Micro Hei", "SimHei")
_UI_FONT: str = ""


def ui_font_family() -> str:
    """返回本机可用的中文界面字体名；找不到时返回空串（交给 Qt 默认字体）。"""
    global _UI_FONT
    if _UI_FONT:
        return _UI_FONT
    if QApplication.instance() is None:      # 无 GUI 应用实例时不要碰字体库
        return ""
    try:
        from PySide6.QtGui import QFontDatabase
        fams = {f.lower() for f in QFontDatabase.families()}
    except Exception:
        return ""
    for name in UI_FONT_STACK:
        if name.lower() in fams:
            _UI_FONT = name
            return _UI_FONT
    return ""


def make_qss(main: str = "", accent: str = "") -> str:
    """v15：固定终末地工业风主题（参数保留仅为向后兼容，不再使用）。"""
    fam = ui_font_family()
    rule = f'* {{ font-family: "{fam}"; }}' if fam else ""
    return ENDFIELD_QSS.replace("__UI_FONT_RULE__", rule)


# ---------------------------------------------------------------- 训练监控画布

class LossCanvas(QWidget):
    """loss 曲线：自动降采样 + 限频重绘（旧实现每个点都全量重画）。

    F6：曲线点数无上限时，长训练会把 GUI 拖死（每来一个点就 clear+plot
    全部历史）；这里限制单条曲线点数（超出后按步长抽稀）并把重绘限频。
    """

    MAX_POINTS = 4000
    MIN_REDRAW_S = 0.3

    def __init__(self, parent=None):
        super().__init__(parent)
        self.curves: dict[str, tuple[list, list]] = {}
        self._dirty = False
        self._last_draw = 0.0
        layout = QVBoxLayout(self)
        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            self.fig = Figure(figsize=(5, 3))
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.ax = self.fig.add_subplot(111)
            self._theme_figure()          # 深色工业风：别用 matplotlib 默认白底
            layout.addWidget(self.canvas)
            self._ok = True
        except Exception as e:  # matplotlib 缺失/失败时降级为提示，不再整体崩溃
            self.fig = self.canvas = self.ax = None
            layout.addWidget(QLabel(f"未安装 matplotlib，无法绘制 loss 曲线。\n{e}"))
            self._ok = False

    def add_point(self, model: str, step: int, loss: float) -> None:
        xs, ys = self.curves.setdefault(model, ([], []))
        xs.append(step)
        ys.append(loss)
        if len(xs) > self.MAX_POINTS:  # 抽稀：保留偶数位点，曲线形状不变
            del xs[1::2]
            del ys[1::2]
        self._dirty = True

    def _theme_figure(self) -> None:
        """把 matplotlib 画布并入终末地深色主题（默认白底与暗色 UI 冲突）。"""
        self.fig.patch.set_facecolor(EN_PANEL)
        self.canvas.setStyleSheet(f"background: {EN_PANEL};")
        self._style_axes()

    def _style_axes(self) -> None:
        ax = self.ax
        ax.set_facecolor(EN_PANEL)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(EN_LINE)
        ax.tick_params(colors=EN_DIM, labelsize=8)
        ax.xaxis.label.set_color(EN_DIM)
        ax.yaxis.label.set_color(EN_DIM)
        ax.title.set_color(EN_TEXT)
        ax.grid(True, color=EN_LINE, alpha=0.4, linewidth=0.6)

    def clear(self) -> None:
        self.curves.clear()
        self._dirty = True

    def maybe_draw(self) -> None:
        """由 GUI 轮询调用；最多每 MIN_REDRAW_S 秒重绘一次。"""
        if not self._ok or not self._dirty:
            return
        now = time.monotonic()
        if now - self._last_draw < self.MIN_REDRAW_S:
            return
        self._last_draw = now
        self._dirty = False
        try:
            self.ax.clear()
            for name, (x, y) in self.curves.items():
                self.ax.plot(x, y, label=name, linewidth=1.4)
            self.ax.set_xlabel("step")
            self.ax.set_ylabel("loss")
            leg = self.ax.legend(loc="upper right", fontsize=8)
            if leg is not None:                 # 图例也要深色（否则白底黑字）
                leg.get_frame().set_facecolor(EN_RAISED)
                leg.get_frame().set_edgecolor(EN_LINE)
                for txt in leg.get_texts():
                    txt.set_color(EN_TEXT)
            self._style_axes()                  # clear() 会重置样式，重画后再套用
            self.canvas.draw_idle()
        except Exception:
            self._ok = False


# ---------------------------------------------------------------- 图像预览

class ImageView(QLabel):
    """等比缩放预览（窗口尺寸变化时重新缩放，而不是一次性缩到旧尺寸）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(240)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(f"border: 1px dashed {EN_LINE};")
        self._pix: QPixmap | None = None

    def set_image(self, path: str | Path) -> bool:
        pix = QPixmap(str(path))
        if pix.isNull():
            return False
        self._pix = pix
        self._rescale()
        return True

    def clear_image(self) -> None:
        self._pix = None
        self.clear()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt 命名)
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio,
                                            Qt.SmoothTransformation))


# ---------------------------------------------------------------- STL 预览

class STLViewer(QWidget):
    """pyvistaqt 嵌入预览；缺失依赖时降级为提示。

    未加载时显示 Qt 文字占位页（VTK 内置字体只有 ASCII，中文会丢字，
    所以在 3D 视图里 add_text 中文并不可行）；加载成功后再切到 VTK 页。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._hint = QLabel("未加载资产 / NO ASSET\n训练完成后在此预览 STL")
        self._hint.setAlignment(Qt.AlignCenter)
        self._hint.setStyleSheet(
            f"color: {EN_DIM}; border: 1px dashed {EN_LINE}; padding: 24px;")
        try:
            from PySide6.QtWidgets import QStackedLayout
            from pyvistaqt import QtInteractor
            self.plotter = QtInteractor(self)
            self.plotter.set_background(EN_PANEL)     # 别用 VTK 默认白底
            self._stack = QStackedLayout()
            self._stack.setContentsMargins(0, 0, 0, 0)
            self._stack.addWidget(self._hint)         # 0：占位提示
            self._stack.addWidget(self.plotter)       # 1：3D 视图
            self._stack.setCurrentIndex(0)
            box = QWidget()
            box.setLayout(self._stack)
            layout.addWidget(box, 1)
            self._ok = True
        except Exception:
            self.plotter = None
            self._stack = None
            self._hint.setText("未安装 pyvistaqt，无法预览 STL。\n"
                               "pip install pyvista pyvistaqt 后重启。")
            layout.addWidget(self._hint, 1)
            self._ok = False

    def load_stl(self, path: str) -> None:
        if not self._ok:
            return
        import pyvista as pv
        try:
            mesh = pv.read(path)
        except Exception as e:
            self._hint.setText(f"无法读取 {path}：{e}")
            if self._stack is not None:
                self._stack.setCurrentIndex(0)
            return
        self.plotter.clear()
        self.plotter.set_background(EN_PANEL)
        self.plotter.add_mesh(mesh, color="#C8C8C0", show_edges=False)
        self.plotter.reset_camera()
        self.plotter.render()
        if self._stack is not None:
            self._stack.setCurrentIndex(1)


# ---------------------------------------------------------------- 子进程工作函数
# 必须是模块级函数（Windows 下 spawn 需要可 pickle）。

def _crawl_worker(cfg_path: str | None, keywords: list[str], sources: list[str] | None,
                  assets: bool, limit: int, logq, shared) -> None:
    """在子进程里跑爬虫（I 类：多来源搜索 + 去重 + 配额 + 增量）。"""
    def log(text: str) -> None:
        logging.getLogger("crawl").info(text)
        logq.put(Message.event(Event.LOG, text=f"[crawl] {text}"))

    def should_stop() -> bool:
        try:
            return bool(shared.get("crawl_stop", False))
        except Exception:
            return False

    try:
        from utils import setup_logging
        cfg = load_cfg(cfg_path)
        setup_logging("crawl", cfg.path("logs_dir", create=True))
        crawl_cfg = dict(cfg.train.to_dict().get("crawl") or {})
        out = cfg.path("data_dir", create=True) / ("assets" if assets else "raw")
        if assets:
            from crawl import crawl_assets
            paths = crawl_assets(keywords, out, sources=sources, limit=limit,
                                 log=log, should_stop=should_stop, crawl_cfg=crawl_cfg)
        else:
            from crawl import search_and_download
            paths = search_and_download(
                keywords, limit, out,
                min_duration=int(crawl_cfg.get("min_duration", 30) or 0),
                min_height=int(crawl_cfg.get("min_height", 1080) or 0),
                min_likes=int(crawl_cfg.get("min_likes", 0) or 0),
                log=log, should_stop=should_stop, crawl_cfg=crawl_cfg)
        logq.put(Message.event(Event.LOG,
                               text=f"[crawl] 结束：新增 {len(paths)} 个文件 -> {out}"))
    except Exception as e:
        logq.put(Message.event(
            Event.ERROR,
            text=f"[crawl] 失败：{type(e).__name__}: {e}\n{traceback.format_exc()}"))
    finally:
        try:
            shared["crawl_running"] = False
        except Exception:
            pass


# ---------------------------------------------------------------- 主窗口

class MainWindow(QMainWindow):
    def __init__(self, cfg_path: str | None = None):
        super().__init__()
        self.cfg_path = cfg_path
        self.cfg = load_cfg(cfg_path)
        self.setWindowTitle("Nodus——filmaker · 全自研 AI 电影生成系统")
        self.resize(1280, 880)

        self.settings = QSettings("Nodus", "FilmakerGUI")

        self.manager = mp.Manager()
        self.shared = make_shared_state(self.manager)
        # A11：声明有 GUI 接管审阅，无 GUI 时 GateKeeper 才会启用兜底超时。
        self.shared["gui_attached"] = True
        self.shared["crawl_running"] = False
        self.shared["crawl_stop"] = False
        self.logq = self.manager.Queue()
        self.train_proc: mp.Process | None = None
        self.gen_proc: mp.Process | None = None
        self.crawl_proc: mp.Process | None = None
        self._proc_names = {"train": "train_proc", "gen": "gen_proc",
                            "crawl": "crawl_proc"}

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_script_tab(), "剧本")
        self.tabs.addTab(self._build_asset_tab(), "资产审阅")
        self.tabs.addTab(self._build_train_tab(), "训练监控")
        self.tabs.addTab(self._build_gen_tab(), "生成与播放")
        self.review_tab = self._build_review_tab()
        self.tabs.addTab(self.review_tab, "审阅中心")
        self.tabs.addTab(self._build_system_tab(), "系统")
        self.setCentralWidget(self.tabs)
        self._apply_theme()

        self.statusBar().showMessage(f"就绪 · {sys.executable}")
        try:  # H9：GUI 侧日志也落盘（子进程崩溃后只剩文件可查）
            from logutil import log_file, setup_logging
            setup_logging("gui", self.cfg.path("logs_dir", create=True))
            self._gui_log = log_file("gui")
        except Exception:
            self._gui_log = None
        if self._gui_log:
            self.train_log.append(f"[gui] 日志文件：{self._gui_log}")
        for w in self.cfg._warnings:  # 配置未知键等提醒（E1）
            self.train_log.append(f"[cfg] {w}")

        self._restore_state()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_queues)
        self.timer.start(100)

        # 内存读数：5 秒一次（system_memory 是一次系统调用，开销可忽略）
        self.mem_timer = QTimer(self)
        self.mem_timer.timeout.connect(self._refresh_memory)
        self.mem_timer.start(5000)
        self._refresh_memory()

    # ---------------------------------------------------------- 主题

    def _apply_theme(self, *_args) -> None:
        self.setStyleSheet(make_qss())

    # ---------------------------------------------------------- 剧本页

    def _build_script_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        header = QLabel("▍剧本工坊  //  SCRIPT WORKSHOP")
        header.setStyleSheet(
            f"color: {EN_YELLOW}; font-weight: bold; letter-spacing: 3px; padding: 4px;")
        layout.addWidget(header)

        btn_row = QHBoxLayout()
        up_btn = QPushButton("上传剧本 (.txt/.docx/.md)")
        up_btn.clicked.connect(self._upload_script)
        gen_btn = QPushButton("AI 生成剧本")
        gen_btn.clicked.connect(self._ai_generate_script)
        opt_btn = QPushButton("提交优化")
        opt_btn.clicked.connect(self._optimize_script)
        for b in (up_btn, gen_btn, opt_btn):
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        split = QSplitter()
        self.script_edit = QTextEdit()
        self.script_edit.setPlaceholderText("原始剧本…")
        self.json_view = QTextEdit()
        self.json_view.setReadOnly(True)
        self.json_view.setPlaceholderText("优化后的 JSON 剧本…")
        split.addWidget(self.script_edit)
        split.addWidget(self.json_view)
        layout.addWidget(split, 1)

        fb_row = QHBoxLayout()
        self.feedback_edit = QLineEdit()
        self.feedback_edit.setPlaceholderText("修改意见（输入“确认”结束迭代）")
        fb_btn = QPushButton("提交反馈")
        fb_btn.clicked.connect(lambda: push_feedback(self.shared,
                                                     self.feedback_edit.text()))
        fb_row.addWidget(self.feedback_edit, 1)
        fb_row.addWidget(fb_btn)
        layout.addLayout(fb_row)
        return w

    def _upload_script(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择剧本", "", "剧本 (*.txt *.md *.docx)")
        if not path:
            return
        p = Path(path)
        try:
            if p.suffix.lower() == ".docx":
                try:
                    import docx  # type: ignore
                except ImportError:
                    QMessageBox.warning(self, "缺少依赖", "读取 .docx 需要 python-docx")
                    return
                text = "\n".join(par.text for par in docx.Document(str(p)).paragraphs)
            else:
                text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError as e:
            QMessageBox.critical(self, "读取失败", f"{p}\n{e}")
            return
        self.script_edit.setPlainText(text)

    def _ai_generate_script(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("AI 生成剧本")
        form = QFormLayout(dlg)
        topic = QLineEdit()
        n_chars = QSpinBox()
        n_chars.setRange(1, 12)
        n_chars.setValue(3)
        style = QLineEdit("现实主义")
        form.addRow("主题", topic)
        form.addRow("角色数量", n_chars)
        form.addRow("风格", style)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec() != QDialog.Accepted:
            return
        prompt = (f"主题：{topic.text()}；角色数：{n_chars.value()}；风格：{style.text()}\n"
                  f"请生成电影剧本：")
        self._llm_generate(prompt)

    def _llm_generate(self, prompt: str) -> None:
        try:
            import torch
            from llm import GPT, GPTConfig
            from tokenizer import BPETokenizer
            from utils import get_device, load_checkpoint
            device = get_device()
            tok_path = self.cfg.path("data_dir") / "datasets" / "bpe.json"
            if not tok_path.exists():
                QMessageBox.warning(self, "未训练", "请先运行训练（分词器不存在）")
                return
            tokenizer = BPETokenizer.load(tok_path)
            mcfg = dict(self.cfg.model["llm"])
            mcfg["vocab_size"] = max(mcfg["vocab_size"], tokenizer.real_vocab_size)
            mcfg["moe_kw"] = dict(self.cfg.model["moe"])
            model = GPT(GPTConfig(**mcfg)).to(device)
            ck = load_checkpoint(self.cfg.path("weights_dir") / "llm.pth")
            model.load_state_dict(ck["model"], strict=False)
            from moe import style_id
            style = torch.tensor([style_id(self.shared.get("style", "写实"))],
                                 device=device)
            ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], device=device)
            out = model.generate(ids, 1024, eos_id=tokenizer.eos_id, style=style)
            self.script_edit.setPlainText(tokenizer.decode(out[0].tolist()))
        except FileNotFoundError:
            QMessageBox.warning(self, "未训练", "请先训练 LLM（weights/llm.pth 不存在）")
        except Exception as e:
            QMessageBox.critical(self, "生成失败", f"{type(e).__name__}: {e}")

    def _optimize_script(self) -> None:
        text = self.script_edit.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "提示", "请先输入或生成剧本")
            return
        self._start_generation(text)  # 生成进程负责剧本优化并回传 JSON

    # ---------------------------------------------------------- 资产页

    def _build_asset_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        split = QSplitter()
        self.asset_list = QListWidget()
        self.asset_list.currentRowChanged.connect(self._on_asset_selected)
        self.viewer = STLViewer()
        split.addWidget(self.asset_list)
        split.addWidget(self.viewer)
        split.setSizes([280, 1000])
        layout.addWidget(split, 1)
        fb_row = QHBoxLayout()
        self.asset_feedback = QLineEdit()
        self.asset_feedback.setPlaceholderText("修改意见，如“左臂过细”（输入“确认”通过）")
        regen = QPushButton("提交 / 重新生成")
        regen.clicked.connect(lambda: push_feedback(self.shared,
                                                    self.asset_feedback.text()))
        fb_row.addWidget(self.asset_feedback, 1)
        fb_row.addWidget(regen)
        layout.addLayout(fb_row)
        self._asset_paths: list[str] = []
        return w

    def _on_asset_selected(self, row: int) -> None:
        if 0 <= row < len(self._asset_paths):
            self.viewer.load_stl(self._asset_paths[row])

    # ---------------------------------------------------------- 训练页

    def _build_train_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        row = QHBoxLayout()
        start = QPushButton("开始训练")
        stop = QPushButton("停止训练")
        self.train_status = QLabel("空闲")
        start.clicked.connect(self._start_training)
        stop.clicked.connect(self._request_stop_training)
        row.addWidget(start)
        row.addWidget(stop)
        row.addWidget(self.train_status, 1)
        layout.addLayout(row)
        self.loss_canvas = LossCanvas()
        layout.addWidget(self.loss_canvas, 1)
        self.train_log = QTextEdit()
        self.train_log.setReadOnly(True)
        # QTextEdit 没有 setMaximumBlockCount（那是 QPlainTextEdit 的 API），
        # 必须经由 document 设置，避免日志行无限增长（F6）。
        self.train_log.document().setMaximumBlockCount(5000)
        layout.addWidget(self.train_log, 1)
        return w

    def _request_stop_training(self) -> None:
        """先软停（当轮结束保存），再提示；不静默 terminate（A10）。"""
        if not (self.train_proc and self.train_proc.is_alive()):
            self.train_status.setText("空闲")
            return
        ipc.set_flag(self.shared, "train_stop", True)
        self.train_status.setText("停止中（保存后退出）…")
        self.statusBar().showMessage("已请求停止训练：当前轮结束后保存并退出……")

    def _start_training(self) -> None:
        if self.train_proc and self.train_proc.is_alive():
            QMessageBox.information(self, "提示", "训练已在进行")
            return
        # 内存管家：低内存先确认；训练+生成同时跑等于双份内存，默认劝退
        if not self._mem_preflight("训练"):
            return
        if self.gen_proc and self.gen_proc.is_alive():
            ans = QMessageBox.question(
                self, "训练与生成同时进行？",
                "生成进程还在运行。两个任务同时占用内存，低内存机器很容易卡死。\n"
                "建议先停止生成。仍要继续吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
        memguard.release_caches()
        ipc.set_flag(self.shared, "train_stop", False)
        ipc.set_flag(self.shared, "retrain",
                     bool(self.cfg.train.get("retrain", False)))
        from train import run_training_process
        # 非 daemon：DataLoader(num_workers>0) 不能在 daemon 进程里再开子进程
        self.train_proc = mp.Process(target=run_training_process,
                                     args=(self.cfg_path, self.logq, self.shared),
                                     name="nodus-train")
        self.train_proc.start()
        self.train_status.setText("训练中…")

    # ---------------------------------------------------------- 生成页

    def _build_gen_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        row = QHBoxLayout()
        self.project_edit = QLineEdit("default")
        from styles import STYLE_NAMES
        self.style_combo = QComboBox()
        self.style_combo.addItems(STYLE_NAMES)
        self.style_combo.setCurrentText(self.cfg.gen.get("style", "写实"))
        self.style_combo.currentTextChanged.connect(
            lambda s: ipc.set_flag(self.shared, "style", s))
        ipc.set_flag(self.shared, "style", self.style_combo.currentText())
        start = QPushButton("开始生成")
        pause = QPushButton("暂停")
        resume = QPushButton("恢复")
        start.clicked.connect(lambda: self._start_generation(
            self.script_edit.toPlainText()))
        pause.clicked.connect(self._pause_generation)
        resume.clicked.connect(self._resume_generation)
        row.addWidget(QLabel("项目"))
        row.addWidget(self.project_edit)
        row.addWidget(QLabel("风格"))
        row.addWidget(self.style_combo)
        row.addWidget(start)
        row.addWidget(pause)
        row.addWidget(resume)
        layout.addLayout(row)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            from PySide6.QtMultimediaWidgets import QVideoWidget
            from PySide6.QtWidgets import QStackedLayout
            self.player = QMediaPlayer(self)
            self.audio_out = QAudioOutput(self)
            self.player.setAudioOutput(self.audio_out)
            self.video = QVideoWidget()
            self.player.setVideoOutput(self.video)
            self.play_hint = QLabel("▶ 成片完成后自动在此播放（可在上方暂停/恢复生成）")
            self.play_hint.setStyleSheet(f"color: {EN_DIM}; padding: 2px;")
            layout.addWidget(self.play_hint)
            # 空播放器是一大块纯黑，先放占位页；真正出片时再切到视频页
            self.video_placeholder = QLabel("▶ 成片播放区 / PREVIEW")
            self.video_placeholder.setAlignment(Qt.AlignCenter)
            self.video_placeholder.setStyleSheet(
                f"color: {EN_DIM}; border: 1px dashed {EN_LINE}; padding: 24px;")
            self.video_stack = QStackedLayout()
            self.video_stack.addWidget(self.video_placeholder)   # 0
            self.video_stack.addWidget(self.video)              # 1
            self.video_stack.setCurrentIndex(0)
            box = QWidget()
            box.setLayout(self.video_stack)
            layout.addWidget(box, 1)
        except Exception as e:  # QtMultimedia 缺失时降级（不影响其它功能）
            self.player = None
            self.play_hint = None
            self.video_stack = None
            layout.addWidget(QLabel(f"未启用视频播放（{e}）"))
        return w

    # ---------------------------------------------------------- 审阅中心（v15）

    def _build_review_tab(self) -> QWidget:
        """预选要人工确认的环节 + 展示当前分辨率方案 + 审阅请求队列。"""
        w = QWidget()
        layout = QVBoxLayout(w)

        header = QLabel("▍审阅中心  //  REVIEW GATES")
        header.setStyleSheet(
            f"color: {EN_YELLOW}; font-weight: bold; letter-spacing: 3px; padding: 4px;")
        layout.addWidget(header)

        grp = QGroupBox("预选要确认的环节（未勾选的环节全自动通过）")
        gl = QVBoxLayout(grp)
        self._stage_checks: dict[str, QCheckBox] = {}
        pre = set(self.cfg.gen.get("review_stages", ["script", "assets", "final"]))
        row = QHBoxLayout()
        for i, (key, label) in enumerate(REVIEW_STAGES.items()):
            cb = QCheckBox(f"{key} · {label.split('（')[0]}")
            cb.setToolTip(label)
            cb.setChecked(key in pre)
            cb.stateChanged.connect(self._sync_review_stages)
            self._stage_checks[key] = cb
            row.addWidget(cb)
            if (i + 1) % 4 == 0:
                gl.addLayout(row)
                row = QHBoxLayout()
        gl.addLayout(row)
        layout.addWidget(grp)
        self._sync_review_stages()

        self.res_plan_view = QTextEdit()
        self.res_plan_view.setReadOnly(True)
        self.res_plan_view.setPlaceholderText("自适应分辨率方案将在生成开始后显示…")
        self.res_plan_view.setMaximumHeight(160)
        layout.addWidget(self.res_plan_view)

        # 当前待裁决请求
        self.review_box = QGroupBox("待审阅请求")
        rl = QVBoxLayout(self.review_box)
        self.review_title = QLabel("（暂无待审阅环节）")
        rl.addWidget(self.review_title)
        self.review_image = ImageView()
        self.review_image.hide()
        rl.addWidget(self.review_image)
        self.review_text = QTextEdit()
        self.review_text.setPlaceholderText("审阅内容…")
        rl.addWidget(self.review_text, 1)
        self.review_feedback = QLineEdit()
        self.review_feedback.setPlaceholderText("打回时的修改意见…")
        rl.addWidget(self.review_feedback)
        btns = QHBoxLayout()
        approve = QPushButton("✔ 通过")
        approve.setStyleSheet(
            f"border-left-color: {EN_YELLOW}; background: {EN_YELLOW}; color: #111;")
        edit_btn = QPushButton("◐ 以编辑内容通过")
        reject = QPushButton("✖ 打回重生成")
        reject.setStyleSheet(f"border-left-color: {EN_ORANGE}; color: {EN_ORANGE};")
        approve.clicked.connect(lambda: self._respond_review("approve"))
        edit_btn.clicked.connect(lambda: self._respond_review("edit"))
        reject.clicked.connect(lambda: self._respond_review("reject"))
        for b in (approve, edit_btn, reject):
            btns.addWidget(b)
        rl.addLayout(btns)
        layout.addWidget(self.review_box, 1)
        self._review_req_id = ""
        self._review_pending = False
        return w

    def _sync_review_stages(self) -> None:
        stages = [k for k, cb in self._stage_checks.items() if cb.isChecked()]
        self.shared["review_stages"] = stages
        self.cfg.set("gen.review_stages", stages)

    # ---------------------------------------------------------- 系统页

    def _build_system_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        header = QLabel("▍系统  //  SYSTEM")
        header.setStyleSheet(
            f"color: {EN_YELLOW}; font-weight: bold; letter-spacing: 3px; padding: 4px;")
        layout.addWidget(header)

        row = QHBoxLayout()
        # 图标只用 BMP 内、微软雅黑确定覆盖的符号（⌂ ▤ ✔ ⇩ 等）；emoji 图标
        # 在 Windows 默认字体下会渲染成"豆腐块"。源码注释里也别写 emoji：
        # tests/test_gui.py 的覆盖检查会扫描整个文件，缺字形就报错。
        for text, slot in (("⚙ 设置…", self._open_settings),
                           ("✔ 自检", self._self_check_ui),
                           ("⇩ 爬取资产", self._open_crawl_dialog),
                           ("⌂ 打开输出目录", self._open_output_dir),
                           ("▤ 配置文件摘要", self._show_cfg_summary)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        layout.addLayout(row)

        # ---- 内存管家：4GB 机器上训练/生成前先看看还剩多少内存
        mem_box = QGroupBox("内存管家")
        mem_layout = QVBoxLayout(mem_box)
        self.mem_label = QLabel("内存：读取中…")
        self.mem_label.setWordWrap(True)
        mem_layout.addWidget(self.mem_label)
        self.mem_bar = QProgressBar()
        self.mem_bar.setRange(0, 100)
        self.mem_bar.setFormat("已用 %p%")
        self.mem_bar.setTextVisible(True)
        mem_layout.addWidget(self.mem_bar)
        mem_row = QHBoxLayout()
        refresh = QPushButton("刷新内存")
        refresh.clicked.connect(self._refresh_memory)
        free_btn = QPushButton("释放缓存")
        free_btn.clicked.connect(self._release_memory_ui)
        mem_row.addWidget(refresh)
        mem_row.addWidget(free_btn)
        mem_row.addStretch(1)
        mem_layout.addLayout(mem_row)
        layout.addWidget(mem_box)

        self.sys_view = QTextEdit()
        self.sys_view.setReadOnly(True)
        self.sys_view.setPlainText(
            "自检会检查解释器 / PyTorch / ffmpeg / 权重 / 依赖，并给出修复建议。")
        layout.addWidget(self.sys_view, 1)
        return w

    # ---- 内存管家（GUI 侧）

    def _refresh_memory(self) -> None:
        """刷新内存读数：总/可用/本进程 + 建议预算（每 5 秒一次）。"""
        st = memguard.system_memory()
        if not st.known:
            self.mem_label.setText("内存：无法读取（安装 psutil 可改善）")
            self.mem_bar.setValue(0)
            return
        self.mem_bar.setValue(int(round(st.percent)))
        # 阈值配色：>=90% 红、>=75% 橙、其余回到主题的警示条纹渐变
        if st.percent >= 90:
            self.mem_bar.setStyleSheet(
                f"QProgressBar::chunk {{ background: {EN_RED}; }}")
        elif st.percent >= 75:
            self.mem_bar.setStyleSheet(
                f"QProgressBar::chunk {{ background: {EN_ORANGE}; }}")
        else:
            self.mem_bar.setStyleSheet("")     # 交还给主题（黄->橙渐变）
        pressure = ""
        try:
            if self.shared.get("mem_pressure"):
                pressure = " · ⚠ 内存压力（子进程已清理缓存）"
        except Exception:
            pass
        self.mem_label.setText(
            f"总 {memguard.format_bytes(st.total)} · "
            f"可用 {memguard.format_bytes(st.available)} · "
            f"本进程 {memguard.format_bytes(st.process_rss)}{pressure}\n"
            f"建议：{memguard.describe_plan()}")
        self.mem_label.setToolTip(
            "内存管家会按可用内存自动下调 DataLoader 进程数/batch/分辨率；"
            "训练或生成启动时生效。")

    def _release_memory_ui(self) -> None:
        r = memguard.release_caches(aggressive=True)
        self._refresh_memory()
        self.statusBar().showMessage(
            f"已释放缓存：回收 {memguard.format_bytes(r['freed'])}"
            f"（当前 {memguard.format_bytes(r['after'])}）", 8000)

    def _mem_preflight(self, what: str) -> bool:
        """启动重任务前的内存检查；返回 False 表示用户取消。"""
        st = memguard.system_memory()
        if not st.known:
            return True
        budget = memguard.compute_budget(st.total, st.available,
                                         cfg_workers=2, cfg_batch=4)
        if budget.level != "critical":
            return True
        ans = QMessageBox.question(
            self, "内存不足",
            f"当前可用内存只有 {memguard.format_bytes(st.available)}"
            f"（总 {memguard.format_bytes(st.total)}）。\n"
            f"{what}会尽量压低并发/画质，但仍可能让电脑变卡。\n\n仍要开始吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return ans == QMessageBox.Yes

    def _open_output_dir(self) -> None:
        try:
            target = self.cfg.path("projects_dir", create=True)
        except ConfigError as e:
            QMessageBox.warning(self, "路径错误", str(e))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _show_cfg_summary(self) -> None:
        try:
            self.sys_view.setPlainText(cfg_summary(self.cfg))
        except Exception as e:
            self.sys_view.setPlainText(f"读取配置摘要失败：{e}")

    # ---- 设置对话框

    def _open_settings(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("设置")
        outer = QVBoxLayout(dlg)
        form = QFormLayout()

        res = self.cfg.gen.get("resolution", [1920, 1080])
        w_in = QSpinBox(); w_in.setRange(64, 32768); w_in.setValue(int(res[0]))
        h_in = QSpinBox(); h_in.setRange(64, 32768); h_in.setValue(int(res[1]))
        res_row = QHBoxLayout(); res_row.addWidget(w_in); res_row.addWidget(QLabel("×"))
        res_row.addWidget(h_in)
        form.addRow("分辨率", res_row)

        fps = QSpinBox(); fps.setRange(1, 240)
        fps.setValue(int(self.cfg.gen.get("fps", 30)))
        form.addRow("帧率", fps)

        srs = QLineEdit(", ".join(str(x) for x in self.cfg.gen.get("sr_stages", [4, 8])))
        srs.setToolTip("级联超分倍率，如 4, 8")
        form.addRow("SR 级数", srs)

        flow_steps = QSpinBox(); flow_steps.setRange(1, 200)
        flow_steps.setValue(int(self.cfg.gen.get("flow_steps", 8)))
        form.addRow("Flow 采样步数", flow_steps)

        batch = QSpinBox(); batch.setRange(1, 512)
        batch.setValue(int(self.cfg.train.get("batch_size", 4)))
        form.addRow("训练 batch", batch)

        lr = QDoubleSpinBox(); lr.setRange(1e-7, 1.0); lr.setDecimals(7)
        lr.setSingleStep(1e-5); lr.setValue(float(self.cfg.train.get("lr", 1e-4)))
        form.addRow("学习率", lr)

        nw = QSpinBox(); nw.setRange(0, 32)
        nw.setValue(int(self.cfg.train.get("num_workers", 2)))
        form.addRow("DataLoader workers", nw)

        # ---- 内存管家
        mem_gb = QDoubleSpinBox(); mem_gb.setRange(0.0, 1024.0)
        mem_gb.setDecimals(1); mem_gb.setSingleStep(0.5)
        mem_gb.setValue(float(self.cfg.get("system", {}).get("mem_limit_gb", 0.0) or 0.0))
        mem_gb.setToolTip("0 = 按物理内存自动；低内存机器可设 2.5 之类的硬上限")
        form.addRow("内存上限（GB）", mem_gb)
        mw = QSpinBox(); mw.setRange(0, 64)
        mw.setValue(int(self.cfg.get("system", {}).get("max_workers", 2) or 0))
        mw.setToolTip("DataLoader 进程数硬上限（4GB 机器建议 0-2）")
        form.addRow("最大 workers", mw)
        guard = QCheckBox("启用内存巡检（运行期自动清缓存并降级）")
        guard.setChecked(bool(self.cfg.get("system", {}).get("guard", True)))
        form.addRow("", guard)
        downscale = QCheckBox("按内存预算自动下调 batch / 分辨率")
        downscale.setChecked(
            bool(self.cfg.get("system", {}).get("auto_downscale", True)))
        form.addRow("", downscale)

        amp = QCheckBox("启用混合精度 (AMP)")
        amp.setChecked(bool(self.cfg.train.get("amp", True)))
        form.addRow("", amp)

        rto = QDoubleSpinBox(); rto.setRange(0.0, 86400.0); rto.setDecimals(0)
        rto.setValue(float(self.shared.get("review_timeout_s", 0.0) or 0.0))
        rto.setToolTip("0 = 无限等待（无 GUI 时由 GateKeeper 兜底超时）")
        form.addRow("审阅超时（秒）", rto)

        paths: dict[str, QLineEdit] = {}
        for key, label in (("data_dir", "数据目录"), ("weights_dir", "权重目录"),
                           ("projects_dir", "项目目录"), ("logs_dir", "日志目录")):
            le = QLineEdit(str(self.cfg.get(key, "")))
            browse = QPushButton("…")
            browse.setMaximumWidth(40)
            browse.clicked.connect(lambda _=False, e=le: self._pick_dir(e))
            r = QHBoxLayout(); r.addWidget(le, 1); r.addWidget(browse)
            form.addRow(label, r)
            paths[key] = le

        cr = dict(self.cfg.train.to_dict().get("crawl") or {})
        interval = QDoubleSpinBox(); interval.setRange(0.0, 60.0); interval.setDecimals(2)
        interval.setValue(float(cr.get("min_interval", 1.0) or 0.0))
        form.addRow("爬取最小间隔（秒）", interval)
        retries = QSpinBox(); retries.setRange(0, 10)
        retries.setValue(int(cr.get("retries", 3) or 0))
        form.addRow("爬取重试次数", retries)
        proxies = QLineEdit(", ".join(cr.get("proxies") or []))
        proxies.setPlaceholderText("http://127.0.0.1:7890, ...（可留空）")
        form.addRow("代理池", proxies)
        robots = QCheckBox("遵守 robots.txt")
        robots.setChecked(bool(cr.get("respect_robots", True)))
        form.addRow("", robots)
        inc = QCheckBox("强制重爬（忽略增量间隔）")
        inc.setChecked(bool(cr.get("force", False)))
        form.addRow("", inc)
        outer.addLayout(form)

        hint = QLabel("保存会重写 cfg.yaml（只保留与内置默认值不同的项）。")
        hint.setStyleSheet(f"color: {EN_DIM};")
        outer.addWidget(hint)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        outer.addWidget(buttons)
        if dlg.exec() != QDialog.Accepted:
            return

        try:
            stages = [int(x) for x in srs.text().replace(";", ",").split(",") if x.strip()]
            if not stages:
                raise ConfigError("SR 级数不能为空")
            self.cfg.set("gen.resolution", [w_in.value(), h_in.value()])
            self.cfg.set("gen.fps", fps.value())
            self.cfg.set("gen.sr_stages", stages)
            self.cfg.set("gen.flow_steps", flow_steps.value())
            self.cfg.set("train.batch_size", batch.value())
            self.cfg.set("train.lr", lr.value())
            self.cfg.set("train.num_workers", nw.value())
            self.cfg.set("train.amp", amp.isChecked())
            self.cfg.set("system.mem_limit_gb", mem_gb.value())
            self.cfg.set("system.max_workers", mw.value())
            self.cfg.set("system.guard", guard.isChecked())
            self.cfg.set("system.auto_downscale", downscale.isChecked())
            for key, le in paths.items():
                if le.text().strip():
                    self.cfg.set(key, le.text().strip())
            patch = {"min_interval": interval.value(), "retries": retries.value(),
                     "respect_robots": robots.isChecked(), "force": inc.isChecked(),
                     "proxies": [p.strip() for p in proxies.text().split(",") if p.strip()]}
            for k, v in patch.items():
                self.cfg.set(f"train.crawl.{k}", v)
            p = save_cfg(self.cfg, self.cfg_path)
        except (ConfigError, OSError, ValueError) as e:
            QMessageBox.critical(self, "保存失败", f"{type(e).__name__}: {e}")
            return
        ipc.set_flag(self.shared, "review_timeout_s", rto.value())
        self.statusBar().showMessage(f"设置已保存：{p}")
        self.train_log.append(f"[cfg] 设置已保存到 {p}")

    def _pick_dir(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择目录", edit.text() or "")
        if d:
            edit.setText(d)

    # ---- 自检

    def _self_check_ui(self) -> None:
        from selfcheck import collect_checks, format_report
        checks = collect_checks(self.cfg, self.cfg_path)
        self.sys_view.setPlainText(format_report(checks))
        self.tabs.setCurrentWidget(self.sys_view.parentWidget())
        n_fail = sum(0 if ok else 1 for _, ok, _ in checks)
        self.statusBar().showMessage(f"自检完成：{n_fail} 项问题")

    # ---- 爬取

    def _open_crawl_dialog(self) -> None:
        if self.crawl_proc and self.crawl_proc.is_alive():
            QMessageBox.information(self, "提示", "已有爬取任务在运行")
            return
        cr = dict(self.cfg.train.to_dict().get("crawl") or {})
        dlg = QDialog(self)
        dlg.setWindowTitle("爬取资产")
        form = QFormLayout(dlg)
        kw = QLineEdit(", ".join(cr.get("keywords") or []))
        kw.setPlaceholderText("电影 4K, 风景, 动作")
        form.addRow("关键词（逗号分隔）", kw)
        src = QLineEdit(", ".join(cr.get("sources") or []))
        src.setPlaceholderText("留空 = 用 cfg.train.crawl.sources")
        form.addRow("视频来源", src)
        asrc = QLineEdit(", ".join(cr.get("asset_sources") or []))
        asrc.setPlaceholderText("bing, baidu, sogou, xiaohongshu, douyin")
        form.addRow("素材来源", asrc)
        limit = QSpinBox(); limit.setRange(1, 5000)
        limit.setValue(int(cr.get("max_videos_per_keyword", 40) or 40))
        form.addRow("每关键词上限", limit)
        assets = QCheckBox("素材模式（图片/文本，而非长视频）")
        form.addRow("", assets)
        force = QCheckBox("强制重爬（忽略增量间隔）")
        force.setChecked(bool(cr.get("force", False)))
        form.addRow("", force)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec() != QDialog.Accepted:
            return
        keywords = [k.strip() for k in kw.text().replace("；", ",").split(",") if k.strip()]
        if not keywords:
            QMessageBox.warning(self, "提示", "请至少填一个关键词")
            return
        sources = [s.strip() for s in src.text().replace("；", ",").split(",") if s.strip()]
        asset_sources = [s.strip() for s in asrc.text().replace("；", ",").split(",")
                         if s.strip()]
        try:
            self.cfg.set("train.crawl.keywords", keywords)
            if sources:
                self.cfg.set("train.crawl.sources", sources)
            self.cfg.set("train.crawl.asset_sources", asset_sources)
            self.cfg.set("train.crawl.force", force.isChecked())
            save_cfg(self.cfg, self.cfg_path)
        except (ConfigError, OSError) as e:
            QMessageBox.critical(self, "配置错误", str(e))
            return

        ipc.set_flag(self.shared, "crawl_stop", False)
        ipc.set_flag(self.shared, "crawl_running", True)
        self.crawl_proc = mp.Process(
            target=_crawl_worker,
            args=(self.cfg_path, keywords, sources or None, assets.isChecked(),
                  limit.value(), self.logq, self.shared),
            name="nodus-crawl")
        self.crawl_proc.start()
        self.tabs.setCurrentWidget(self.train_log.parentWidget())
        self.statusBar().showMessage("爬取已启动，日志见“训练监控”页")

    # ---------------------------------------------------------- 状态/生命周期

    def _procs(self) -> dict[str, mp.Process | None]:
        return {"train": self.train_proc, "gen": self.gen_proc,
                "crawl": self.crawl_proc}

    def _stop_proc(self, kind: str, timeout: float = 8.0) -> None:
        """软停 -> join -> terminate -> kill，避免关闭窗口后残留进程（A10）。"""
        proc = self._procs().get(kind)
        if proc is None:
            return
        try:
            if proc.is_alive():
                proc.join(timeout)
            if proc.is_alive():
                proc.terminate()
                proc.join(3.0)
            if proc.is_alive():
                proc.kill()
                proc.join(3.0)
        except Exception as e:  # 进程已退出/句柄失效
            self.train_log.append(f"[proc] 停止 {kind} 时出错：{e}")
        finally:
            setattr(self, self._proc_names[kind], None)

    def _pause_generation(self) -> None:
        """暂停：只写 gen_pause（保存检查点后退出），与「停止」的 abort 语义区分。"""
        ipc.set_flag(self.shared, "gen_pause", True)

    def _clear_gen_flags(self) -> None:
        """开始/恢复生成前清掉暂停、中止与续跑残留，避免旧状态影响新任务。"""
        ipc.set_flag(self.shared, "gen_pause", False)
        ipc.set_flag(self.shared, "gen_abort", False)
        ipc.set_flag(self.shared, "gen_resume_from", "")

    def _stop_all(self) -> None:
        if self._review_pending:  # 有待裁决请求时先打回，避免生成进程白等
            try:
                ReviewGate.respond(self.shared, self._review_req_id, False,
                                   feedback="窗口关闭，自动打回")
            except Exception:
                pass
        ipc.set_flag(self.shared, "train_stop", True)
        # 停止 = 终止：只写 gen_abort，不要再留下 gen_pause 残值
        ipc.set_flag(self.shared, "gen_abort", True)
        ipc.set_flag(self.shared, "crawl_stop", True)
        for kind in ("train", "gen", "crawl"):
            self._stop_proc(kind)
        try:
            self.shared["gui_attached"] = False
        except Exception:
            pass

    def _reap(self) -> None:
        """回收已结束的子进程并报告退出码（E26：僵尸进程不再无声堆积）。"""
        exit_names = {"train": "train_proc", "gen": "gen_proc", "crawl": "crawl_proc"}
        for kind, attr in exit_names.items():
            proc = getattr(self, attr, None)
            if proc is None or proc.is_alive():
                continue
            code = proc.exitcode
            setattr(self, attr, None)
            if code not in (0, None):
                self.train_log.append(f"[proc] {kind} 进程异常退出（exitcode={code}）")
            if kind == "train":
                self.train_status.setText("空闲")
                self.statusBar().showMessage(f"训练进程已结束（exitcode={code}）")
            elif kind == "crawl":
                self.statusBar().showMessage(f"爬取进程已结束（exitcode={code}）")

    # ---- 审阅（非阻塞）

    def _on_review_request(self, p: dict) -> None:
        """收到生成进程的环节审阅请求：展示预览并**非阻塞**提示（C8/C9）。"""
        self._review_req_id = p.get("request_id", "")
        stage = p.get("stage", "")
        self._review_pending = bool(self._review_req_id)
        self.review_title.setText(
            f"待确认 ▍{stage} — {REVIEW_STAGES.get(stage, '')}（第 {p.get('round', 1)} 轮）")
        pv = p.get("preview", {}) or {}
        kind = pv.get("kind", "text")
        if kind == "image" and Path(str(pv.get("path", ""))).exists():
            if not self.review_image.set_image(pv["path"]):
                self.review_image.clear_image()
                self.review_image.hide()
            else:
                self.review_image.show()
            self.review_text.setPlainText(f"图像预览：{pv.get('path', '')}")
            self.review_text.setReadOnly(True)
        elif kind in ("json", "text"):
            self.review_image.clear_image()
            self.review_image.hide()
            self.review_text.setPlainText(pv.get("text", ""))
            self.review_text.setReadOnly(kind != "json")  # JSON 可编辑后通过
        else:  # stl / video / audio：给路径，可用外部工具检查
            self.review_image.clear_image()
            self.review_image.hide()
            self.review_text.setPlainText(
                f"{kind.upper()} 产物：{pv.get('path', '')}\n"
                f"（视频/音频可在生成页播放，STL 可在资产页预览）")
            self.review_text.setReadOnly(True)
        # 非阻塞提示：切页 + 页签高亮 + 状态栏（不再用模态 QMessageBox 卡住轮询）
        idx = self.tabs.indexOf(self.review_tab)
        self.tabs.setTabText(idx, "● 审阅中心")
        self.tabs.setCurrentWidget(self.review_tab)
        self.statusBar().showMessage(f"等待审阅：{stage}（第 {p.get('round', 1)} 轮）")
        self.setWindowTitle("⚠ 待审阅 · Nodus——filmaker")
        self.activateWindow()

    def _respond_review(self, action: str) -> None:
        if not self._review_req_id:
            return
        edited = None
        approved = action != "reject"
        if action == "edit":
            edited = self.review_text.toPlainText()
        ReviewGate.respond(self.shared, self._review_req_id, approved,
                           edited=edited, feedback=self.review_feedback.text())
        self._clear_review()

    def _clear_review(self) -> None:
        self._review_req_id = ""
        self._review_pending = False
        self.review_title.setText("（暂无待审阅环节）")
        self.review_feedback.clear()
        idx = self.tabs.indexOf(self.review_tab)
        self.tabs.setTabText(idx, "审阅中心")
        self.setWindowTitle("Nodus——filmaker · 全自研 AI 电影生成系统")
        self.statusBar().showMessage("审阅已提交")

    def _start_generation(self, raw_script: str) -> None:
        if not raw_script.strip():
            QMessageBox.information(self, "提示", "请先输入或生成剧本")
            return
        if self.gen_proc and self.gen_proc.is_alive():
            QMessageBox.information(self, "提示", "生成已在进行")
            return
        # 内存管家：低内存先确认；训练+生成同时跑等于双份内存，默认劝退
        if not self._mem_preflight("生成"):
            return
        if self.train_proc and self.train_proc.is_alive():
            ans = QMessageBox.question(
                self, "训练与生成同时进行？",
                "训练进程还在运行。两个任务同时占用内存，低内存机器很容易卡死。\n"
                "建议先停止训练。仍要继续吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
        memguard.release_caches()
        project = self.project_edit.text().strip() or "default"
        self.shared["project"] = project
        self._clear_gen_flags()
        ipc.set_flag(self.shared, "review_timeout_s", 0.0)
        from gen import run_generation_process
        self.gen_proc = mp.Process(
            target=run_generation_process,
            args=(self.cfg_path, project, raw_script, self.logq, self.shared),
            name="nodus-gen")
        self.gen_proc.start()
        self.tabs.setCurrentWidget(self.tabs.widget(3))
        self.statusBar().showMessage(f"生成已启动：项目 {project}")

    def _resume_generation(self) -> None:
        project = self.project_edit.text().strip() or "default"
        ckpt = (self.cfg.path("projects_dir") / project
                / "checkpoints" / "latest.ckpt")
        if not ckpt.exists():
            QMessageBox.information(self, "提示", "没有可恢复的检查点")
            return
        ipc.set_flag(self.shared, "gen_resume_from", str(ckpt))
        self._start_generation(self.script_edit.toPlainText())

    # ---------------------------------------------------------- 队列轮询

    def _poll_queues(self) -> None:
        """E26：轮询必须容错——单条坏消息/队列异常不能打死 GUI 定时器。"""
        try:
            self._drain()
            self._reap()
            self.loss_canvas.maybe_draw()
            plan = self.shared.get("res_plan", "")
            if plan and self.res_plan_view.toPlainText() != plan:
                self.res_plan_view.setPlainText(plan)
        except Exception:
            sys.stderr.write("轮询异常：\n" + traceback.format_exc())
            self.statusBar().showMessage("内部轮询异常（详见 stderr），GUI 继续运行")

    def _drain(self) -> None:
        for msg in ipc.drain_queue(self.logq):
            kind = msg.kind
            p = msg.payload or {}
            if kind == Event.LOG.value:
                text = str(p.get("text", ""))
                self.train_log.append(text)
                logging.getLogger("gui").info(text)
            elif kind == Event.LOSS.value:
                try:
                    self.loss_canvas.add_point(str(p.get("model", "?")),
                                               int(p.get("step", 0)),
                                               float(p.get("loss", 0.0)))
                except (TypeError, ValueError):
                    continue
            elif kind == Event.TRAIN_STATE.value:
                self.train_status.setText(f"训练: {p.get('model', '')}")
            elif kind == Event.SCRIPT_JSON.value:
                self.json_view.setPlainText(
                    json.dumps(p.get("script", {}), ensure_ascii=False, indent=2))
            elif kind == Event.ASSET_READY.value:
                self._asset_paths.append(str(p.get("path", "")))
                self.asset_list.addItem(f"{p.get('kind', '')}/{p.get('name', '')}")
            elif kind == Event.GEN_PROGRESS.value:
                self.progress.setValue(int(float(p.get("frac", 0.0)) * 100))
            elif kind == Event.REVIEW_REQUEST.value:
                self._on_review_request(p)
            elif kind == Event.MOVIE_DONE.value:
                self.progress.setValue(100)
                path = str(p.get("path", ""))
                self._on_film_done(path or None)
            elif kind == "gen_paused":
                # P0：暂停不是完成——保持当前进度，提示可恢复，不播放成片
                msg = (f"生成已暂停（帧 {p.get('frame', 0)}，保留 "
                       f"{p.get('segments', 0)} 个分段）；未封装成片，可从检查点恢复")
                self.train_log.append(f"[gen] {msg}")
                self.statusBar().showMessage(msg)
            elif kind == Event.AWAIT_FEEDBACK.value:
                self.statusBar().showMessage(f"等待反馈：{p.get('text', '')}")
            elif kind == Event.ERROR.value:
                err = str(p.get("text", ""))
                self.train_log.append(err)
                logging.getLogger("gui").error(err)
                self.statusBar().showMessage("出现错误（详见日志）")

    # ---------------------------------------------------------- 窗口状态

    def _on_film_done(self, path: str | None) -> None:
        """成片落盘：自动播放并显示路径（含无播放器时的降级）。"""
        if self.player is None:
            self.statusBar().showMessage(f"成片完成（未启用播放器）：{path}")
            return
        if path:
            self.player.setSource(QUrl.fromLocalFile(path))
            self.player.play()
            if getattr(self, "play_hint", None) is not None:
                self.play_hint.setText(f"▶ 正在播放：{path}")
            if getattr(self, "video_stack", None) is not None:
                self.video_stack.setCurrentIndex(1)
        self.statusBar().showMessage(f"成片完成：{path}")

    def _restore_state(self) -> None:
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        state = self.settings.value("window_state")
        if state is not None:
            self.restoreState(state)
        idx = self.settings.value("tab_index")
        if idx is not None:
            try:
                self.tabs.setCurrentIndex(min(int(idx), self.tabs.count() - 1))
            except (TypeError, ValueError):
                pass

    def _save_state(self) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("window_state", self.saveState())
        self.settings.setValue("tab_index", self.tabs.currentIndex())
        self.settings.sync()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt 命名)
        """A10：关闭窗口 = 停止标志 + join + terminate/kill，然后保存界面状态。"""
        self.timer.stop()
        self._stop_all()
        try:
            self._save_state()
        except Exception:
            pass
        try:
            self.manager.shutdown()
        except Exception:
            pass
        event.accept()


def install_ui_font(app=None) -> str:
    """把中文界面字体装到 QApplication 上（QSS 之外的双保险），返回字体名。"""
    app = app if app is not None else QApplication.instance()
    fam = ui_font_family()
    if app is not None and fam:
        try:
            from PySide6.QtGui import QFont
            app.setFont(QFont(fam, 10))
        except Exception:
            pass
    return fam


def run_gui(cfg_path: str | None = None) -> int:
    app = QApplication(sys.argv)
    install_ui_font(app)
    win = MainWindow(cfg_path)
    win.show()
    return app.exec()
