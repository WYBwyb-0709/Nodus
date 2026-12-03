"""tools/gui_shot.py — 离屏渲染 GUI 各页签截图（界面回归 / 出图用）。

用法：
    .venv\\Scripts\\python.exe tools\\gui_shot.py                 # 输出到 logs/gui_shots/
    .venv\\Scripts\\python.exe tools\\gui_shot.py out --size 1600x1000
    .venv\\Scripts\\python.exe tools\\gui_shot.py out --tab 2     # 只出某个页签

说明：使用 Qt 的 offscreen 平台，不需要真实桌面；窗口会 Grab 成 PNG。
脚本**不会**启动训练/生成/爬取子进程，只做界面渲染。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_LOGGING_RULES", "*=false")

# 页签中文名 -> 文件名用英文（避免不同终端/工具对中文文件名的编码问题）
TAB_SLUGS = ["script", "assets", "train", "gen", "review", "system"]


def _parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().replace("×", "x").split("x")
        return max(320, int(w)), max(240, int(h))
    except Exception as e:                                    # pragma: no cover
        raise SystemExit(f"--size 需要形如 1600x1000，收到 {text!r}") from e


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="离屏截取 Nodus GUI 各页签")
    ap.add_argument("out", nargs="?", default=str(ROOT / "logs" / "gui_shots"),
                    help="输出目录（默认 logs/gui_shots）")
    ap.add_argument("--size", default="1600x1000", help="窗口尺寸，默认 1600x1000")
    ap.add_argument("--cfg", default=None, help="配置文件路径（默认 cfg.yaml）")
    ap.add_argument("--tab", type=int, default=None,
                    help="只截某个页签（0 起；缺省全部页签 + 主窗口总览）")
    ap.add_argument("--platform", default=None,
                    help="Qt 平台插件：offscreen（默认，速度快但无字体库）/ windows（真实字体与渲染）")
    args = ap.parse_args(argv)

    if args.platform:
        os.environ["QT_QPA_PLATFORM"] = args.platform

    w, h = _parse_size(args.size)

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])

    import gui

    gui.install_ui_font(app)          # 离屏环境同样要装中文字体，否则全是方块
    win = gui.MainWindow(args.cfg)
    win.resize(w, h)
    win.show()
    app.processEvents()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def shot(stem: str) -> Path:
        win.tabs.repaint()
        app.processEvents()
        pix = win.grab()
        p = out_dir / f"{stem}.png"
        if not pix.save(str(p)):
            raise SystemExit(f"保存截图失败：{p}")
        return p

    paths: list[Path] = []
    if args.tab is None:
        paths.append(shot("main"))
    for i in range(win.tabs.count()):
        if args.tab is not None and i != args.tab:
            continue
        win.tabs.setCurrentIndex(i)
        app.processEvents()
        slug = TAB_SLUGS[i] if i < len(TAB_SLUGS) else f"tab{i}"
        paths.append(shot(f"tab{i}_{slug}"))

    for p in paths:
        print(f"OK  {p}")
    # 不进入事件循环：直接收尾（Manager 子进程随进程退出回收）
    win.timer.stop()
    win.close()
    win.deleteLater()
    app.processEvents()
    try:
        win.manager.shutdown()          # 明确回收 Manager，避免退出时挂住
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
