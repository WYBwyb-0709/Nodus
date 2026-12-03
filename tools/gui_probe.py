"""tools/gui_probe.py — GUI 行为探针（离屏，无弹窗）。

pytest 里的 `test_gui.py` 只做「窗口能不能构造、控件在不在」级别的检查；
本探针跑的是**交互流程**，在 3GB/4GB 这类低内存机器上尤其值得先跑一遍：

1. `mem`：内存管家面板读数、刷新、释放缓存；内存吃紧时的启动确认框
   （选「否」必须真的不启动）；训练与生成同时启动要劝阻；自检含「内存」项。
2. `review`：队列事件 -> 审阅中心（JSON 可编辑 / 图片 / 视频预览）-> 裁决
   写回 `shared["review_reply"]`；坏消息（未知类型、缺字段）不打断轮询。

用法：
    .venv\\Scripts\\python.exe tools\\gui_probe.py                 # 两套都跑
    .venv\\Scripts\\python.exe tools\\gui_probe.py --only mem
    .venv\\Scripts\\python.exe tools\\gui_probe.py --platform windows

退出码：0 = 全部通过，1 = 有失败项（失败项会逐条打印）。
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


class Probe:
    def __init__(self) -> None:
        self.fails: list[str] = []

    def check(self, name: str, ok: bool, extra: str = "") -> None:
        print(f"[{'OK  ' if ok else 'FAIL'}] {name}" + (f" — {extra}" if extra else ""))
        if not ok:
            self.fails.append(name)

    def summary(self, title: str) -> int:
        print(f"\n===== {title}：" + ("全部通过" if not self.fails
                                     else f"{len(self.fails)} 项失败 {self.fails}")
              + " =====")
        return 1 if self.fails else 0


def _temp_cfg(**gen: object) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="nodus_gui_probe_"))
    cfg = tmp / "cfg.yaml"
    lines = ["gen:"]
    for k, v in (gen or {"fps": 30}).items():
        lines.append(f"  {k}: {v}")
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


# ---------------------------------------------------------------- 内存管家

def probe_memory(p: Probe) -> None:
    import memguard
    from PySide6.QtWidgets import QMessageBox

    from gui import MainWindow

    w = MainWindow(str(_temp_cfg()))
    p.check("MainWindow 构造", True)

    text = w.mem_label.text()
    p.check("内存读数非空", bool(text.strip()), text.replace("\n", " | ")[:160])
    p.check("进度条数值合法", 0 <= w.mem_bar.value() <= 100, f"value={w.mem_bar.value()}")

    w._refresh_memory()
    before = w.statusBar().currentMessage()
    w._release_memory_ui()
    p.check("释放缓存有状态栏反馈", w.statusBar().currentMessage() != before,
            w.statusBar().currentMessage()[:120])

    real_question = QMessageBox.question
    calls: list[str] = []

    def fake_question(_parent, title, text, *a, **kw):
        calls.append(title)
        return QMessageBox.No

    QMessageBox.question = staticmethod(fake_question)
    fake = memguard.MemoryStatus(total=3 * memguard.GiB, available=20 * memguard.MiB,
                                 used=3 * memguard.GiB - 20 * memguard.MiB,
                                 process_rss=50 * memguard.MiB, percent=99.4,
                                 source="fake")
    healthy = memguard.MemoryStatus(total=3 * memguard.GiB,
                                    available=1500 * memguard.MiB,
                                    used=1536 * memguard.MiB,
                                    process_rss=50 * memguard.MiB, percent=50.0,
                                    source="fake")
    real_sys = memguard.system_memory
    memguard.system_memory = lambda: fake
    try:
        w._start_training()
        p.check("低内存时弹确认框", calls == ["内存不足"], str(calls))
        p.check("选「否」不启动训练", w.train_proc is None, str(w.train_proc))

        class _Alive:
            exitcode = None

            def is_alive(self) -> bool:
                return True

        w.train_proc = _Alive()
        calls.clear()
        memguard.system_memory = lambda: healthy
        w._start_generation("场景一：测试。")
        p.check("训练中启动生成会劝阻", any("同时" in c for c in calls), str(calls))
        p.check("选「否」不启动生成", w.gen_proc is None, str(w.gen_proc))
        w.train_proc = None
        memguard.system_memory = lambda: fake
    finally:
        memguard.system_memory = real_sys
        QMessageBox.question = real_question

    w._show_cfg_summary()
    summary = w.sys_view.toPlainText()
    p.check("配置摘要非空", ("train" in summary) or ("gen" in summary),
            summary[:80].replace("\n", " "))
    w._self_check_ui()
    report = w.sys_view.toPlainText()
    p.check("自检含内存项", "内存:" in report,
            next((ln for ln in report.splitlines() if "内存:" in ln), "")[:120])

    w.cfg.set("system.mem_limit_gb", 2.5)
    w.cfg.set("system.max_workers", 1)
    p.check("cfg 接受内存设置", w.cfg.get("system", {})["mem_limit_gb"] == 2.5
            and w.cfg.get("system", {})["max_workers"] == 1)

    w.timer.stop()
    w.mem_timer.stop()
    w.close()


# ---------------------------------------------------------------- 审阅流程

def probe_review(p: Probe) -> None:
    from ipc import Event, Message

    from gui import MainWindow

    tmp = _temp_cfg().parent
    png = tmp / "shot.png"
    try:
        from PIL import Image
        Image.new("RGB", (64, 36), (200, 30, 30)).save(png)
    except Exception:
        png = None

    w = MainWindow(str(tmp / "cfg.yaml"))

    def push(event, **payload) -> None:
        w.logq.put(Message.event(event, **payload))
        w._poll_queues()                     # 模拟 100ms 定时器

    # 1. JSON 预览：可编辑 -> 编辑通过
    push(Event.REVIEW_REQUEST, request_id="r1", stage="script", round=1,
         preview={"kind": "json", "text": '{"场景": ["开场"]}'})
    p.check("审阅标题含环节", "script" in w.review_title.text(), w.review_title.text())
    p.check("页签高亮", "●" in w.tabs.tabText(w.tabs.indexOf(w.review_tab)),
            w.tabs.tabText(w.tabs.indexOf(w.review_tab)))
    p.check("JSON 可编辑", not w.review_text.isReadOnly())
    p.check("待审状态挂起", w._review_pending is True)

    w.review_text.setPlainText('{"场景": ["开场", "反转"]}')
    w._respond_review("edit")                # 编辑通过：带上编辑后的正文
    reply = w.shared.get("review_reply")
    p.check("编辑通过写回 reply",
            bool(reply) and reply[0] == "r1" and reply[1] is True, str(reply))
    p.check("编辑内容带上", "反转" in str(reply[2]), str(reply[2]))
    p.check("裁决后清空待审", w._review_pending is False)

    # 2. 打回带反馈
    push(Event.REVIEW_REQUEST, request_id="r2", stage="keyframes", round=2,
         preview={"kind": "text", "text": "关键帧预览"})
    w.review_feedback.setText("太暗，重做")
    w._respond_review("reject")
    reply = w.shared.get("review_reply")
    p.check("打回写回 reply",
            bool(reply) and reply[0] == "r2" and reply[1] is False, str(reply))
    p.check("反馈带上", "太暗" in str(reply[3]), str(reply[3]))

    # 3. 图片预览
    if png is not None:
        push(Event.REVIEW_REQUEST, request_id="r3", stage="assets", round=1,
             preview={"kind": "image", "path": str(png)})
        pm = w.review_image.pixmap()
        p.check("图片预览已加载", pm is not None and not pm.isNull(),
                f"size={pm.size() if pm else None}")
        w._respond_review("approve")

    # 4. 视频预览：只给路径，不崩
    push(Event.REVIEW_REQUEST, request_id="r4", stage="final", round=1,
         preview={"kind": "video", "path": str(tmp / "movie.mp4")})
    p.check("视频预览显示路径", "movie.mp4" in w.review_text.toPlainText(),
            w.review_text.toPlainText()[:80].replace("\n", " "))
    w._respond_review("approve")

    # 5. 坏消息不打断轮询
    push(Event.REVIEW_REQUEST, request_id="r5")           # 缺 preview
    push(Event.LOG, text="日志仍然写入")
    w.logq.put(Message(kind="??未知类型", payload={"junk": 1}))
    w._poll_queues()
    p.check("坏消息后仍可轮询", w.train_log.toPlainText().endswith("日志仍然写入"))

    # 6. LOSS / TRAIN_STATE / GEN_PROGRESS 都能吃下
    push(Event.LOSS, model="llm", step=3, loss=1.25)
    push(Event.TRAIN_STATE, model="llm")
    push(Event.GEN_PROGRESS, frac=0.25)
    p.check("进度事件更新进度条", abs(w.progress.value() - 25) <= 2, str(w.progress.value()))

    w.timer.stop()
    w.mem_timer.stop()
    w.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Nodus GUI 行为探针（离屏）")
    ap.add_argument("--only", choices=["mem", "review"], default=None,
                    help="只跑其中一套")
    ap.add_argument("--platform", default="offscreen",
                    help="Qt 平台插件：offscreen（默认）/ windows（真实字体）")
    args = ap.parse_args()

    os.environ["QT_QPA_PLATFORM"] = args.platform
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])

    p = Probe()
    if args.only in (None, "mem"):
        print("---- 内存管家 ----")
        probe_memory(p)
    if args.only in (None, "review"):
        print("---- 审阅流程 ----")
        probe_review(p)
    return p.summary("GUI 探针")


if __name__ == "__main__":
    import multiprocessing as mp

    mp.freeze_support()
    sys.exit(main())
