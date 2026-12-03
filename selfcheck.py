"""selfcheck.py — 环境自检（GUI「系统」页与 `python main.py --check` 共用）。

检查项：解释器、配置文件、PyTorch、ffmpeg、关键依赖、分词器、权重、可写目录。
每项返回 (名称, 是否通过, 说明)；不抛异常，失败信息直接可读（F7）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# 运行必需（缺失时对应功能直接不可用）
REQUIRED_MODULES: dict[str, str] = {
    "numpy": "数值计算",
    "yaml": "配置读写",
    "PIL": "图像 IO",
    "cv2": "视频帧处理",
    "imageio": "图像/视频 IO",
    "torch": "深度模型",
}
# 缺失时降级但仍能跑（GUI/预览/爬取等）
OPTIONAL_MODULES: dict[str, str] = {
    "PySide6": "GUI",
    "matplotlib": "loss 曲线",
    "pyvista": "STL 预览",
    "pyvistaqt": "STL 预览（嵌入 GUI）",
    "trimesh": "网格处理",
    "skimage": "图像算法",
    "docx": "读取 .docx 剧本",
    "yt_dlp": "视频站爬取（B 站/优酷/腾讯/爱奇艺）",
}

Check = tuple[str, bool, str]


def _missing(modules: dict[str, str]) -> list[str]:
    return [f"{m}（{use}）" for m, use in modules.items()
            if importlib.util.find_spec(m) is None]


def check_interpreter() -> str:
    return f"{sys.version.split()[0]} · {sys.executable}"


def check_config(cfg, cfg_path: str | Path | None = None) -> str:
    """配置检查：区分「通过 / 通过但有告警 / 失败」三种结果。

    - 校验问题（类型/范围/结构）：抛 RuntimeError，collect_checks 记为 FAIL；
    - 仅未知键等告警：返回以 ⚠ 开头的文本，逐条列出，不阻塞启动。
    """
    where = cfg_path or "cfg.yaml"
    problems = list(cfg.validate(strict=False))
    warns = list(getattr(cfg, "_warnings", []) or [])
    if problems:
        raise RuntimeError(f"{where} 配置校验失败：\n  - "
                           + "\n  - ".join(problems))
    if warns:
        return (f"⚠ {where} · 通过但有 {len(warns)} 项告警：\n  - "
                + "\n  - ".join(warns))
    return f"{where} · 校验通过"


def check_torch() -> str:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        # Windows 上 CPU 版 torch 需要 VC 运行时 14.40+：缺 DLL 时 import 会直接
        # 抛 WinError 1114，能走到这里说明运行时已就绪（tools/fix_vcruntime.py）。
        return (f"torch {torch.__version__} · 设备 cpu · "
                f"线程 {torch.get_num_threads()}")
    return f"torch {torch.__version__} · 设备 {dev}"


def check_memory() -> str:
    """内存管家自检：报告总量/可用量 + 4GB 机器上的建议预算。

    低于 128MB 才算"跑不动"（FAIL）；128-400MB 只提示（用户可能正开着浏览器）。
    """
    import memguard
    st = memguard.system_memory()
    if not st.known:
        return "无法读取系统内存（安装 psutil 可改善；内存管家将不介入）"
    line = memguard.describe_plan()
    if st.available < 128 * memguard.MiB:
        raise RuntimeError(
            f"可用内存仅 {memguard.format_bytes(st.available)}"
            f"/{memguard.format_bytes(st.total)} —— 先关闭浏览器等程序再开始；{line}")
    if st.available < 400 * memguard.MiB:
        return f"⚠ 可用内存偏低（{memguard.format_bytes(st.available)}），" \
               f"建议先关闭其他程序 · {line}"
    return line


def check_ffmpeg() -> str:
    from utils import ffmpeg_bin
    return ffmpeg_bin()


def check_modules() -> str:
    bad = _missing(REQUIRED_MODULES)
    if bad:
        raise RuntimeError("缺少必需依赖：" + "、".join(bad))
    opt = _missing(OPTIONAL_MODULES)
    if opt:
        return "必需依赖齐全；可选缺失：" + "、".join(opt)
    return f"{len(REQUIRED_MODULES) + len(OPTIONAL_MODULES)} 个依赖齐全"


def check_tokenizer(cfg) -> str:
    """分词器是训练产物：新装环境没有它属于正常状态，报提醒而不是失败。"""
    p = cfg.path("data_dir") / "datasets" / "bpe.json"
    if not p.exists():
        return (f"⚠ 尚未训练：{p} 不存在"
                f"（运行 `python main.py --train` 会自动生成）")
    return f"{p.name} · {p.stat().st_size / 1e3:.0f} KB"


def check_weights(cfg) -> str:
    """权重同样是训练产物；没有权重说明还没训练过，不是环境坏了。"""
    d = cfg.path("weights_dir")
    cks = sorted(d.glob("*.pth")) if d.exists() else []
    if not cks:
        return (f"⚠ 尚未训练：{d} 下没有 .pth"
                f"（运行 `python main.py --train` 生成；生成流程会走程序性回退）")
    names = "、".join(f"{c.name}({c.stat().st_size / 1e6:.0f}MB)" for c in cks[:6])
    more = f" 等 {len(cks)} 个" if len(cks) > 6 else ""
    return names + more


def check_dirs(cfg) -> str:
    out: list[str] = []
    for key in ("data_dir", "weights_dir", "projects_dir", "logs_dir"):
        d = cfg.path(key, create=True)
        probe = d / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        out.append(f"{key}={d}")
    return " · ".join(out)


def collect_checks(cfg, cfg_path: str | Path | None = None) -> list[Check]:
    """跑全部检查，返回 [(名称, 通过?, 说明)]；任何异常都被收敛为失败项。"""
    out: list[Check] = []

    def add(name: str, fn) -> None:
        try:
            out.append((name, True, str(fn())))
        except Exception as e:
            out.append((name, False, f"{type(e).__name__}: {e}"))

    add("解释器", check_interpreter)
    add("配置文件", lambda: check_config(cfg, cfg_path))
    add("PyTorch", check_torch)
    add("内存", check_memory)
    add("ffmpeg", check_ffmpeg)
    add("依赖", check_modules)
    add("分词器", lambda: check_tokenizer(cfg))
    add("权重", lambda: check_weights(cfg))
    add("可写目录", lambda: check_dirs(cfg))
    return out


def format_report(checks: list[Check]) -> str:
    lines = ["=== Nodus 自检 ===", ""]
    for name, ok, msg in checks:
        lines.append(f"[{'OK  ' if ok else 'FAIL'}] {name}: {msg}")
    n_fail = sum(0 if ok else 1 for _, ok, _ in checks)
    n_warn = sum(1 for _, ok, msg in checks if ok and "⚠" in msg)
    lines += ["", "全部通过 ✔" if not n_fail else f"存在 {n_fail} 项问题 ✖"]
    if n_warn:
        lines.append(f"另有 {n_warn} 项提醒（不阻塞启动，通常是「尚未训练」）。")
    lines.append("提示：CPU 版 PyTorch 报 WinError 1114 时运行 "
                 "`python tools/fix_vcruntime.py` 修复 VC 运行时。")
    return "\n".join(lines)
