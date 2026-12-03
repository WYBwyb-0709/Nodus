"""logutil.py — 统一滚动文件日志（仅标准库）。

从 `utils.py` 拆出来，避免 GUI / Web 服务为了写一行日志就 import
torch / numpy。子进程仍然可以 `from utils import setup_logging`，
utils 会 re-export 这里的实现。
"""
from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

ROOT = Path(__file__).resolve().parent

_LOG_FILES: dict[str, Path] = {}


def setup_logging(name: str = "nodus", log_dir: str | Path | None = None,
                  level: str | int = "INFO", console: bool = True) -> logging.Logger:
    """配置一个带滚动文件输出的 logger，返回它（H9）。

    GUI/子进程场景下 stdout 经常被丢弃；训练崩溃后 Queue 里的日志也会一起
    消失，只有落盘的文件能用于事后排查。重复调用同一 name 是幂等的。

    日志文件：<log_dir>/<name>.log（8MB × 3 滚动），默认 log_dir = ./logs。
    """
    logger = logging.getLogger(name)
    level_no = getattr(logging, str(level).upper(), logging.INFO) \
        if isinstance(level, str) else int(level)
    logger.setLevel(level_no)
    if getattr(logger, "_nodus_ready", False):
        return logger
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    try:
        d = Path(log_dir) if log_dir else (ROOT / "logs")
        d.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(d / f"{name}.log", maxBytes=8 << 20,
                                                  backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        _LOG_FILES[name] = d / f"{name}.log"
    except OSError:
        pass
    if console:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    logger._nodus_ready = True  # type: ignore[attr-defined]
    return logger


def log_file(name: str = "nodus") -> Path | None:
    """setup_logging 实际使用的日志文件路径（供界面显示）。"""
    return _LOG_FILES.get(name)
