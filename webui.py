"""webui.py — 浏览器图形界面（本地 Web UI，零第三方 Web 依赖）。

设计目标
--------
* 比 Qt 界面更自由地排版 / 动画，同时不把 PySide6 拉进常驻内存；
* 本机 3GB 内存机器：服务和浏览器都尽量轻，训练/生成仍然走独立子进程；
* 复用现有 IPC（Manager 共享状态 + Queue 事件），不改变训练/生成内核；
* 只绑定 127.0.0.1，写操作需要一次性 token（防本地网页 CSRF）。

启动
----
    python main.py                 # 默认：Web UI + 自动打开浏览器
    python main.py --qt            # 旧 Qt 界面
    python webui.py --port 8765    # 单独启动

HTTP API 见 README 的“Web GUI”一节。SSE 端点 /api/events 推送状态与日志。
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import mimetypes
import multiprocessing as mp
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from collections import deque
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, quote, unquote, urlparse

import yaml

import ipc
import memguard
from cfg import (DEFAULTS, ConfigError, cfg_summary, load_cfg, save_cfg,
                 unknown_keys, validate)
from gates import REVIEW_STAGES, ReviewGate, normalize_stages
from ipc import Event, Message, make_shared_state, push_feedback
from logutil import setup_logging
from styles import STYLE_NAMES

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
APP = "Nodus——filmaker"
VERSION = "v15"
MAX_BODY = 8 << 20
MAX_LOGS = 6000
MAX_LOG_BYTES = 4 << 20              # 日志总量上限；单条再长也不至于吃满内存
MAX_LOSS_POINTS = 4000
MAX_PREVIEW_TEXT = 400_000
MAX_LOG_CHARS = 8192
MAX_FEEDBACK_CHARS = 8192
MAX_REVIEW_CHARS = 8192
MAX_THUMB_CACHE = 200
MAX_THUMB_T = 600.0
MAX_SSE_CLIENTS = 8
SSE_WRITE_TIMEOUT = 30.0
TRAIN_STAGES = ("llm", "optimizer", "text2shape", "motion", "physics",
                "render", "sr", "interp", "audio", "edit", "color")
TRAIN_LABELS = {
    "llm": "语言模型", "optimizer": "剧本优化器", "text2shape": "文本转 3D",
    "motion": "动作生成", "physics": "物理仿真", "render": "高斯渲染",
    "sr": "超分辨率", "interp": "插帧", "audio": "音频合成",
    "edit": "剪辑决策", "color": "调色 LUT",
}
STAGE_ORDER = {name: i for i, name in enumerate(TRAIN_STAGES)}
_NAME_BAD = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_WIN_RESERVED = re.compile(
    r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)
_FLAGS = ({"creationflags": 0x08000000} if os.name == "nt" else {})
_FFMPEG: str | None | bool = False


def _is_loopback_host(host: str) -> bool:
    """Web UI 只允许回环地址；返回 True 才允许监听。"""
    text = str(host or "").strip().strip("[]").lower()
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _host_allowed(host_header: str, port: int) -> bool:
    """校验 Host/Origin 的 authority，挡住 DNS rebinding。

    浏览器访问 127.0.0.1 时 Host 必然带端口；攻击者域名即使解析到
    127.0.0.1，Host 仍是攻击者域名，这里直接拒绝。
    """
    raw = str(host_header or "").strip().lower()
    if not raw:
        return False
    if raw.startswith("["):
        host, _, rest = raw[1:].partition("]")
        rest = rest.lstrip(":")
    else:
        host, _, rest = raw.partition(":")
    if host not in ("127.0.0.1", "localhost", "::1"):
        return False
    try:
        want = int(port)
    except (TypeError, ValueError):
        return False
    if want == 80:
        return rest in ("", "80")
    return rest == str(want)


def _shape_problems(user: dict, base: dict | None = None,
                    prefix: str = "") -> list[str]:
    """校验 YAML 的“形状”：默认是映射的段不能被 null/列表替代。

    `validate()` 只检查已知数值/枚举叶子；`gen: null` 能把整个 Web 服务
    变成 500，所以在写盘前单独挡住结构错误。
    """
    base = DEFAULTS if base is None else base
    out: list[str] = []
    if not isinstance(user, dict):
        return ["顶层应为键值映射"]
    for key, value in user.items():
        if key not in base:
            continue
        path = f"{prefix}{key}"
        expected = base[key]
        if isinstance(expected, dict):
            if not isinstance(value, dict):
                out.append(f"{path} 应为键值映射（当前为 {type(value).__name__}）")
            else:
                out.extend(_shape_problems(value, expected, path + "."))
        elif value is None and expected is not None:
            out.append(f"{path} 不能为空")
        elif isinstance(expected, list) and not isinstance(value, list):
            out.append(f"{path} 应为列表（当前为 {type(value).__name__}）")
    return out


# ---------------------------------------------------------------- 小工具

def safe_project(name: Any) -> str:
    """项目名 -> 安全目录名（允许中文，拒绝路径分隔符/控制字符）。"""
    text = str(name or "default").strip()
    text = _NAME_BAD.sub("_", text).strip(". ")[:64]
    if _WIN_RESERVED.match(text):
        text = ("_" + text)[:64]
    return text or "default"


def _now() -> float:
    return time.time()


def _clamp_int(v: Any, lo: int, hi: int, default: int) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _get_dotted(data: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _fmt_ago(ts: float) -> str:
    if not ts:
        return ""
    delta = max(0, int(_now() - ts))
    if delta < 60:
        return f"{delta} 秒前"
    if delta < 3600:
        return f"{delta // 60} 分钟前"
    if delta < 86400:
        return f"{delta // 3600} 小时前"
    return f"{delta // 86400} 天前"


def _ffmpeg_bin() -> str | None:
    """轻量 ffmpeg 探测（不 import utils，避免把 torch 拉进 Web 服务）。"""
    global _FFMPEG
    if _FFMPEG is not False:
        return _FFMPEG or None
    for env in ("NODUS_FFMPEG", "FFMPEG_BIN"):
        p = os.environ.get(env)
        if p and Path(p).is_file():
            _FFMPEG = str(Path(p))
            return _FFMPEG
    found = shutil.which("ffmpeg")
    if found:
        _FFMPEG = found
        return found
    try:
        import imageio_ffmpeg  # type: ignore
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            _FFMPEG = exe
            return exe
    except Exception:
        pass
    _FFMPEG = None
    return None


class ApiError(RuntimeError):
    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status = status
        self.message = message
        self.extra = extra


# ---------------------------------------------------------------- 子进程入口
# 必须是模块级函数：Windows spawn 需要可 pickle。这里包一层，让 Web 服务
# 父进程不 import train/gen（否则 torch 会常驻 Web 服务内存）。

def _train_worker(cfg_path: str | None, logq, shared) -> None:
    from train import run_training_process
    run_training_process(cfg_path, logq, shared)


def _gen_worker(cfg_path: str | None, project: str, raw_script: str,
                logq, shared) -> None:
    from gen import run_generation_process
    run_generation_process(cfg_path, project, raw_script, logq, shared)


def _crawl_worker(cfg_path: str | None, keywords: list[str],
                  sources: list[str] | None, assets: bool, limit: int,
                  logq, shared) -> None:
    """在子进程里跑爬虫（stdlib + crawl 模块；不 import torch）。"""
    def log(text: str) -> None:
        logging.getLogger("crawl").info(text)
        logq.put(Message.event(Event.LOG, text=f"[crawl] {text}"))

    def should_stop() -> bool:
        try:
            return bool(shared.get("crawl_stop", False))
        except Exception:
            return False

    try:
        from crawl import crawl_assets, search_and_download
        from logutil import setup_logging as setup
        cfg = load_cfg(cfg_path)
        setup("crawl", cfg.path("logs_dir", create=True))
        crawl_cfg = dict(cfg.train.to_dict().get("crawl") or {})
        out = cfg.path("data_dir", create=True) / ("assets" if assets else "raw")
        if assets:
            paths = crawl_assets(keywords, out, sources=sources, limit=limit,
                                 log=log, should_stop=should_stop,
                                 crawl_cfg=crawl_cfg)
        else:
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


# ---------------------------------------------------------------- 设置字段

SETTINGS_FIELDS: list[dict[str, Any]] = []


def _field(section: str, key: str, label: str, kind: str = "str",
           hint: str = "", **extra: Any) -> None:
    SETTINGS_FIELDS.append({"section": section, "key": key, "label": label,
                            "kind": kind, "hint": hint, **extra})


def _build_fields() -> None:
    if SETTINGS_FIELDS:
        return
    _field("生成", "gen.resolution", "成片分辨率", "pair", "宽 × 高")
    _field("生成", "gen.render_res", "渲染分辨率", "pair", "低内存机器可单独降渲染分辨率")
    _field("生成", "gen.fps", "帧率", "int")
    _field("生成", "gen.style", "默认风格", "style")
    _field("生成", "gen.max_tier", "自适应最高档位", "enum",
           "按可用内存自动封顶", choices=["1080p", "2K", "4K", "8K", "16K"])
    _field("生成", "gen.adaptive_resolution", "按内存自适应分辨率", "bool")
    _field("生成", "gen.sr_stages", "超分级联倍率", "list_int", "如 4, 8")
    _field("生成", "gen.use_interp", "启用插帧", "bool")
    _field("生成", "gen.interp_ratio", "插帧倍率", "int")
    _field("生成", "gen.flow_steps", "Flow 采样步数", "int")
    _field("生成", "gen.crf", "编码质量 CRF", "int", "越小越清晰、文件越大")
    _field("生成", "gen.codec", "视频编码器", "enum",
           "h264 可直接在浏览器播放；h265 更小但多数浏览器不支持",
           choices=["h264", "h265"])
    _field("生成", "gen.long_mode", "长片模式（分段续跑）", "bool")
    _field("生成", "gen.segment_minutes", "分段时长（分钟）", "float")
    _field("生成", "gen.max_hours", "最长生成时长（小时）", "float")
    _field("生成", "gen.checkpoint_interval", "检查点间隔（秒）", "int")
    _field("生成", "gen.res_budget", "分辨率预算（GB）", "float", "0 = 按内存自动")

    _field("训练", "train.batch_size", "batch size", "int")
    _field("训练", "train.lr", "学习率", "float")
    _field("训练", "train.weight_decay", "weight decay", "float")
    _field("训练", "train.grad_clip", "梯度裁剪", "float")
    _field("训练", "train.warmup_steps", "warmup steps", "int")
    _field("训练", "train.num_workers", "DataLoader workers", "int")
    _field("训练", "train.amp", "混合精度 AMP", "bool")
    _field("训练", "train.retrain", "忽略已有权重、强制重训", "bool")
    for name in TRAIN_STAGES:
        _field("训练轮数", f"train.epochs.{name}",
               f"{TRAIN_LABELS.get(name, name)} · {name}", "int")

    _field("内存", "system.mem_limit_gb", "任务内存硬上限（GB）", "float",
           "0 = 按物理内存自动；3GB 机器可设 2.2")
    _field("内存", "system.reserve_ratio", "给系统保留的比例", "float",
           "0.05–0.6，默认 0.25")
    _field("内存", "system.max_workers", "DataLoader workers 上限", "int")
    _field("内存", "system.guard", "运行期内存巡检", "bool")
    _field("内存", "system.guard_interval_s", "巡检间隔（秒）", "float")
    _field("内存", "system.auto_downscale", "按预算自动降 batch / 分辨率", "bool")

    _field("爬取", "train.crawl.keywords", "默认关键词", "list_str")
    _field("爬取", "train.crawl.sources", "视频来源", "list_str",
           "bilibili / youku / tencent / iqiyi")
    _field("爬取", "train.crawl.asset_sources", "素材来源", "list_str",
           "bing / baidu / sogou / xiaohongshu / douyin")
    _field("爬取", "train.crawl.max_videos_per_keyword", "每关键词上限", "int")
    _field("爬取", "train.crawl.min_duration", "最短时长（秒）", "int")
    _field("爬取", "train.crawl.min_height", "最低分辨率（高）", "int")
    _field("爬取", "train.crawl.min_interval", "每主机请求间隔（秒）", "float")
    _field("爬取", "train.crawl.retries", "重试次数", "int")
    _field("爬取", "train.crawl.timeout", "请求超时（秒）", "float")
    _field("爬取", "train.crawl.min_interval_hours", "增量爬取间隔（小时）", "float")
    _field("爬取", "train.crawl.respect_robots", "遵守 robots.txt", "bool")
    _field("爬取", "train.crawl.force", "忽略增量间隔、强制重爬", "bool")
    _field("爬取", "train.crawl.proxies", "代理池", "list_str",
           "http://127.0.0.1:7890, ...")
    _field("爬取", "train.crawl.quota.max_items", "配额：条目上限（0=不限）", "int")
    _field("爬取", "train.crawl.quota.max_gb", "配额：磁盘上限（GB，0=不限）", "float")
    _field("爬取", "train.crawl.quota.max_minutes", "配额：耗时上限（分钟，0=不限）", "float")

    for key, label in (("data_dir", "数据目录"), ("weights_dir", "权重目录"),
                       ("projects_dir", "项目目录"), ("logs_dir", "日志目录")):
        _field("路径", key, label, "path")
    # 范围提示（仅用于前端展示，最终仍由 cfg.set/validate 把关）
    from cfg import NUM_RANGES
    for f in SETTINGS_FIELDS:
        rng = NUM_RANGES.get(f["key"])
        if rng:
            f["min"], f["max"] = rng


FIELD_BY_KEY: dict[str, dict] = {}
_build_fields()
for _f in SETTINGS_FIELDS:
    FIELD_BY_KEY[_f["key"]] = _f


def _coerce_field(field: dict, value: Any) -> Any:
    kind = field["kind"]
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on", "是")
        return bool(value)
    if kind in ("int", "float"):
        if isinstance(value, bool) or value is None or str(value).strip() == "":
            raise ApiError(400, f"{field['label']} 需要数值")
        try:
            n = float(value)
        except (TypeError, ValueError) as e:
            raise ApiError(400, f"{field['label']} 不是数值：{value!r}") from e
        if kind == "int":
            if abs(n - round(n)) > 1e-6:
                raise ApiError(400, f"{field['label']} 需要整数")
            return int(round(n))
        return n
    if kind == "pair":
        if isinstance(value, str):
            parts = re.split(r"[,x×*\s]+", value.strip())
            value = [p for p in parts if p]
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ApiError(400, f"{field['label']} 需要 [宽, 高]")
        try:
            pair = [int(value[0]), int(value[1])]
        except (TypeError, ValueError) as e:
            raise ApiError(400, f"{field['label']} 需要两个整数") from e
        if min(pair) <= 0:
            raise ApiError(400, f"{field['label']} 必须为正整数")
        return pair
    if kind in ("list_int", "list_str"):
        if isinstance(value, str):
            value = [p for p in re.split(r"[,，、\s]+", value.strip()) if p]
        if not isinstance(value, (list, tuple)):
            raise ApiError(400, f"{field['label']} 需要列表")
        if kind == "list_int":
            try:
                out = [int(x) for x in value]
            except (TypeError, ValueError) as e:
                raise ApiError(400, f"{field['label']} 需要整数列表") from e
            if not out or min(out) <= 0:
                raise ApiError(400, f"{field['label']} 需要正整数列表")
            return out
        return [str(x).strip() for x in value if str(x).strip()]
    if kind in ("style", "enum"):
        text = str(value)
        choices = field.get("choices")
        if kind == "style":
            choices = STYLE_NAMES
        if choices and text not in choices:
            raise ApiError(400, f"{field['label']} 不是允许值：{text!r}")
        return text
    if kind == "path":
        text = str(value or "").strip()
        if not text:
            raise ApiError(400, f"{field['label']} 不能为空")
        return text
    return str(value)


# ---------------------------------------------------------------- 控制器

class WebController:
    """Web UI 的进程/配置/事件控制器。

    与 Qt 的 MainWindow 对等，但不依赖 PySide6。事件泵只做轻量转换，
    训练/生成/爬取在独立进程里跑；Web 服务本身不 import torch。
    """

    def __init__(self, cfg_path: str | None = None, host: str = "127.0.0.1",
                 port: int = 8765):
        self.cfg_path = str(Path(cfg_path).resolve()) if cfg_path else str(ROOT / "cfg.yaml")
        self.cfg = load_cfg(self.cfg_path)
        self.host = host
        self.port = port
        self.token = secrets.token_urlsafe(24)
        self.started_at = _now()
        self.httpd: ThreadingHTTPServer | None = None
        self._closed = False
        self._lock = threading.RLock()
        self._dirty = threading.Event()
        self._stop = threading.Event()
        self._stop_requested = False

        self.ctx = mp.get_context("spawn")
        self.manager = self.ctx.Manager()
        self.shared = make_shared_state(self.manager)
        self.shared["gui_attached"] = True          # Web UI 也是审阅端
        self.shared["crawl_running"] = False
        self.shared["crawl_stop"] = False
        self.shared["review_stages"] = list(self.cfg.gen.get("review_stages") or [])
        self.shared["style"] = str(self.cfg.gen.get("style", "写实"))
        self.shared["review_timeout_s"] = 0.0
        self.logq = self.manager.Queue()

        self.logs: deque[dict] = deque()
        self.log_bytes = 0
        self.log_seq = 0
        self.procs: dict[str, mp.Process | None] = {"train": None, "gen": None, "crawl": None}
        # 启动/回收/终止都拿这把锁：避免并发 POST 拉起两个训练进程，
        # 也避免强制停止时误杀后来启动的新进程。
        self._proc_lock = threading.RLock()
        self._sse_slots = threading.BoundedSemaphore(MAX_SSE_CLIENTS)
        self.started: dict[str, float] = {}
        self.last_exit: dict[str, dict] = {}
        self.stopping: set[str] = set()
        self.loss: dict[str, list[tuple[int, float]]] = {}
        self.epochs: dict[str, dict] = {}
        self.train_model = ""
        self.train_pending: list[str] = []
        self.train_done = False
        self.gen_meta: dict[str, Any] = {}
        self.script_json: dict | None = None
        self.movie_path = ""
        self.movie_ts = 0.0
        self.pending_review: dict | None = None
        self.review_history: deque[dict] = deque(maxlen=40)
        self.assets: deque[dict] = deque(maxlen=80)
        self.res_plan = ""
        self.check_state: dict[str, Any] = {"running": False, "report": "", "ok": None,
                                            "ts": 0.0, "error": ""}
        self._projects_cache: tuple[float, list[dict]] = (0.0, [])
        self._assets_cache: tuple[float, tuple | None, list[dict]] = (0.0, None, [])
        self._crawl_cache: tuple[float, dict] = (0.0, {})
        # 缩略图生成串行化：3GB 机器上并发拉起多个 ffmpeg 会直接换页。
        self._thumb_lock = threading.Lock()

        try:
            self.logger = setup_logging("web", self.cfg.path("logs_dir", create=True),
                                        console=False)
        except Exception:
            self.logger = logging.getLogger("web")
        self._append_log("[web] Web 服务启动 · 审阅端已接管", source="web")
        for warning in getattr(self.cfg, "_warnings", []) or []:
            self._append_log(f"[cfg] {warning}", source="cfg", level="warn")

        self._pump = threading.Thread(target=self._pump_loop, name="nodus-web-pump",
                                      daemon=True)
        self._pump.start()

    # ---- 共享状态读写（Manager 随时可能被关闭）

    def _shared_get(self, key: str, default: Any = None) -> Any:
        try:
            return self.shared.get(key, default)
        except Exception:
            return default

    def _shared_set(self, key: str, value: Any) -> None:
        try:
            self.shared[key] = value
        except Exception:
            pass

    # ---- 日志

    def _append_log(self, text: str, source: str | None = None,
                    level: str = "info") -> None:
        text = str(text)
        if text.endswith("\n"):
            text = text.rstrip("\n")
        if len(text) > MAX_LOG_CHARS:
            text = text[:MAX_LOG_CHARS] + f" …（截断，原长 {len(text)} 字符）"
        if source is None:
            m = re.match(r"\[(train|gen|crawl|gates|mem|cfg|gui|web|proc|review)\]",
                         text)
            source = m.group(1) if m else "system"
        with self._lock:
            self.log_seq += 1
            item = {"seq": self.log_seq, "ts": _now(), "text": text,
                    "source": source, "level": level}
            self.logs.append(item)
            self.log_bytes += len(text)
            while self.logs and (len(self.logs) > MAX_LOGS or
                                 self.log_bytes > MAX_LOG_BYTES):
                old = self.logs.popleft()
                self.log_bytes -= len(old.get("text", ""))
            self.log_bytes = max(0, self.log_bytes)
        try:
            if level in ("error", "warn"):
                self.logger.warning(text) if level == "warn" else self.logger.error(text)
            else:
                self.logger.info(text)
        except Exception:
            pass
        self._dirty.set()

    # ---- 事件泵

    def _pump_loop(self) -> None:
        while not self._stop.wait(0.08):
            try:
                msgs = ipc.drain_queue(self.logq, limit=500)
            except Exception:
                msgs = []
            for msg in msgs:
                try:
                    self._handle(msg)
                except Exception:
                    self._append_log("[web] 处理子进程事件失败：\n"
                                     + traceback.format_exc(), source="web",
                                     level="error")
            try:
                self._reap()
            except Exception:
                self._append_log("[web] 回收子进程失败：\n"
                                 + traceback.format_exc(), source="web",
                                 level="error")
            if msgs:
                self._dirty.set()

    def _handle(self, msg: Message) -> None:
        kind = getattr(msg, "kind", "")
        p = getattr(msg, "payload", None) or {}
        if kind == Event.LOG.value:
            self._append_log(str(p.get("text", "")))
        elif kind == Event.ERROR.value:
            self._append_log(str(p.get("text", "")), level="error")
        elif kind == Event.LOSS.value:
            try:
                model = str(p.get("model", "?"))
                step = int(p.get("step", 0))
                loss = float(p.get("loss", 0.0))
            except (TypeError, ValueError):
                return
            with self._lock:
                arr = self.loss.setdefault(model, [])
                if arr and arr[-1][0] == step:
                    arr[-1] = (step, loss)
                else:
                    arr.append((step, loss))
                if len(arr) > MAX_LOSS_POINTS:
                    del arr[:len(arr) - MAX_LOSS_POINTS]
            self._dirty.set()
        elif kind == Event.TRAIN_STATE.value:
            model = str(p.get("model", ""))
            with self._lock:
                self.train_model = model
                self.train_done = False
            self._shared_set("current_model", model)
            self._append_log(f"[train] 进入阶段：{model}（{TRAIN_LABELS.get(model, '')}）")
        elif kind == Event.GEN_PROGRESS.value:
            try:
                frac = float(p.get("frac", 0.0))
            except (TypeError, ValueError):
                frac = 0.0
            self._shared_set("gen_progress", frac)
            self._dirty.set()
        elif kind == Event.SCRIPT_JSON.value:
            script = p.get("script")
            if isinstance(script, dict):
                with self._lock:
                    self.script_json = script
                self._dirty.set()
        elif kind == Event.ASSET_READY.value:
            path = str(p.get("path", ""))
            item = {"kind": str(p.get("kind", "")),
                    "name": str(p.get("name", "")), "path": path,
                    "ts": _now()}
            with self._lock:
                if not any(a.get("path") == path for a in self.assets):
                    self.assets.appendleft(item)
            self._append_log(f"[gen] 资产就绪：{item['kind']}/{item['name']}")
        elif kind == Event.REVIEW_REQUEST.value:
            payload = dict(p)
            text = _get_dotted(payload, "preview.text", "")
            if isinstance(text, str) and len(text) > MAX_PREVIEW_TEXT:
                payload["preview"] = dict(payload.get("preview") or {})
                payload["preview"]["text"] = text[:MAX_PREVIEW_TEXT] + "\n…（预览过长，已截断）"
            with self._lock:
                old = self.pending_review
                self.pending_review = payload
                replaced = bool(old) and str((old or {}).get("request_id", "")) != \
                    str(payload.get("request_id", ""))
            if replaced:
                self._append_log(
                    "[review] 收到新的审阅请求，替换了尚未处理的上一轮请求",
                    source="review", level="warn")
            self._append_log(f"[review] 等待审阅：{p.get('stage', '')} "
                             f"第 {p.get('round', 1)} 轮", source="review",
                             level="warn")
            self._dirty.set()
        elif kind == Event.MOVIE_DONE.value:
            path = str(p.get("path", ""))
            with self._lock:
                self.movie_path = path
                self.movie_ts = _now()
            self._shared_set("gen_progress", 1.0)
            self._append_log(f"[gen] 成片完成：{path}")
            self._dirty.set()
        elif kind == "gen_paused":
            # P0：暂停不是完成——不置进度 1.0、不显示成片，只提示已暂停且可恢复
            self._append_log(
                f"[gen] 已暂停：保留 {p.get('segments', 0)} 个分段、帧 "
                f"{p.get('frame', 0)}；未封装成片，可从检查点恢复",
                source="gen", level="warn")
            with self._lock:
                self.pending_review = None
            self._dirty.set()
        elif kind == Event.AWAIT_FEEDBACK.value:
            self._append_log(f"[review] 等待反馈：{p.get('text', '')}",
                             source="review")
        else:
            self._append_log(f"[web] 未识别事件 {kind}: {p}")

        # 从日志里补训练进度（epoch x/y）
        if kind in (Event.LOG.value, Event.ERROR.value):
            text = str(p.get("text", ""))
            m = re.match(r"\[(llm|optimizer|text2shape|motion|physics|render|"
                         r"sr|interp|audio|edit|color)\] epoch (\d+)/(\d+)"
                         r"(?:.*?loss=([\d.]+))?", text)
            if m:
                model, cur, total, loss = m.groups()
                with self._lock:
                    self.epochs[model] = {"epoch": int(cur), "total": int(total),
                                          "loss": float(loss) if loss else None,
                                          "ts": _now()}
                self._dirty.set()
            elif text.startswith("[train] 待训练阶段："):
                names = text.split("：", 1)[-1].strip()
                with self._lock:
                    self.train_pending = [] if names in ("", "-") else \
                        [x.strip() for x in names.split(",") if x.strip()]
            elif text.startswith("[train] 全部完成"):
                with self._lock:
                    self.train_done = True
                    self.train_model = ""

    # ---- 进程回收/停止

    def _alive(self, kind: str) -> bool:
        proc = self.procs.get(kind)
        try:
            return bool(proc is not None and proc.is_alive())
        except Exception:
            return False

    def _reap(self) -> None:
        with self._proc_lock:
            kinds = list(self.procs)
        for kind in kinds:
            with self._proc_lock:
                proc = self.procs.get(kind)
            if proc is None:
                continue
            try:
                alive = proc.is_alive()
            except Exception:
                alive = False
            if alive:
                continue
            try:
                code = proc.exitcode
            except Exception:
                code = None
            with self._proc_lock:
                if self.procs.get(kind) is not proc:
                    # 已经换成了新进程：旧进程的回收不能清掉新进程的状态。
                    continue
                with self._lock:
                    self.procs[kind] = None
                    self.stopping.discard(kind)
                    self.last_exit[kind] = {"code": code, "ts": _now()}
            try:
                proc.close()
            except Exception:
                pass
            if code not in (0, None):
                self._append_log(f"[proc] {kind} 进程异常退出（exitcode={code}）",
                                 source="proc", level="error")
            else:
                self._append_log(f"[proc] {kind} 进程已结束（exitcode={code}）",
                                 source="proc")
            if kind == "gen":
                self._shared_set("gen_running", False)
                with self._lock:
                    if self.pending_review is not None:
                        self.pending_review = None
                        self._append_log("[review] 生成进程已退出，待审阅请求失效",
                                         source="review", level="warn")
            elif kind == "train":
                self._shared_set("train_running", False)
                if code == 0:
                    with self._lock:
                        self.train_done = True
                        self.train_model = ""
            elif kind == "crawl":
                self._shared_set("crawl_running", False)
            self._dirty.set()

    def _terminate(self, kind: str, proc=None) -> None:
        if proc is None:
            with self._proc_lock:
                proc = self.procs.get(kind)
        if proc is None:
            return
        # 只操作调用方捕获的那个进程对象；即使期间启动了新进程也不会误杀。
        try:
            if proc.is_alive():
                proc.join(0.8)
            if proc.is_alive():
                self._append_log(f"[proc] 强制结束 {kind}（terminate）",
                                 source="proc", level="warn")
                proc.terminate()
                proc.join(2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(2.0)
        except Exception as e:
            self._append_log(f"[proc] 结束 {kind} 失败：{e}", source="proc",
                             level="error")
        self._reap()

    def _preflight(self, what: str, force: bool) -> dict:
        st = memguard.system_memory()
        cfg_train = self.cfg.train
        budget = memguard.compute_budget(
            st.total, st.available,
            cfg_workers=int(cfg_train.get("num_workers", 2) or 0),
            cfg_batch=int(cfg_train.get("batch_size", 4) or 1),
            mem_limit_gb=float(self.cfg.get("system", {}).get("mem_limit_gb", 0.0) or 0.0),
            reserve_ratio=float(self.cfg.get("system", {}).get("reserve_ratio", 0.25) or 0.25),
            max_workers=int(self.cfg.get("system", {}).get("max_workers", 2) or 0),
        )
        reasons: list[str] = []
        if st.known and budget.level == "critical":
            reasons.append(
                f"当前可用内存只有 {memguard.format_bytes(st.available)}"
                f"（总 {memguard.format_bytes(st.total)}），"
                f"启动{what}可能让电脑变卡或触发换页。")
        for other, label in (("train", "训练"), ("gen", "生成")):
            if other != what and self._alive(other):
                reasons.append(f"{label}进程仍在运行；同时跑两个内存大户风险很高。")
        if reasons and not force:
            return {"ok": False, "confirm": True, "title": f"内存不足：仍要{what}？",
                    "reasons": reasons,
                    "memory": {**st.as_dict(), "known": st.known},
                    "budget": budget.as_dict()}
        return {"ok": True, "memory": {**st.as_dict(), "known": st.known},
                "budget": budget.as_dict()}

    def _spawn(self, kind: str, target: Callable, args: tuple, name: str) -> dict:
        with self._proc_lock:
            if self._alive(kind):
                raise ApiError(409, f"{kind} 已在运行")
            self._reap()
            try:
                proc = self.ctx.Process(target=target, args=args, name=name,
                                        daemon=False)
                proc.start()
            except Exception as e:
                self._append_log(f"[proc] 启动 {kind} 失败：{type(e).__name__}: {e}\n"
                                 + traceback.format_exc(), source="proc", level="error")
                raise ApiError(500, f"启动{kind}进程失败：{e}") from e
            self.procs[kind] = proc
            self.started[kind] = _now()
            self.stopping.discard(kind)
            self.last_exit.pop(kind, None)
            self._append_log(f"[proc] {kind} 已启动 pid={proc.pid}", source="proc")
            self._dirty.set()
            return {"pid": proc.pid, "started": self.started[kind]}

    def _stop(self, kind: str, force: bool) -> dict:
        if kind == "train":
            self._shared_set("train_stop", True)
        elif kind == "gen":
            # 停止 = 终止并保留已产出的分段；不要与「暂停（可恢复）」混同。
            self._shared_set("gen_abort", True)
        elif kind == "crawl":
            self._shared_set("crawl_stop", True)
        with self._proc_lock:
            proc = self.procs.get(kind)
            alive = bool(proc is not None and proc.is_alive())
            if not alive:
                return {"ok": True, "message": f"{kind} 未在运行"}
            self.stopping.add(kind)
        if force:
            threading.Thread(target=self._terminate, args=(kind, proc),
                             name=f"nodus-web-stop-{kind}", daemon=True).start()
            self._append_log(f"[proc] 强制停止 {kind} …", source="proc",
                             level="warn")
        else:
            self._append_log(f"[proc] 已请求停止 {kind}（等待安全退出）",
                             source="proc", level="warn")
            if kind == "gen":
                # 非 force：给一个明确的超时升级路径，避免进程卡在长渲染上不退出
                threading.Thread(target=self._escalate_stop, args=(kind, proc),
                                 name="nodus-web-stop-escalate",
                                 daemon=True).start()
        self._dirty.set()
        return {"ok": True, "stopping": True, "force": force}

    STOP_ESCALATE_S = 30.0

    def _escalate_stop(self, kind: str, proc) -> None:
        """非 force 停止的超时升级：超过阈值仍未退出则强制终止。"""
        try:
            timeout = max(1.0, float(self.STOP_ESCALATE_S))
        except (TypeError, ValueError):
            timeout = 30.0
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if not proc.is_alive():
                    return
            except Exception:
                return
            time.sleep(0.2)
        try:
            if proc.is_alive():
                self._append_log(
                    f"[proc] {kind} 未在 {timeout:.0f}s 内安全退出，升级为强制终止",
                    source="proc", level="warn")
                self._terminate(kind, proc)
        except Exception as e:
            self._append_log(f"[proc] 停止升级失败：{e}", source="proc",
                             level="error")

    # ---- 训练

    def start_training(self, force: bool = False) -> dict:
        if self._alive("train"):
            raise ApiError(409, "训练已在运行")
        pre = self._preflight("训练", force)
        if not pre.get("ok"):
            raise ApiError(409, pre.pop("title", "需要确认"), **pre)
        self.cfg = load_cfg(self.cfg_path)
        self._shared_set("train_stop", False)
        self._shared_set("retrain", bool(self.cfg.train.get("retrain", False)))
        memguard.release_caches()
        self._shared_set("train_running", True)
        try:
            info = self._spawn("train", _train_worker,
                               (self.cfg_path, self.logq, self.shared), "nodus-train")
        except Exception:
            self._shared_set("train_running", False)
            raise
        self._append_log("[train] 训练进程启动", source="train")
        return {"ok": True, **info}

    def stop_training(self, force: bool = False) -> dict:
        return self._stop("train", force)

    # ---- 生成

    def start_generation(self, project: str, script: str, style: str = "",
                         review_stages: list[str] | None = None,
                         force: bool = False, resume: bool = False,
                         resume_from: str = "") -> dict:
        if self._alive("gen"):
            raise ApiError(409, "生成已在运行")
        script = str(script or "").strip()
        if not script:
            raise ApiError(400, "剧本为空：请先输入或导入剧本")
        project = safe_project(project)
        style = str(style or self.cfg.gen.get("style", "写实")).strip()
        if style not in STYLE_NAMES:
            raise ApiError(400, f"未知风格：{style!r}")
        if review_stages is not None:
            stages = normalize_stages(review_stages)
        else:
            stages = normalize_stages(self.cfg.gen.get("review_stages") or [])
        pre = self._preflight("生成", force)
        if not pre.get("ok"):
            raise ApiError(409, pre.pop("title", "需要确认"), **pre)

        self.cfg = load_cfg(self.cfg_path)
        # 把本次选择写回配置：下次打开页面仍记得审阅环节/风格
        try:
            self.cfg.set("gen.review_stages", stages)
            self.cfg.set("gen.style", style)
            save_cfg(self.cfg, self.cfg_path)
        except (ConfigError, OSError) as e:
            raise ApiError(400, f"保存生成设置失败：{e}") from e
        if self._alive("train"):
            self._append_log("[gen] 警告：训练进程仍在运行，内存可能吃紧",
                             source="gen", level="warn")
        memguard.release_caches()
        pdir = self.cfg.path("projects_dir", create=True) / project
        (pdir / "output").mkdir(parents=True, exist_ok=True)
        (pdir / "assets" / "characters").mkdir(parents=True, exist_ok=True)
        (pdir / "assets" / "scenes").mkdir(parents=True, exist_ok=True)
        (pdir / "checkpoints").mkdir(parents=True, exist_ok=True)
        try:
            (pdir / "raw_script.txt").write_text(script, encoding="utf-8")
        except OSError as e:
            raise ApiError(500, f"剧本写入失败：{e}") from e

        self._shared_set("project", project)
        self._shared_set("style", style)
        self._shared_set("review_stages", stages)
        self._shared_set("gen_pause", False)
        self._shared_set("gen_abort", False)
        self._shared_set("gen_progress", 0.0)
        self._shared_set("review_timeout_s", 0.0)
        self._shared_set("gen_resume_from", str(resume_from or ""))
        self._shared_set("gen_running", True)
        with self._lock:
            self.gen_meta = {"project": project, "style": style,
                             "started": _now(), "script_len": len(script),
                             "stages": stages, "resume": resume}
            self.pending_review = None
            self.script_json = None
            self.res_plan = ""
        try:
            info = self._spawn("gen", _gen_worker,
                               (self.cfg_path, project, script, self.logq,
                                self.shared), "nodus-gen")
        except Exception:
            self._shared_set("gen_running", False)
            self._shared_set("gen_resume_from", "")
            raise
        self._append_log(f"[gen] 生成进程启动：项目 {project} · 风格 {style} · "
                         f"审阅环节 {stages or '（全自动）'}", source="gen")
        return {"ok": True, "project": project, "style": style,
                "review_stages": stages, **info}

    def resume_generation(self, project: str = "", force: bool = False) -> dict:
        if self._alive("gen"):
            self._shared_set("gen_pause", False)
            self._append_log("[gen] 已取消暂停", source="gen")
            return {"ok": True, "resumed": True}
        project = safe_project(project or self.gen_meta.get("project", "default"))
        pdir = self.cfg.path("projects_dir") / project
        ckpt = pdir / "checkpoints" / "latest.ckpt"
        if not ckpt.exists():
            raise ApiError(400, f"没有可恢复的检查点：{ckpt}")
        script = ""
        for name in ("raw_script.txt", "script.txt"):
            p = pdir / name
            if p.exists():
                script = p.read_text(encoding="utf-8", errors="replace")
                break
        if not script:
            raise ApiError(400, "项目下没有原始剧本，无法恢复")
        try:
            return self.start_generation(project, script,
                                         style=self.gen_meta.get("style", ""),
                                         review_stages=self.gen_meta.get("stages"),
                                         force=force, resume=True,
                                         resume_from=str(ckpt))
        except ApiError:
            self._shared_set("gen_resume_from", "")
            raise

    def pause_generation(self) -> dict:
        self._shared_set("gen_pause", True)
        self._append_log("[gen] 已请求暂停：当前安全点保存检查点后退出",
                         source="gen", level="warn")
        return {"ok": True, "paused": True}

    def stop_generation(self, force: bool = False) -> dict:
        return self._stop("gen", force)

    # ---- 爬取

    def start_crawl(self, keywords: list[str], sources: list[str] | None = None,
                    assets: bool = False, limit: int = 40,
                    force: bool = False) -> dict:
        if self._alive("crawl"):
            raise ApiError(409, "爬取已在运行")
        if isinstance(keywords, str):
            keywords = re.split(r"[,，、\s]+", keywords)
        kws = [str(k).strip() for k in (keywords or []) if str(k).strip()]
        if not kws:
            raise ApiError(400, "请至少填写一个关键词")
        kws = kws[:32]
        limit = _clamp_int(limit, 1, 5000, 40)
        try:
            from crawl_sources import list_sources
            allowed = set(list_sources())
        except Exception:
            allowed = {"bilibili", "youku", "tencent", "iqiyi", "bing",
                       "baidu", "sogou", "xiaohongshu", "douyin"}
        srcs = [str(s).strip() for s in (sources or []) if str(s).strip()]
        bad = [s for s in srcs if s not in allowed]
        if bad:
            raise ApiError(400, f"未知来源：{bad}；可用：{sorted(allowed)}")
        self.cfg = load_cfg(self.cfg_path)
        try:
            self.cfg.set("train.crawl.keywords", kws)
            if srcs:
                key = "train.crawl.asset_sources" if assets else "train.crawl.sources"
                self.cfg.set(key, srcs)
            self.cfg.set("train.crawl.force", bool(force))
            save_cfg(self.cfg, self.cfg_path)
        except (ConfigError, OSError) as e:
            raise ApiError(400, f"保存爬取设置失败：{e}") from e
        self._shared_set("crawl_stop", False)
        self._shared_set("crawl_running", True)
        try:
            info = self._spawn("crawl", _crawl_worker,
                               (self.cfg_path, kws, srcs or None, bool(assets),
                                limit, self.logq, self.shared), "nodus-crawl")
        except Exception:
            self._shared_set("crawl_running", False)
            raise
        self._append_log(f"[crawl] 启动：关键词 {kws} · 来源 {srcs or '默认'} · "
                         f"{'素材' if assets else '视频'} · 上限 {limit}",
                         source="crawl")
        return {"ok": True, "keywords": kws, "sources": srcs,
                "assets": bool(assets), "limit": limit, **info}

    def stop_crawl(self, force: bool = False) -> dict:
        return self._stop("crawl", force)

    # ---- 审阅

    def respond_review(self, request_id: str, action: str,
                       edited: Any = None, feedback: str = "") -> dict:
        # P0：写回复与清 pending 必须在同一把锁内完成，并且只在 request_id
        # 仍匹配时清；否则回调期间新到的 REVIEW_REQUEST 会被静默清掉/丢回复。
        with self._lock:
            pending = dict(self.pending_review) if self.pending_review else None
            if not pending:
                raise ApiError(409, "当前没有待审阅请求")
            rid = str(pending.get("request_id", ""))
            if request_id and str(request_id) != rid:
                raise ApiError(409, "审阅请求已更新，请刷新后重试")
            action = str(action or "").strip().lower()
            if action not in ("approve", "edit", "reject"):
                raise ApiError(400, f"未知审阅动作：{action!r}")
            approved = action != "reject"
            new_text = None
            if action == "edit":
                new_text = "" if edited is None else str(edited)
            try:
                ReviewGate.respond(self.shared, rid, approved, edited=new_text,
                                   feedback=str(feedback or ""))
            except Exception as e:
                raise ApiError(500, f"写回审阅结果失败：{e}") from e
            stage = str(pending.get("stage", ""))
            self.review_history.appendleft({
                "stage": stage, "label": REVIEW_STAGES.get(stage, stage),
                "action": action, "approved": approved,
                "feedback": str(feedback or ""), "ts": _now(),
                "round": pending.get("round", 1),
            })
            now_pending = self.pending_review
            if now_pending is not None and \
                    str((now_pending or {}).get("request_id", "")) == rid:
                self.pending_review = None
            elif now_pending is not None:
                self._append_log(
                    "[review] 旧请求回复已写回；新审阅请求保持待处理"
                    f"（{now_pending.get('stage', '')}）",
                    source="review", level="warn")
        self._append_log(f"[review] {stage} -> {'通过' if approved else '打回'}"
                         + ("（编辑后通过）" if action == "edit" else ""),
                         source="review")
        return {"ok": True, "stage": stage, "action": action}

    def set_review_stages(self, stages: list[str]) -> dict:
        picked = normalize_stages(stages or [])
        self.cfg = load_cfg(self.cfg_path)
        try:
            self.cfg.set("gen.review_stages", picked)
            save_cfg(self.cfg, self.cfg_path)
        except (ConfigError, OSError) as e:
            raise ApiError(400, f"保存审阅环节失败：{e}") from e
        self._shared_set("review_stages", picked)
        self._append_log("[review] 审阅环节更新：" +
                         (", ".join(picked) or "全部自动通过"), source="review")
        return {"ok": True, "stages": picked,
                "labels": {k: REVIEW_STAGES[k] for k in picked}}

    def feedback(self, text: str) -> dict:
        text = str(text or "").strip()
        if not text:
            raise ApiError(400, "反馈内容为空")
        if len(text) > MAX_FEEDBACK_CHARS:
            text = text[:MAX_FEEDBACK_CHARS] + " …（反馈过长已截断）"
        seq = push_feedback(self.shared, text)
        self._append_log(f"[review] 反馈 #{seq}：{text}", source="review")
        return {"ok": True, "seq": seq}

    # ---- 设置

    def settings_payload(self) -> dict:
        data = self.cfg.to_dict()
        values = {f["key"]: _get_dotted(data, f["key"]) for f in SETTINGS_FIELDS}
        yaml_text = ""
        try:
            p = Path(self.cfg_path)
            if p.exists():
                yaml_text = p.read_text(encoding="utf-8")
        except OSError:
            pass
        gui_theme = data.get("gui") if isinstance(data.get("gui"), dict) else {}
        return {"ok": True, "path": self.cfg_path, "fields": SETTINGS_FIELDS,
                "values": values, "styles": STYLE_NAMES,
                # 只读兼容：Web UI 主色保存在浏览器 localStorage，不改写这里
                "theme": {"main": gui_theme.get("theme_main") or "",
                          "accent": gui_theme.get("theme_accent") or ""},
                "review_stages": list(self.cfg.gen.get("review_stages") or []),
                "yaml": yaml_text,
                "warnings": list(getattr(self.cfg, "_warnings", []) or []),
                "summary": cfg_summary(self.cfg)}

    def save_settings(self, patch: dict) -> dict:
        if not isinstance(patch, dict) or not patch:
            raise ApiError(400, "没有要保存的设置")
        new_cfg = load_cfg(self.cfg_path)
        unknown = [k for k in patch if k not in FIELD_BY_KEY]
        if unknown:
            raise ApiError(400, f"设置项不在允许列表：{unknown}")
        try:
            for key, value in patch.items():
                field = FIELD_BY_KEY[key]
                new_cfg.set(key, _coerce_field(field, value))
            new_cfg.validate(strict=True)
            path = save_cfg(new_cfg, self.cfg_path)
        except (ConfigError, ValueError, OSError) as e:
            raise ApiError(400, f"保存失败：{e}") from e
        self.cfg = load_cfg(self.cfg_path)
        self._shared_set("style", str(self.cfg.gen.get("style", "写实")))
        self._shared_set("review_stages", list(self.cfg.gen.get("review_stages") or []))
        self._append_log(f"[cfg] 设置已保存：{path}", source="cfg")
        return {"ok": True, "path": str(path), **self.settings_payload()}

    def save_yaml(self, text: str) -> dict:
        text = str(text or "")
        if len(text) > MAX_BODY:
            raise ApiError(413, "YAML 过大")
        try:
            user = yaml.safe_load(text) or {}
        except yaml.YAMLError as e:
            raise ApiError(400, f"YAML 语法错误：{e}") from e
        if not isinstance(user, dict):
            raise ApiError(400, "YAML 顶层应为键值映射")
        shape = _shape_problems(user)
        if shape:
            raise ApiError(400, "YAML 结构错误：" + "; ".join(shape))
        merged = _deep_merge(DEFAULTS, user)
        try:
            validate(merged, strict=True)
        except ConfigError as e:
            raise ApiError(400, str(e)) from e
        warnings = unknown_keys(user)
        p = Path(self.cfg_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # 先写入备份，失败时回退；避免 `gen: null` 这类结构错误把服务搞
        # 挂，写盘前已做 shape 校验，所以这层防线是双保险。
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
        os.close(fd)
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("# Nodus——filmaker 配置（Web UI 高级编辑写回）\n")
                yaml.safe_dump(user, f, allow_unicode=True, sort_keys=False,
                               default_flow_style=False)
            os.replace(tmp, p)
        except OSError as e:
            raise ApiError(500, f"写入配置失败：{e}") from e
        finally:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
        self.cfg = load_cfg(self.cfg_path)
        self._shared_set("style", str(self.cfg.gen.get("style", "写实")))
        self._shared_set("review_stages", list(self.cfg.gen.get("review_stages") or []))
        self._append_log(f"[cfg] 高级 YAML 已保存：{p}", source="cfg")
        return {"ok": True, "path": str(p), "warnings": warnings,
                **self.settings_payload()}

    # ---- 自检（子进程，避免 torch 常驻 Web 服务）

    def start_check(self) -> dict:
        with self._lock:
            if self.check_state.get("running"):
                raise ApiError(409, "自检已在运行")
            self.check_state = {"running": True, "report": "", "ok": None,
                                "ts": _now(), "error": ""}
        threading.Thread(target=self._run_check, name="nodus-web-check",
                         daemon=True).start()
        return {"ok": True, "running": True}

    def _run_check(self) -> None:
        try:
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
            cmd = [sys.executable, "-X", "utf8", str(ROOT / "main.py"),
                   "--check"]
            if self.cfg_path != str(ROOT / "cfg.yaml"):
                cmd += ["--cfg", self.cfg_path]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                                  text=True, encoding="utf-8", errors="replace",
                                  env=env, timeout=300, **_FLAGS)
            report = (proc.stdout or "") + (proc.stderr or "")
            ok = proc.returncode == 0
            with self._lock:
                self.check_state = {"running": False, "report": report.strip(),
                                    "ok": ok, "rc": proc.returncode,
                                    "ts": _now(), "error": ""}
            self._append_log(f"[selfcheck] 完成（exitcode={proc.returncode}）",
                             source="web", level="info" if ok else "warn")
        except Exception as e:
            with self._lock:
                self.check_state = {"running": False, "report": "",
                                    "ok": False, "ts": _now(),
                                    "error": f"{type(e).__name__}: {e}"}
            self._append_log(f"[selfcheck] 失败：{type(e).__name__}: {e}",
                             source="web", level="error")
        self._dirty.set()

    # ---- 内存/文件/项目

    def release_memory(self) -> dict:
        before = memguard.system_memory()
        result = memguard.release_caches(aggressive=True)
        after = memguard.system_memory()
        self._append_log(f"[mem] 释放缓存：回收 {memguard.format_bytes(result.get('freed', 0))}"
                         f"（可用 {memguard.format_bytes(after.available)}）",
                         source="mem")
        return {"ok": True, "result": result, "before": before.as_dict(),
                "after": after.as_dict()}

    def _allowed_roots(self) -> list[Path]:
        roots: list[Path] = []
        for key in ("data_dir", "projects_dir", "weights_dir", "logs_dir"):
            try:
                roots.append(self.cfg.path(key, create=False).resolve())
            except Exception:
                pass
        return roots

    def safe_file(self, raw: str) -> Path:
        if not raw:
            raise ApiError(400, "缺少 path")
        text = unquote(str(raw))
        # 在任何 filesystem 调用之前，拒绝 UNC / 设备 / ADS / NUL 等路径：
        # - \\server\share  -> 企图 SMB 认证 / 哈希 relay
        # - \\?\...          -> 绕过根检查的设备路径
        # - \\.\pipe\...     -> 命名管道
        # - NUL / COM1 等   -> 保留设备名
        # - 文件名含 : 的 ADS -> Alternate Data Stream
        drive, rest = os.path.splitdrive(text)
        if drive.startswith("\\\\") or drive.startswith("\\\\?"):
            raise ApiError(404, "不允许的路径前缀")
        # 绝对路径里含冒号（ADS）或 NUL 字节
        if "\x00" in text:
            raise ApiError(404, "路径含 NUL 字节")
        p = Path(text)
        if not p.is_absolute():
            p = ROOT / p
        try:
            p = p.resolve(strict=True)
        except (OSError, RuntimeError) as e:
            raise ApiError(404, f"文件不存在：{raw}") from e
        if not p.is_file():
            raise ApiError(404, f"不是文件：{raw}")
        for root in self._allowed_roots():
            try:
                if p == root or p.is_relative_to(root):
                    return p
            except (ValueError, OSError):
                continue
        raise ApiError(403, "只允许读取数据/项目/权重/日志目录下的文件")

    def thumb(self, raw: str, t: float = 0.8) -> Path | None:
        try:
            src = self.safe_file(raw)
        except ApiError:
            return None
        if src.suffix.lower() not in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
            return None
        ff = _ffmpeg_bin()
        if not ff:
            return None
        cache = self.cfg.path("projects_dir", create=True) / ".webcache"
        cache.mkdir(parents=True, exist_ok=True)
        st = src.stat()
        key = hashlib.sha1(
            f"{src}|{st.st_mtime_ns}|{st.st_size}|{t:.2f}".encode("utf-8")
        ).hexdigest()[:20]
        out = cache / f"{key}.jpg"
        if out.exists() and out.stat().st_size > 0:
            return out
        tmp = cache / f"{key}.{os.getpid()}.{threading.get_ident()}.jpg"
        with self._thumb_lock:
            if out.exists() and out.stat().st_size > 0:
                return out
            try:
                subprocess.run(
                    [ff, "-nostdin", "-loglevel", "error", "-ss", f"{max(0.0, t):.2f}",
                     "-i", str(src), "-frames:v", "1", "-vf", "scale=640:-2",
                     "-q:v", "4", "-y", str(tmp)],
                    capture_output=True, timeout=40, **_FLAGS)
                if tmp.exists() and tmp.stat().st_size > 0:
                    os.replace(tmp, out)
                    return out
            except Exception:
                pass
            finally:
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass
        return None

    def projects(self, force: bool = False) -> list[dict]:
        with self._lock:
            ts, cached = self._projects_cache
        if not force and _now() - ts < 5.0:
            return cached
        out: list[dict] = []
        try:
            root = self.cfg.path("projects_dir", create=True)
        except Exception:
            return []
        try:
            children = [p for p in root.iterdir()
                        if p.is_dir() and not p.name.startswith(".")
                        and p.name != ".webcache"]
        except OSError:
            children = []
        for d in children:
            try:
                movie = d / "output" / "movie.mp4"
                has_movie = movie.exists() and movie.stat().st_size > 0
                mt = max(d.stat().st_mtime,
                         movie.stat().st_mtime if has_movie else 0.0)
                assets_dir = d / "assets"
                n_assets = 0
                if assets_dir.exists():
                    n_assets = sum(1 for p in assets_dir.rglob("*")
                                   if p.is_file() and
                                   (p.suffix.lower() in (".stl", ".png", ".jpg",
                                                        ".jpeg", ".webp", ".mp4")
                                    or p.name.endswith(".gauss.pt")))
                script = ""
                for name in ("raw_script.txt", "script.txt"):
                    sp = d / name
                    if sp.exists():
                        script = sp.read_text(encoding="utf-8",
                                              errors="replace")
                        break
                out.append({
                    "name": d.name, "path": str(d), "mtime": mt,
                    "ago": _fmt_ago(mt),
                    "movie": str(movie) if has_movie else "",
                    "movie_size": movie.stat().st_size if has_movie else 0,
                    "thumb": ("/api/thumb?path=" + quote(str(movie), safe="")
                              + "&t=0.8") if has_movie else "",
                    "assets": n_assets,
                    "script_preview": re.sub(r"\s+", " ", script)[:180],
                    "current": d.name == str(self._shared_get("project", "")),
                })
            except (OSError, ValueError):
                continue
        out.sort(key=lambda x: x["mtime"], reverse=True)
        with self._lock:
            self._projects_cache = (_now(), out)
        return out

    def project_detail(self, name: str) -> dict:
        name = safe_project(name)
        pdir = self.cfg.path("projects_dir") / name
        if not pdir.is_dir():
            raise ApiError(404, f"项目不存在：{name}")
        script = ""
        for fn in ("raw_script.txt", "script.txt"):
            p = pdir / fn
            if p.exists():
                script = p.read_text(encoding="utf-8", errors="replace")
                break
        optimized = None
        p = pdir / "script_optimized.json"
        if p.exists():
            try:
                optimized = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                optimized = None
        movie = pdir / "output" / "movie.mp4"
        assets = self.assets_list(project=name, limit=300)
        return {"ok": True, "name": name, "path": str(pdir), "script": script,
                "optimized": optimized,
                "movie": str(movie) if movie.exists() else "",
                "movie_size": movie.stat().st_size if movie.exists() else 0,
                "assets": assets.get("items", [])}

    def assets_list(self, scope: str = "project", project: str = "",
                    kind: str = "all", limit: int = 500, force: bool = False) -> dict:
        limit = _clamp_int(limit, 1, 1000, 500)
        key = (scope, project, kind, limit)
        with self._lock:
            ts, cached_key, cached = self._assets_cache if len(self._assets_cache) == 3 \
                else (0.0, None, [])
        if not force and cached_key == key and _now() - ts < 4.0:
            return {"ok": True, "items": cached, "cached": True}
        roots: list[tuple[Path, str]] = []
        try:
            if scope == "data":
                roots.append((self.cfg.path("data_dir") / "assets", "抓取素材"))
                roots.append((self.cfg.path("data_dir") / "raw", "抓取视频"))
            else:
                pdir = self.cfg.path("projects_dir")
                if project:
                    roots.append((pdir / safe_project(project) / "assets",
                                  safe_project(project)))
                else:
                    for d in pdir.iterdir() if pdir.exists() else []:
                        if d.is_dir() and d.name != ".webcache":
                            roots.append((d / "assets", d.name))
        except OSError:
            pass
        kinds = {
            ".stl": "stl", ".pt": "gauss", ".png": "image", ".jpg": "image",
            ".jpeg": "image", ".webp": "image", ".gif": "image",
            ".mp4": "video", ".webm": "video", ".mov": "video",
            ".wav": "audio", ".mp3": "audio", ".flac": "audio",
            ".txt": "text", ".json": "text", ".md": "text",
        }
        items: list[dict] = []
        for root, owner in roots:
            if not root.exists() or not root.is_dir():
                continue
            try:
                files = sorted((p for p in root.rglob("*") if p.is_file()),
                               key=lambda p: p.stat().st_mtime, reverse=True)
            except OSError:
                continue
            for p in files:
                if len(items) >= limit:
                    break
                base = p.name.lower()
                if base.endswith(".gauss.pt"):
                    k = "gauss"
                elif base.endswith(".pt"):
                    continue
                else:
                    k = kinds.get(p.suffix.lower(), "")
                if not k or (kind != "all" and kind != k):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                items.append({
                    "path": str(p), "name": p.name, "kind": k,
                    "owner": owner, "size": st.st_size,
                    "mtime": st.st_mtime, "ago": _fmt_ago(st.st_mtime),
                    "url": "/api/file?path=" + quote(str(p), safe=""),
                })
                if len(items) >= limit:
                    break
            if len(items) >= limit:
                break
        with self._lock:
            self._assets_cache = (_now(), key, items)  # type: ignore[assignment]
        return {"ok": True, "items": items, "cached": False}

    def crawl_report(self, force: bool = False) -> dict:
        with self._lock:
            ts, cached = self._crawl_cache
        if not force and _now() - ts < 5.0:
            return cached
        try:
            state_dir = (self.cfg.train.to_dict().get("crawl") or {}).get("state_dir")
            p = Path(state_dir) if state_dir else (self.cfg.path("data_dir") / "crawl")
            rp = p / "report.json"
            report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
        except (OSError, json.JSONDecodeError, ConfigError):
            report = {}
        with self._lock:
            self._crawl_cache = (_now(), report)
        return report

    # ---- 打开目录

    def open_target(self, target: str) -> dict:
        target = str(target or "projects")
        try:
            if target in ("projects", "data", "weights", "logs"):
                path = self.cfg.path(f"{target}_dir", create=True)
            elif target.startswith("project:"):
                name = safe_project(target.split(":", 1)[1])
                path = self.cfg.path("projects_dir", create=True) / name
            elif target.startswith("project-output:"):
                name = safe_project(target.split(":", 1)[1])
                path = self.cfg.path("projects_dir", create=True) / name / "output"
            else:
                path = self.safe_file(target)
                if path.is_file():
                    path = path.parent
            if not path.exists():
                try:
                    path.mkdir(parents=True, exist_ok=True)
                except OSError as e:
                    raise ApiError(404, f"目录不存在且无法创建：{path}") from e
        except (ConfigError, ApiError) as e:
            raise ApiError(400, str(e)) from e
        try:
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as e:
            raise ApiError(500, f"打开目录失败：{e}") from e
        return {"ok": True, "path": str(path)}

    def import_script(self, data: bytes, filename: str) -> dict:
        if len(data) > MAX_BODY:
            raise ApiError(413, "剧本文件太大（上限 8MB）")
        name = Path(str(filename or "script.txt")).name
        suffix = Path(name).suffix.lower()
        try:
            if suffix == ".docx":
                try:
                    import docx  # type: ignore
                except ImportError as e:
                    raise ApiError(400, "读取 .docx 需要安装 python-docx") from e
                doc = docx.Document(io.BytesIO(data))
                text = "\n".join(p.text for p in doc.paragraphs)
            else:
                text = data.decode("utf-8", errors="replace")
        except ApiError:
            raise
        except Exception as e:
            raise ApiError(400, f"读取剧本失败：{type(e).__name__}: {e}") from e
        return {"ok": True, "name": name, "text": text,
                "chars": len(text)}

    # ---- 状态快照

    def _proc_state(self, kind: str) -> dict:
        proc = self.procs.get(kind)
        try:
            alive = bool(proc is not None and proc.is_alive())
            pid = proc.pid if proc is not None else None
        except Exception:
            alive, pid = False, None
        exit_info = self.last_exit.get(kind) or {}
        return {"alive": alive, "pid": pid, "stopping": kind in self.stopping,
                "started": self.started.get(kind, 0.0),
                "exit": exit_info.get("code"),
                "exit_ts": exit_info.get("ts", 0.0)}

    def state(self) -> dict:
        st = memguard.system_memory()
        try:
            budget = memguard.compute_budget(
                st.total, st.available,
                cfg_workers=int(self.cfg.train.get("num_workers", 2) or 0),
                cfg_batch=int(self.cfg.train.get("batch_size", 4) or 1),
                mem_limit_gb=float(self.cfg.get("system", {}).get("mem_limit_gb", 0.0) or 0.0),
                reserve_ratio=float(self.cfg.get("system", {}).get("reserve_ratio", 0.25) or 0.25),
                max_workers=int(self.cfg.get("system", {}).get("max_workers", 2) or 0),
            )
        except Exception:
            budget = None
        with self._lock:
            logs_n = self.log_seq
            pending = copy.deepcopy(self.pending_review)
            history = list(self.review_history)[:12]
            assets = list(self.assets)[:12]
            script_json = copy.deepcopy(self.script_json)
            loss_latest = {m: (arr[-1][1] if arr else None)
                           for m, arr in self.loss.items()}
            epochs = copy.deepcopy(self.epochs)
            train_model = self.train_model
            pending_stages = list(self.train_pending)
            train_done = self.train_done
            gen_meta = dict(self.gen_meta)
            movie_path, movie_ts = self.movie_path, self.movie_ts
            stop_req = self._stop_requested
            check_state = dict(self.check_state)
        shared_model = str(self._shared_get("current_model", "") or "")
        model = shared_model or train_model
        try:
            progress = float(self._shared_get("gen_progress", 0.0) or 0.0)
        except (TypeError, ValueError):
            progress = 0.0
        projects = self.projects()
        gen_project = str(self._shared_get("project", "") or
                          gen_meta.get("project", "") or "")
        latest_movie = movie_path
        if not latest_movie:
            for p in projects:
                if p.get("movie"):
                    latest_movie = p["movie"]
                    break
        memory = {**st.as_dict(), "known": st.known,
                  "plan": budget.describe() if budget else memguard.describe_plan()}
        if budget:
            memory["budget"] = budget.as_dict()
        return {
            "ok": True, "app": APP, "version": VERSION,
            "server_time": _now(), "started": self.started_at,
            "url": f"http://{self.host}:{self.port}/",
            "stop_requested": stop_req,
            "memory": memory,
            "procs": {k: self._proc_state(k) for k in ("train", "gen", "crawl")},
            "train": {
                "running": self._alive("train"), "model": model,
                "stage_index": STAGE_ORDER.get(model, -1),
                "stage_total": len(TRAIN_STAGES),
                "stages": [{"key": k, "label": TRAIN_LABELS.get(k, k)}
                           for k in TRAIN_STAGES],
                "pending": pending_stages, "done": train_done,
                "epochs": epochs, "loss_latest": loss_latest,
                "loss_models": list(self.loss.keys()),
            },
            "gen": {
                "running": self._alive("gen"), "paused": bool(
                    self._shared_get("gen_pause", False)),
                "progress": max(0.0, min(1.0, progress)),
                "project": gen_project,
                "style": str(self._shared_get("style", self.cfg.gen.get("style", "")) or ""),
                "movie": latest_movie, "movie_ts": movie_ts,
                "assets": assets, "script_json": script_json,
                "res_plan": str(self._shared_get("res_plan", "") or ""),
                "meta": gen_meta,
            },
            "review": {
                "pending": pending,
                "stage_label": REVIEW_STAGES.get(str((pending or {}).get("stage", "")), ""),
                "history": history,
                "stages": [{"key": k, "label": v, "checked":
                            k in (self.cfg.gen.get("review_stages") or [])}
                           for k, v in REVIEW_STAGES.items()],
            },
            "projects": projects[:12],
            "project_count": len(projects),
            "styles": STYLE_NAMES,
            "crawl": {"running": self._alive("crawl"),
                      "report": self.crawl_report()},
            "cfg": {"path": self.cfg_path,
                    "warnings": list(getattr(self.cfg, "_warnings", []) or []),
                    "style": self.cfg.gen.get("style"),
                    "fps": self.cfg.gen.get("fps"),
                    "resolution": self.cfg.gen.get("resolution"),
                    "max_tier": self.cfg.gen.get("max_tier"),
                    "review_stages": list(self.cfg.gen.get("review_stages") or []),
                    "summary": cfg_summary(self.cfg)},
            "check": check_state,
            "logs": {"seq": logs_n, "count": len(self.logs)},
            "loss_seq": sum(len(v) for v in self.loss.values()),
        }

    def loss_payload(self, since: int = 0) -> dict:
        with self._lock:
            out = {}
            for model, arr in self.loss.items():
                if since > 0:
                    arr = [(s, l) for s, l in arr if s >= since]
                out[model] = arr[-1500:]
        return {"ok": True, "series": out}

    # ---- 退出

    def request_shutdown(self) -> None:
        self._stop_requested = True
        self._append_log("[web] 收到退出请求，正在停止子进程…", source="web",
                         level="warn")
        self._dirty.set()

        def _later():
            time.sleep(0.15)
            if self.httpd is not None:
                try:
                    self.httpd.shutdown()
                except Exception:
                    pass
        threading.Thread(target=_later, name="nodus-web-shutdown", daemon=True).start()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        with self._lock:
            pending = self.pending_review
        if pending:
            try:
                ReviewGate.respond(self.shared, str(pending.get("request_id", "")),
                                   False, feedback="Web 服务关闭，自动打回")
            except Exception:
                pass
        self._shared_set("train_stop", True)
        self._shared_set("gen_pause", True)
        self._shared_set("gen_abort", True)
        self._shared_set("crawl_stop", True)
        for kind in ("train", "gen", "crawl"):
            proc = self.procs.get(kind)
            if proc is None:
                continue
            try:
                if proc.is_alive():
                    proc.join(1.5)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(2.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(2.0)
            except Exception:
                pass
        try:
            self.manager.shutdown()
        except Exception:
            pass
        try:
            self.logger.info("[web] 服务已关闭")
        except Exception:
            pass


# ---------------------------------------------------------------- HTTP

def _guess_mime(path: Path) -> str:
    suffix = path.suffix.lower()
    special = {".mp4": "video/mp4", ".webm": "video/webm", ".wav": "audio/wav",
               ".mp3": "audio/mpeg", ".stl": "application/octet-stream",
               ".pt": "application/octet-stream", ".json": "application/json",
               ".js": "text/javascript", ".css": "text/css",
               ".svg": "image/svg+xml", ".md": "text/markdown"}
    if suffix in special:
        mime = special[suffix]
    else:
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    if mime.startswith("text/") or mime in ("application/json", "image/svg+xml"):
        return mime + "; charset=utf-8"
    return mime


class NodusHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, controller: WebController):
        super().__init__(addr, handler)
        self.controller = controller


class _RejectRequest(Exception):
    """内部跳出：Host/Origin 检查不通过，不再进入正常路由。"""


class Handler(BaseHTTPRequestHandler):
    server_version = "NodusWeb/1.0"
    protocol_version = "HTTP/1.1"

    # ---- 基础设施

    @property
    def ctl(self) -> WebController:
        return self.server.controller  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):  # noqa: A003
        # 访问日志默认不刷屏；错误仍由控制器记录。
        pass

    def _common_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data: blob:; "
                         "media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
                         "script-src 'self'; connect-src 'self'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")

    def _json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self._common_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _text(self, text: str, status: int = 200) -> None:
        body = text.encode("utf-8", errors="replace")
        self.send_response(status)
        self._common_headers()
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _not_found(self, msg: str = "Not Found") -> None:
        self._text(msg, 404)

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = 0
        if length > MAX_BODY:
            raise ApiError(413, "请求体过大")
        if length <= 0:
            return b""
        data = self.rfile.read(length)
        if len(data) != length:
            raise ApiError(400, "请求体不完整")
        return data

    def _json_body(self) -> dict:
        raw = self._read_body()
        if not raw:
            return {}
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ApiError(400, f"JSON 解析失败：{e}") from e
        if not isinstance(body, dict):
            raise ApiError(400, "请求体应为 JSON 对象")
        return body

    def _auth(self) -> None:
        token = self.headers.get("X-Nodus-Token", "")
        if not token or not hmac.compare_digest(str(token), self.ctl.token):
            raise ApiError(403, "无效的访问令牌（请刷新页面）")

    def _query(self, name: str, default: str = "") -> str:
        qs = parse_qs(urlparse(self.path).query)
        return (qs.get(name) or [default])[0]

    # ---- 路由

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._common_headers()
        self.send_header("Allow", "GET, HEAD, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:  # noqa: N802
        # SSE 流只能 GET，HEAD 直接返回 405，避免阻塞直到超时。
        if urlparse(self.path).path == "/api/events":
            self.send_response(405)
            self._common_headers()
            self.send_header("Allow", "GET")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._route(head=True)

    def do_GET(self) -> None:  # noqa: N802
        self._check_host_origin()
        self._route(head=False)

    def do_POST(self) -> None:  # noqa: N802
        self._check_host_origin()
        try:
            self._auth()
            self._route_post()
        except ApiError as e:
            self._json({"ok": False, "error": e.message, **e.extra}, e.status)
        except Exception as e:
            traceback.print_exc()
            self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)

    def _check_host_origin(self) -> None:
        port = self.ctl.port or 0
        host = self.headers.get("Host", "")
        if not _host_allowed(host, port):
            self._json({"ok": False,
                        "error": "Host 不被允许（本地回环）"}, 403)
            raise _RejectRequest
        # POST 额外校验 Origin / Sec-Fetch-Site。
        if self.command in ("POST",):
            origin = self.headers.get("Origin", "")
            fetch_site = self.headers.get("Sec-Fetch-Site", "")
            if origin and not self._origin_allowed(origin, port):
                self._json({"ok": False,
                            "error": "跨源请求被拒绝"}, 403)
                raise _RejectRequest
            if fetch_site.lower() == "cross-site":
                self._json({"ok": False,
                            "error": "跨站请求被拒绝"}, 403)
                raise _RejectRequest

    def _origin_allowed(self, origin: str, port: int) -> bool:
        # Origin 形如 http://127.0.0.1:8799
        o = origin.strip().lower()
        if not o:
            return True
        try:
            po = urlparse(o)
        except ValueError:
            return False
        host = po.hostname or ""
        if host not in ("127.0.0.1", "localhost", "::1"):
            return False
        # Origin 不一定带端口；校验端口一致。
        if po.port not in (None, port):
            return False
        return po.scheme in ("http", "")

    def _route(self, head: bool = False) -> None:
        try:
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                return self._serve_index()
            if path == "/favicon.ico":
                self.send_response(204)
                self._common_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path.startswith("/static/"):
                return self._serve_static(path[len("/static/"):])
            if path == "/api/state":
                return self._json(self.ctl.state())
            if path == "/api/events":
                return self._serve_events()
            if path == "/api/file":
                p = self.ctl.safe_file(self._query("path"))
                return self._send_file(p, download=self._query("download") == "1")
            if path == "/api/thumb":
                try:
                    t = float(self._query("t", "0.8") or 0.8)
                except ValueError:
                    t = 0.8
                p = self.ctl.thumb(self._query("path"), t)
                if p is None:
                    return self._not_found("无法生成缩略图")
                return self._send_file(p, max_age=300)
            if path == "/api/projects":
                return self._json({"ok": True, "items": self.ctl.projects(
                    force=self._query("force") == "1")})
            if path == "/api/project":
                return self._json(self.ctl.project_detail(self._query("name")))
            if path == "/api/assets":
                kind = self._query("kind", "all")
                scope = self._query("scope", "project")
                project = self._query("project", "")
                try:
                    limit = int(self._query("limit", "500"))
                except ValueError:
                    limit = 500
                return self._json(self.ctl.assets_list(
                    scope=scope, project=project, kind=kind, limit=limit,
                    force=self._query("force") == "1"))
            if path == "/api/loss":
                try:
                    since = int(self._query("since", "0"))
                except ValueError:
                    since = 0
                return self._json(self.ctl.loss_payload(since))
            if path == "/api/crawl":
                return self._json({"ok": True,
                                   "report": self.ctl.crawl_report(
                                       force=self._query("force", "1") != "0")})
            if path == "/api/settings":
                return self._json(self.ctl.settings_payload())
            if path == "/api/check":
                with self.ctl._lock:
                    return self._json({"ok": True, **self.ctl.check_state})
            self._not_found()
        except ApiError as e:
            self._json({"ok": False, "error": e.message, **e.extra}, e.status)
        except _RejectRequest:
            pass
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)

    def _route_post(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path == "/api/script/import":
            filename = self.headers.get("X-Filename", "script.txt")
            data = self._read_body()
            return self._json(self.ctl.import_script(data, filename))
        body = self._json_body()
        if path == "/api/train/start":
            return self._json(self.ctl.start_training(bool(body.get("force"))))
        if path == "/api/train/stop":
            return self._json(self.ctl.stop_training(bool(body.get("force"))))
        if path == "/api/gen/start":
            return self._json(self.ctl.start_generation(
                project=body.get("project", "default"),
                script=body.get("script", ""),
                style=body.get("style", ""),
                review_stages=body.get("review_stages"),
                force=bool(body.get("force"))))
        if path == "/api/gen/pause":
            return self._json(self.ctl.pause_generation())
        if path == "/api/gen/resume":
            return self._json(self.ctl.resume_generation(
                body.get("project", ""), force=bool(body.get("force"))))
        if path == "/api/gen/stop":
            return self._json(self.ctl.stop_generation(bool(body.get("force"))))
        if path == "/api/crawl/start":
            return self._json(self.ctl.start_crawl(
                body.get("keywords") or [], body.get("sources"),
                bool(body.get("assets")), body.get("limit", 40) or 40,
                bool(body.get("force"))))
        if path == "/api/crawl/stop":
            return self._json(self.ctl.stop_crawl(bool(body.get("force"))))
        if path == "/api/review":
            return self._json(self.ctl.respond_review(
                str(body.get("request_id", "")), str(body.get("action", "")),
                body.get("edited"), str(body.get("feedback", ""))))
        if path == "/api/review/stages":
            return self._json(self.ctl.set_review_stages(body.get("stages") or []))
        if path == "/api/feedback":
            return self._json(self.ctl.feedback(str(body.get("text", ""))))
        if path == "/api/memory/release":
            return self._json(self.ctl.release_memory())
        if path == "/api/settings":
            if "yaml" in body:
                return self._json(self.ctl.save_yaml(str(body.get("yaml", ""))))
            return self._json(self.ctl.save_settings(body.get("patch") or {}))
        if path == "/api/check":
            return self._json(self.ctl.start_check())
        if path == "/api/open":
            return self._json(self.ctl.open_target(str(body.get("target", "projects"))))
        if path == "/api/shutdown":
            # 先置位再回包：旧顺序（先回包后 request_shutdown）下，客户端拿到
            # 200 立刻断言时可能早于本线程置位，造成偶发竞态。
            self.ctl.request_shutdown()
            self._json({"ok": True, "message": "服务即将退出"})
            return
        self._not_found("未知 API")

    # ---- 静态资源 / 文件

    def _serve_index(self) -> None:
        p = WEB_DIR / "index.html"
        if not p.exists():
            return self._text("Web UI 资源缺失：web/index.html", 500)
        html = p.read_text(encoding="utf-8")
        html = html.replace("__NODUS_TOKEN__", self.ctl.token)
        html = html.replace("__VERSION__", VERSION)
        body = html.encode("utf-8")
        self.send_response(200)
        self._common_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_static(self, rel: str) -> None:
        rel = rel.replace("\\", "/").lstrip("/")
        p = (WEB_DIR / rel).resolve()
        try:
            if not p.is_relative_to(WEB_DIR.resolve()):
                raise ValueError
        except ValueError:
            return self._not_found()
        if not p.is_file() or p.suffix.lower() not in (
                ".js", ".css", ".svg", ".png", ".webmanifest", ".ico", ".woff2"):
            return self._not_found()
        return self._send_file(p)

    def _send_file(self, p: Path, download: bool = False,
                   max_age: int = 0) -> None:
        try:
            st = p.stat()
        except OSError:
            return self._not_found()
        size = st.st_size
        etag = f'"{st.st_mtime_ns:x}-{size:x}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self._common_headers()
            self.send_header("ETag", etag)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, end, status = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes=") and size > 0:
            part = rng[6:].split(",", 1)[0].strip()
            try:
                if part.startswith("-"):
                    length = int(part[1:])
                    start = max(0, size - length)
                elif "-" in part:
                    a, b = part.split("-", 1)
                    start = int(a) if a else 0
                    end = int(b) if b else size - 1
                end = min(end, size - 1)
                if start < 0 or start >= size or end < start:
                    raise ValueError
                status = 206
            except (ValueError, TypeError):
                self.send_response(416)
                self._common_headers()
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        length = max(0, end - start + 1)
        self.send_response(status)
        self._common_headers()
        self.send_header("Content-Type", _guess_mime(p))
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", formatdate(st.st_mtime, usegmt=True))
        self.send_header("Cache-Control", "private, max-age=0, must-revalidate"
                         if not max_age else f"private, max-age={int(max_age)}")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition",
                             f"attachment; filename*=UTF-8''{quote(p.name)}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with open(p, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _serve_events(self) -> None:
        # SSE 客户端数上限 +写超时，防慢速/非读客户端穷尽线程。
        if not self.ctl._sse_slots.acquire(timeout=1):
            self._json({"ok": False, "error": "事件流客户端已满"}, 503)
            return
        try:
            self._stream_events()
        finally:
            self.ctl._sse_slots.release()

    def _stream_events(self) -> None:
        ctl = self.ctl
        try:
            self.connection.settimeout(SSE_WRITE_TIMEOUT)
        except Exception:
            pass
        try:
            since = int(self.headers.get("Last-Event-ID") or
                        self._query("since", "0") or 0)
        except ValueError:
            since = 0
        self.send_response(200)
        self._common_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            self.wfile.write(b"retry: 2000\n\n")
            self.wfile.flush()
        except OSError:
            return
        last_state = 0.0
        last_ping = time.time()
        while not ctl._stop.is_set():
            try:
                with ctl._lock:
                    logs = list(ctl.logs)
                    first = logs[0]["seq"] if logs else 0
                if since and first and since < first - 1:
                    since = first - 1
                    self._sse("reset", {"first": first})
                if last_state == 0.0:
                    self._sse("state", ctl.state())
                    last_state = time.time()
                if since:
                    new = [x for x in logs if x["seq"] > since]
                else:
                    new = logs[-300:]
                if new:
                    for i in range(0, len(new), 200):
                        batch = new[i:i + 200]
                        last_id = batch[-1]["seq"]
                        self._sse("logs", batch, last_id)
                    since = new[-1]["seq"]
                elif not since:
                    since = ctl.log_seq
                now = time.time()
                if now - last_state >= 0.8:
                    self._sse("state", ctl.state())
                    last_state = now
                if now - last_ping >= 15:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    last_ping = now
                ctl._dirty.wait(0.5)
                ctl._dirty.clear()
            except (BrokenPipeError, ConnectionResetError, OSError):
                break
            except Exception:
                try:
                    self._sse("error", {"error": traceback.format_exc()})
                except Exception:
                    break
        self.close_connection = True

    def _sse(self, event: str, data: Any, eid: int | None = None) -> None:
        raw = json.dumps(data, ensure_ascii=False, default=str)
        lines = []
        if eid is not None:
            lines.append(f"id: {eid}")
        lines.append(f"event: {event}")
        for line in raw.splitlines() or [""]:
            lines.append(f"data: {line}")
        lines.append("")
        self.wfile.write(("\n".join(lines) + "\n").encode("utf-8"))
        self.wfile.flush()


# ---------------------------------------------------------------- 启动

def create_server(controller: WebController, host: str = "127.0.0.1",
                  port: int = 8765) -> tuple[NodusHTTPServer, int]:
    # 防 DNS rebinding / LAN 曝露：只允许回环地址。
    if not _is_loopback_host(host):
        raise OSError(f"拒绝非回环监听地址：{host!r}（安全策略只允许 127.0.0.1 / "
                      f"localhost / ::1）")
    last_err: Exception | None = None
    candidates = [port] if port == 0 else list(range(port, min(port + 20, 65535)))
    for p in candidates:
        try:
            srv = NodusHTTPServer((host, p), Handler, controller)
            actual = int(srv.server_address[1])
            controller.port = actual
            controller.host = "127.0.0.1" if host in ("127.0.0.1", "localhost") else host
            controller.httpd = srv
            return srv, actual
        except OSError as e:
            last_err = e
            continue
    raise OSError(f"无法绑定 {host}:{port}：{last_err}")


def run_web(cfg_path: str | None = None, host: str = "127.0.0.1",
            port: int = 8765, open_browser: bool = True,
            quiet: bool = False) -> int:
    if os.name == "nt":
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass
    controller = WebController(cfg_path, host=host, port=port)
    try:
        srv, actual = create_server(controller, host, port)
    except OSError as e:
        print(f"[web] {e}", file=sys.stderr)
        controller.shutdown()
        return 1
    url = f"http://{host}:{actual}/"
    print(f"[web] {APP} {VERSION}")
    print(f"[web] 控制台：{url}")
    print(f"[web] 配置：{controller.cfg_path}")
    print("[web] Ctrl+C 退出；写操作仅接受带页面 token 的本机请求。", flush=True)
    if open_browser and os.environ.get("NODUS_NO_BROWSER", "") not in ("1", "true"):
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        if not quiet:
            print("\n[web] 正在关闭…", file=sys.stderr)
    finally:
        try:
            srv.server_close()
        except Exception:
            pass
        controller.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=f"{APP} Web UI")
    ap.add_argument("--cfg", default=None, help="cfg.yaml 路径")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    return run_web(args.cfg, args.host, args.port, not args.no_browser)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
