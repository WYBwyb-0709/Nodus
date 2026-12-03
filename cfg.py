"""cfg.py — 配置加载、校验与保存。

读取 cfg.yaml，与内置默认值深合并，提供点号属性访问。

v15 修复/优化（E1–E4）：
- E1：配置**校验**（类型/范围/枚举/形状），错误配置在启动时就带着
  "哪个键、期望什么、实际什么"报错，而不是训练到一半才崩；
- E2：`path()` 支持 `~` 与环境变量展开，缺键时报错列出可用键；
- E3：未知配置键不再被静默吞掉（逐条列出，便于发现拼写错误）；
- E4：`Cfg.save()` / `save_cfg()` 可把 GUI 里改过的配置原子写回，
  只写与默认值不同的部分（配置文件保持可读）。

对应技术文档 §8。
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parent


class ConfigError(ValueError):
    """配置错误（键名/类型/取值范围问题）。"""


DEFAULTS: dict[str, Any] = {
    "data_dir": "./data",
    "weights_dir": "./weights",
    "projects_dir": "./projects",
    "logs_dir": "./logs",
    # 确定性开关：固定种子 + cudnn.deterministic + use_deterministic_algorithms(warn_only)
    # false 恢复旧行为（快，但同一输入可能得到不同结果）
    "deterministic": True,
    "train": {
        "crawl": {
            "enable": True,
            "keywords": ["电影 4K", "动作 1080p", "风景"],
            "sources": ["bilibili", "youku", "tencent", "iqiyi"],
            "asset_sources": [],
            "max_videos_per_keyword": 1000,
            "min_duration": 30,
            "min_height": 1080,
            "min_likes": 0,
            # 抓取基础设施（I 组）
            "min_interval": 1.0,      # 每主机最小请求间隔（秒）
            "jitter": 0.4,            # 间隔抖动（秒）
            "retries": 3,
            "timeout": 30.0,
            "respect_robots": True,
            "min_interval_hours": 24.0,   # 增量：同一来源的调度间隔
            "force": False,               # True=忽略增量间隔立即重爬
            "proxies": [],                # ["http://127.0.0.1:7890", ...]
            "cookies": None,              # 浏览器导出的 Netscape 格式 Cookies 文件
            "state_dir": None,            # 默认 data/crawl
            "quota": {"max_items": 0, "max_gb": 0, "max_minutes": 0},
        },
        "batch_size": 4,
        "lr": 1e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "warmup_steps": 500,
        "amp": True,
        "ema_decay": 0.999,
        "save_every_epochs": 1,
        "num_workers": 2,
        "epochs": {
            "llm": 100, "optimizer": 60, "text2shape": 200, "motion": 150,
            "physics": 100, "render": 300, "sr": 200, "interp": 100,
            "audio": 150, "edit": 100, "color": 80,
        },
        "retrain": False,
    },
    "gen": {
        "fps": 60,
        "resolution": [7680, 4320],
        "render_res": [1920, 1080],
        "use_interp": True,
        "interp_ratio": 2,
        "sr_stages": [4, 8],
        "long_mode": True,
        "checkpoint_interval": 60,
        "max_hours": 4,
        "segment_minutes": 10,
        "crf": 18,
        "codec": "h264",            # h264：浏览器可直接播放；h265：更小但多数浏览器放不了
        "gaussians_per_scene": 2_000_000,
        "sdf_res": 64,
        "max_faces": 20_000,
        "flow_steps": 8,
        "style": "写实",
        # ---- v15：自适应分辨率 / 审阅门禁 / 高斯减面 / 开放域
        "adaptive_resolution": True,
        "max_tier": "8K",
        "res_budget": 8.0,
        "review_stages": ["script", "assets", "final"],
        "gaussian_merge": {"voxel": 0.05, "color_thresh": 0.08, "planarize": True},
        "open_domain": {"threshold": 0.35, "n_per": 256},
        # ---- 8K 内存：调色窗口流式化（auto = 仅长边 ≥4096 时启用；小分辨率行为不变）
        "stream_window": "auto",
    },
    "model": {
        "llm": {"n_layer": 12, "n_head": 12, "d_model": 768, "vocab_size": 32768,
                "block_size": 1024, "use_moe": True},
        "optimizer": {"n_layer": 6, "n_head": 8, "d_model": 512, "vocab_size": 32768, "block_size": 1024},
        "text_cond_dim": 256,
        "text2shape": {"latent_res": 8, "latent_ch": 4, "base_ch": 64, "sdf_res": 64},
        "motion": {"pose_dim": 144, "horizon": 120, "base_ch": 128, "n_joints": 24},
        "physics": {"hidden": 128, "n_layers": 3, "shape_latent": 16, "n_classes": 5},
        "render": {"deform_hidden": 256, "deform_layers": 4, "sh_degree": 2},
        "sr": {"base_ch": 64, "window": 8, "tile_mode": "auto",
               "tile_size": 256, "tile_overlap": 64, "tile_threshold": 4096},
        "interp": {"base_ch": 32},
        "color": {"lut_size": 33, "window": 5, "in_max": 0.0, "sample_size": 256},
        "audio": {"sample_rate": 22050, "n_mels": 80, "vocoder_ch": 64},
        "edit": {"hidden": 256},
        "moe": {"n_experts": 8, "top_k": 2, "d_style": 64},
    },
    "gui": {"theme_main": "石英白", "theme_accent": "科技绿"},
    # ---- 内存管家：4GB 机器上防止训练/生成把系统拖进交换区（0 = 自动）
    "system": {
        "mem_limit_gb": 0.0,        # 允许本任务使用的内存上限；0 = 按物理内存
        "reserve_ratio": 0.25,      # 给系统/其他程序留的余量比例
        "max_workers": 2,           # DataLoader 进程数硬上限
        "guard": True,              # 运行期内存巡检线程
        "guard_interval_s": 5.0,    # 巡检间隔（秒）
        "auto_downscale": True,     # 启动任务时按预算下调 workers/batch/分辨率
    },
}

# ---------------------------------------------------------------- 校验表

# 点号路径 -> (最小值, 最大值)；值必须是数值（bool 除外）
NUM_RANGES: dict[str, tuple[float, float]] = {
    "train.batch_size": (1, 4096),
    "train.lr": (0.0, 1.0),
    "train.weight_decay": (0.0, 1.0),
    "train.grad_clip": (0.0, 1e6),
    "train.warmup_steps": (0, 10 ** 8),
    "train.ema_decay": (0.0, 1.0),
    "train.save_every_epochs": (1, 10 ** 6),
    "train.num_workers": (0, 512),
    "train.crawl.min_duration": (0, 10 ** 6),
    "train.crawl.min_height": (0, 10 ** 5),
    "train.crawl.min_likes": (0, 10 ** 12),
    "train.crawl.max_videos_per_keyword": (0, 10 ** 7),
    "train.crawl.min_interval": (0.0, 600.0),
    "train.crawl.jitter": (0.0, 60.0),
    "train.crawl.retries": (0, 100),
    "train.crawl.timeout": (1.0, 3600.0),
    "train.crawl.min_interval_hours": (0.0, 24 * 365),
    "train.crawl.quota.max_items": (0, 10 ** 9),
    "train.crawl.quota.max_gb": (0.0, 10 ** 6),
    "train.crawl.quota.max_minutes": (0.0, 10 ** 6),
    "gen.fps": (1, 480),
    "gen.interp_ratio": (1, 32),
    "gen.flow_steps": (1, 512),
    "gen.crf": (0, 51),
    "gen.gaussians_per_scene": (1, 10 ** 9),
    "gen.sdf_res": (8, 512),
    "gen.max_faces": (4, 10 ** 7),
    "gen.segment_minutes": (0.1, 6000.0),
    "gen.max_hours": (0.01, 720.0),
    "gen.checkpoint_interval": (1, 10 ** 5),
    "gen.res_budget": (0.0, 1024.0),
    "gen.open_domain.threshold": (0.0, 1.0),
    "gen.open_domain.n_per": (1, 10 ** 6),
    "model.text_cond_dim": (8, 8192),
    "model.llm.vocab_size": (16, 2 ** 20),
    "model.llm.block_size": (2, 2 ** 17),
    "model.llm.n_layer": (1, 512),
    "model.llm.n_head": (1, 256),
    "model.llm.d_model": (8, 16384),
    "model.optimizer.n_layer": (1, 512),
    "model.optimizer.n_head": (1, 256),
    "model.optimizer.d_model": (8, 16384),
    "model.moe.n_experts": (1, 4096),
    "model.moe.top_k": (1, 64),
    "model.moe.d_style": (1, 4096),
    "model.motion.pose_dim": (3, 4096),
    "model.motion.horizon": (2, 4096),
    "model.text2shape.sdf_res": (8, 512),
    "model.color.lut_size": (2, 257),
    "model.sr.tile_size": (0, 8192),          # 0 = 用内置默认块长
    "model.sr.tile_overlap": (0, 4096),
    "model.sr.tile_threshold": (0, 65536),    # 输出长边 > 该值才自动分块
    "system.mem_limit_gb": (0.0, 1024.0),
    "system.reserve_ratio": (0.05, 0.6),
    "system.max_workers": (0, 256),
    "system.guard_interval_s": (0.5, 3600.0),
}
ENUMS: dict[str, Iterable[str]] = {
    "gen.max_tier": ("1080p", "2K", "4K", "8K", "16K"),
    "gen.codec": ("h264", "h265"),
    "gen.stream_window": ("auto", "on", "off"),
    "model.sr.tile_mode": ("auto", "on", "off"),
}
LISTS_OF_INT: tuple[str, ...] = ("gen.sr_stages",)
RES_PAIRS: tuple[str, ...] = ("gen.resolution", "gen.render_res")
BOOL_KEYS: tuple[str, ...] = ("train.amp", "train.retrain", "gen.use_interp",
                              "gen.long_mode", "gen.adaptive_resolution",
                              "train.crawl.enable", "train.crawl.respect_robots",
                              "train.crawl.force", "system.guard",
                              "system.auto_downscale", "deterministic")


def _enum_values(dotted: str) -> tuple[str, ...]:
    """某个键的允许取值集合。

    `gen.style` 的权威列表在 `styles.STYLE_NAMES`（风格 -> 专家路由用）。
    这是一个只依赖标准库的模块，cfg 被 `--check` / Web 服务加载时不会
    因此 import torch；导入失败则返回空元组（不校验，而不是误报非法）。
    """
    if dotted in ENUMS:
        return tuple(ENUMS[dotted])
    if dotted == "gen.style":
        try:
            from styles import STYLE_NAMES
        except Exception:
            return ()
        return tuple(STYLE_NAMES)
    return ()


def _iter_leaves(data: dict, prefix: str = "") -> Iterable[tuple[str, Any]]:
    for k, v in data.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from _iter_leaves(v, f"{key}.")
        else:
            yield key, v


def _get_dotted(data: dict, dotted: str) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(dotted)
        cur = cur[part]
    return cur


def _set_dotted(data: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = data
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _structure_problems(data: dict, base: dict | None = None,
                        prefix: str = "") -> list[str]:
    """按默认值的形状校验结构（E5）：dict 段不能被 null/标量整体顶掉。

    错误信息带点号键路径（如 `gen 应为键值映射（dict），实际为 NoneType`）。
    """
    base = DEFAULTS if base is None else base
    out: list[str] = []
    for k, dv in base.items():
        path = f"{prefix}{k}"
        if k not in data:
            out.append(f"{path} 缺失")
            continue
        v = data[k]
        if isinstance(dv, dict):
            if not isinstance(v, dict):
                out.append(f"{path} 应为键值映射（dict），实际为 {type(v).__name__}: {v!r}")
            else:
                out.extend(_structure_problems(v, dv, f"{path}."))
        elif isinstance(dv, bool):
            if not isinstance(v, bool):
                out.append(f"{path} 应为布尔值，实际为 {type(v).__name__}: {v!r}")
        elif isinstance(dv, list):
            if not isinstance(v, (list, tuple)):
                out.append(f"{path} 应为列表，实际为 {type(v).__name__}: {v!r}")
        elif _is_number(dv):
            if not _is_number(v):
                out.append(f"{path} 应为数值，实际为 {type(v).__name__}: {v!r}")
        elif isinstance(dv, str):
            if not isinstance(v, str):
                out.append(f"{path} 应为字符串，实际为 {type(v).__name__}: {v!r}")
        # 默认为 None 的键（cookies/state_dir 等）允许任意类型
    return out


def validate(cfg_data: dict, strict: bool = True) -> list[str]:
    """校验配置：返回警告列表；strict=True 时非法项直接抛 ConfigError。"""
    if not isinstance(cfg_data, dict):
        raise ConfigError(f"配置顶层应为键值映射，实际为 {type(cfg_data).__name__}")
    problems: list[str] = []
    # 结构性问题（段被 null/标量覆盖、关键键缺失）即使 strict=False 也必须拒绝：
    # 带着 `gen: null` 继续跑只会在第一次访问 cfg.gen["fps"] 时 TypeError。
    structural = _structure_problems(cfg_data)
    problems.extend(structural)
    for key, (lo, hi) in NUM_RANGES.items():
        try:
            v = _get_dotted(cfg_data, key)
        except KeyError:
            continue
        if not _is_number(v):
            problems.append(f"{key} 应为数值，实际为 {type(v).__name__}: {v!r}")
        elif not (lo <= float(v) <= hi):
            problems.append(f"{key}={v} 超出允许范围 [{lo}, {hi}]")
    for key in (*ENUMS, "gen.style"):
        allowed = _enum_values(key)
        if not allowed:
            continue          # 权威列表不可用（如未安装 torch）时不校验
        try:
            v = _get_dotted(cfg_data, key)
        except KeyError:
            continue
        if v not in allowed:
            problems.append(f"{key}={v!r} 不是允许值 {sorted(allowed)}")
    for key in BOOL_KEYS:
        try:
            v = _get_dotted(cfg_data, key)
        except KeyError:
            continue
        if not isinstance(v, bool):
            problems.append(f"{key} 应为布尔值，实际为 {v!r}")
    for key in LISTS_OF_INT:
        try:
            v = _get_dotted(cfg_data, key)
        except KeyError:
            continue
        if not isinstance(v, (list, tuple)) or not v or \
                not all(isinstance(x, int) and x >= 1 for x in v):
            problems.append(f"{key} 应为正整数列表（如 [4, 8]），实际为 {v!r}")
    for key in RES_PAIRS:
        try:
            v = _get_dotted(cfg_data, key)
        except KeyError:
            continue
        if not isinstance(v, (list, tuple)) or len(v) != 2 or \
                not all(isinstance(x, int) and x > 0 for x in v):
            problems.append(f"{key} 应为 [宽, 高] 正整数对，实际为 {v!r}")
    # 审阅门禁环节名（延迟导入避免与 gates 循环依赖）
    try:
        from gates import REVIEW_STAGES
        v = _get_dotted(cfg_data, "gen.review_stages")
        if isinstance(v, (list, tuple)):
            bad = [s for s in v if s not in REVIEW_STAGES]
            if bad:
                problems.append(f"gen.review_stages 含未知环节 {bad}，"
                                f"可选 {sorted(REVIEW_STAGES)}")
    except Exception:
        pass
    if problems and (strict or structural):
        raise ConfigError("配置校验失败：\n  - " + "\n  - ".join(problems))
    return problems


def unknown_keys(user: dict, base: dict | None = None, prefix: str = "") -> list[str]:
    """列出用户配置里多出来的键（拼写错误常见来源，E3）。"""
    base = DEFAULTS if base is None else base
    out: list[str] = []
    for k, v in (user or {}).items():
        key = f"{prefix}{k}"
        if k not in base:
            out.append(key)
        elif isinstance(v, dict):
            sub = base.get(k)
            if isinstance(sub, dict):
                out.extend(unknown_keys(v, sub, f"{key}."))
    return out


class Cfg:
    """递归属性访问的配置对象（支持运行时 set / save）。"""

    def __init__(self, data: dict):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, key: str) -> Any:
        try:
            value = self._data[key]
        except KeyError as e:
            raise AttributeError(f"未知配置项: {key}") from e
        if isinstance(value, dict):
            return Cfg(value)
        return value

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self, deep: bool = True) -> dict:
        return copy.deepcopy(self._data) if deep else self._data

    def set(self, dotted: str, value: Any) -> None:
        """按点号路径写值（`cfg.set("gen.fps", 30)`），并即时校验该键。

        先校验后落值：非法值抛 ConfigError 且**不污染**配置。
        """
        if dotted in NUM_RANGES:
            lo, hi = NUM_RANGES[dotted]
            if not _is_number(value) or not (lo <= float(value) <= hi):
                raise ConfigError(f"{dotted}={value!r} 超出允许范围 [{lo}, {hi}]")
        allowed = _enum_values(dotted)
        if allowed and value not in allowed:
            raise ConfigError(f"{dotted}={value!r} 不是允许值 {sorted(allowed)}")
        _set_dotted(self._data, dotted, value)

    def update(self, patch: dict) -> None:
        for k, v in patch.items():
            self._data[k] = copy.deepcopy(v)

    def path(self, key: str, default: str | None = None, create: bool = False) -> Path:
        """把路径配置项解析为绝对路径（支持 `~` 与环境变量，E2）。"""
        raw = self._data.get(key, default)
        if raw is None:
            raise ConfigError(
                f"配置项 {key!r} 未设置，可用路径项："
                f"{sorted(k for k, v in self._data.items() if isinstance(v, str))}")
        p = Path(os.path.expandvars(os.path.expanduser(str(raw))))
        if not p.is_absolute():
            p = ROOT / p
        if create:
            p.mkdir(parents=True, exist_ok=True)
        return p

    def validate(self, strict: bool = True) -> list[str]:
        return validate(self._data, strict=strict)

    def diff_from_defaults(self) -> dict:
        """与默认值不同的部分（保存时只写这些，E4）。"""
        out: dict = {}
        for k, v in self._data.items():
            if k not in DEFAULTS:
                out[k] = copy.deepcopy(v)
            elif isinstance(v, dict) and isinstance(DEFAULTS[k], dict):
                sub = _diff(v, DEFAULTS[k])
                if sub:
                    out[k] = sub
            elif v != DEFAULTS[k]:
                out[k] = copy.deepcopy(v)
        return out

    def save(self, path: str | Path | None = None, include_defaults: bool = False) -> Path:
        return save_cfg(self, path, include_defaults=include_defaults)


def _diff(user: dict, base: dict) -> dict:
    out: dict = {}
    for k, v in user.items():
        if k not in base:
            out[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(base[k], dict):
            sub = _diff(v, base[k])
            if sub:
                out[k] = sub
        elif v != base[k]:
            out[k] = copy.deepcopy(v)
    return out


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_cfg(path: str | Path | None = None, strict: bool = True) -> Cfg:
    """加载 cfg.yaml（缺省用项目根目录），与默认值深合并并校验。

    - yaml 语法错误：带行列号的 ConfigError；
    - 未知键：逐条警告（不阻断）；
    - 非法取值：strict=True 时抛 ConfigError。
    """
    p = Path(path) if path else ROOT / "cfg.yaml"
    user: dict = {}
    if p.exists():
        try:
            with open(p, encoding="utf-8") as f:
                user = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            mark = getattr(e, "problem_mark", None)
            where = f"（第 {mark.line + 1} 行第 {mark.column + 1} 列）" if mark else ""
            raise ConfigError(f"配置文件语法错误 {p}{where}: {e}") from e
        except OSError as e:
            raise ConfigError(f"配置文件无法读取 {p}: {e}") from e
        if not isinstance(user, dict):
            raise ConfigError(f"配置文件顶层应为映射（键值对），实际为 {type(user).__name__}")
    merged = _deep_merge(DEFAULTS, user)
    validate(merged, strict=strict)
    cfg = Cfg(merged)
    extra = unknown_keys(user)
    if extra:
        cfg._warnings = [f"配置文件包含未知键（将被忽略）：{sorted(extra)}"]
    else:
        cfg._warnings = []
    return cfg


def save_cfg(cfg: Cfg, path: str | Path | None = None,
             include_defaults: bool = False) -> Path:
    """原子写回配置（默认只写与内置默认值不同的部分）。"""
    p = Path(path) if path else ROOT / "cfg.yaml"
    body = cfg.to_dict() if include_defaults else cfg.diff_from_defaults()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("# Nodus——filmaker 配置（由 GUI/程序写回，只包含非默认项）\n")
            yaml.safe_dump(body, f, allow_unicode=True, sort_keys=False,
                           default_flow_style=False)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return p


def cfg_summary(cfg: Cfg) -> str:
    """人类可读摘要（GUI 展示 / 日志）。"""
    return json.dumps(cfg.diff_from_defaults(), ensure_ascii=False, indent=2,
                      default=str)
