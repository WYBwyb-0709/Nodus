"""utils.py — 通用工具：随机性、AMP、EMA、学习率、checkpoint、旋转表示、视频 IO。

工程优化要点：
- torch.autocast 混合精度（CUDA 上 bf16/fp16 自动选择）
- fused AdamW（可用时启用）
- F.scaled_dot_product_attention（Flash Attention）在模型中统一使用
- checkpoint 原子写（tmp + os.replace），保存 RNG 状态支持断点续训
"""
from __future__ import annotations

import importlib
import json
import math
import os
import pickle
import random
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 随机性与设备

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def apply_determinism(enabled: bool = True) -> None:
    """确定性开关（配置项 `deterministic`）。

    enabled=True：
      * `cudnn.deterministic=True`、`cudnn.benchmark=False`；
      * `torch.use_deterministic_algorithms(True, warn_only=True)`——刻意用
        warn_only：scatter/index_add/grid_sample 反传等算子没有确定性实现时
        只告警不抛错，避免现有训练直接崩；
      * CUDA 环境下确保 `CUBLAS_WORKSPACE_CONFIG=:4096:8`（入口模块已在
        `import torch` 之前设置，这里兜底）。
    enabled=False：恢复旧行为（允许非确定算子、不强制 cudnn 确定性）。

    注意：warn_only 只保证「能跑」，不保证逐位可复现；残余非确定算子见
    README/报告（CUDA 上主要是 index_add、grid_sample 反传、atomicAdd）。
    """
    if enabled:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.cuda.is_available():
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(prefer)


def amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None  # CPU/MPS 不用 autocast


def autocast(device: torch.device, enabled: bool = True):
    dtype = amp_dtype(device) if enabled else None
    if dtype is None:
        return torch.autocast(device_type="cpu", enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_optimizer(params: Iterable[nn.Parameter], lr: float, weight_decay: float = 0.01,
                   betas=(0.9, 0.95)) -> torch.optim.Optimizer:
    """fused AdamW（CUDA 可用时），并做 decay/no-decay 参数分组。

    fused 探测用签名检查 + try/except：直接访问 `__init__.__code__` 在
    被包装/替换过的优化器上会 AttributeError（E27 同类脆弱探测）。
    """
    params = list(params)
    decay, no_decay = [], []
    for p in params:
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    fused = False
    if torch.cuda.is_available():
        try:
            import inspect
            fused = "fused" in inspect.signature(torch.optim.AdamW.__init__).parameters
        except (TypeError, ValueError):
            fused = False
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)


class WarmupCosine:
    """线性 warmup + 余弦退火的步级学习率调度（返回乘子）。"""

    def __init__(self, warmup_steps: int, total_steps: int, min_ratio: float = 0.1):
        self.warmup = max(1, warmup_steps)
        self.total = max(self.warmup + 1, total_steps)
        self.min_ratio = min_ratio

    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return step / self.warmup
        t = (step - self.warmup) / (self.total - self.warmup)
        t = min(1.0, max(0.0, t))
        return self.min_ratio + (1 - self.min_ratio) * 0.5 * (1 + math.cos(math.pi * t))


class EMA:
    """指数滑动平均权重（推理/采样用，提升稳定性）。"""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                s.copy_(v)

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd: dict) -> None:
        self.decay = sd["decay"]
        self.shadow = sd["shadow"]


# ---------------------------------------------------------------- 安全文件名

# Windows 文件名非法字符 + 路径分隔符（/ \ 会被当成分隔符，必须替换）
_INVALID_FILENAME_CHARS = '<>:"/\\|?*'
_WIN_RESERVED_NAMES = {"con", "prn", "aux", "nul"} | \
    {f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10)}


def safe_filename(name: Any, fallback: str = "asset", max_len: int = 64) -> str:
    """把任意文本（LLM 产出的角色名等）转成可安全落盘的文件名主干。

    - 替换 `/ \\ : * ? " < > |` 与控制字符，杜绝目录穿越（`../`、`a/b`、`C:\\`）；
    - 去掉首尾的点/空格（Windows 会拒绝或截断这类名字）；
    - 折叠重复分隔符，保留中文/空格等可读字符；
    - 空名（纯符号被洗掉后）回退到 `fallback`；
    - 命中 Windows 保留名（CON/NUL/COM1…）时加前缀 `_`；
    - 超长名按 `max_len` 截断（默认 64，远低于 NTFS 单段上限）。
    """
    s = unicodedata.normalize("NFC", str(name or ""))
    s = "".join("_" if (ch in _INVALID_FILENAME_CHARS or ord(ch) < 32
                        or ord(ch) == 127) else ch for ch in s)
    s = re.sub(r"[_]{2,}", "_", s)          # 连续占位符折叠，保持可读
    s = s.strip(" .")
    if len(s) > max_len:
        s = s[:max_len].rstrip(" .")
    # 纯符号（"///"、"..."、"★★★"）洗完后没有任何可读字符：回退到 fallback，
    # 否则会出现 "_"、"._." 这类难辨认又易冲突的名字。
    if not any(ch.isalnum() for ch in s):
        return fallback
    if s.casefold() in _WIN_RESERVED_NAMES:
        s = "_" + s
    return s


def unique_filenames(names: Iterable[Any], max_len: int = 64,
                     fallback: str = "asset") -> list[str]:
    """批量清洗并在同目录内去重（大小写不敏感，冲突追加 `_2`、`_3`…）。"""
    used: set[str] = set()
    out: list[str] = []
    for raw in names:
        base = safe_filename(raw, fallback=fallback, max_len=max_len)
        cand, i = base, 2
        while cand.casefold() in used:
            suffix = f"_{i}"
            cand = base[:max(1, max_len - len(suffix))].rstrip(" .") + suffix
            i += 1
        used.add(cand.casefold())
        out.append(cand)
    return out


# ---------------------------------------------------------------- checkpoint

def save_checkpoint(state: dict, path: str | Path) -> None:
    """原子写 checkpoint，避免中断写坏文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_checkpoint(path: str | Path, map_location="cpu", *,
                    weights_only: bool | None = None) -> dict:
    """读取 checkpoint。

    `weights_only=None`（默认）保持历史行为：允许任意 pickle 对象，
    适用于本机训练产物（含 RNG 状态、优化器等非张量对象）。
    对**非本地来源**（用户上传/他人分享的权重）应传 `weights_only=True`：
    只反序列化张量与基本容器，拒绝可执行 pickle，失败时给出明确提示。
    """
    if weights_only is None:
        return torch.load(path, map_location=map_location, weights_only=False)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as e:
        raise RuntimeError(
            f"检查点 {Path(path).name} 含非张量对象，按 weights_only=True 拒绝加载"
            f"（{type(e).__name__}: {e}）；若确认来源可信，请显式传 weights_only=False"
        ) from e


def save_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(sd: dict) -> None:
    random.setstate(sd["python"])
    np.random.set_state(sd["numpy"])
    torch.set_rng_state(sd["torch"])
    if sd.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(sd["cuda"])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- 旋转表示（Zhou et al. 6D）

def rot6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """(..., 6) -> (..., 3, 3)，Gram-Schmidt 正交化。"""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def matrix_to_rot6d(m: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) -> (..., 6)。"""
    return torch.cat((m[..., :, 0], m[..., :, 1]), dim=-1)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) wxyz -> (..., 3, 3)。"""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)


def matrix_to_quat(R: torch.Tensor) -> torch.Tensor:
    """(3, 3) 旋转矩阵 -> (4,) 四元数 wxyz（Shepperd 法，数值稳定）。"""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if float(tr) > 0:
        s = torch.sqrt(tr + 1.0) * 2
        q = torch.stack([0.25 * s, (m[2, 1] - m[1, 2]) / s,
                         (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = torch.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = torch.stack([(m[2, 1] - m[1, 2]) / s, 0.25 * s,
                         (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = torch.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = torch.stack([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                         0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = torch.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = torch.stack([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                         (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return F.normalize(q, dim=-1)


# ---------------------------------------------------------------- 惰性依赖

def lazy_import(name: str, purpose: str = ""):
    """按需导入可选依赖，缺失时给出可操作的报错。"""
    try:
        return importlib.import_module(name)
    except ImportError as e:
        hint = f"（用于{purpose}）" if purpose else ""
        raise ImportError(f"缺少可选依赖 `{name}`{hint}，请先安装：pip install {name}") from e


# ---------------------------------------------------------------- 视频 / ffmpeg

def ffmpeg_bin() -> str:
    """定位 ffmpeg 可执行文件（结果缓存）。

    查找顺序：环境变量 `NODUS_FFMPEG`/`FFMPEG_BIN` -> PATH ->
    Windows 常见安装位置 -> imageio-ffmpeg 自带的二进制。
    之前只查 PATH：进程若在 PATH 更新前启动（长驻的 GUI/终端）会误报
    "未找到 ffmpeg"，而机器上其实已经装好。
    """
    global _FFMPEG_CACHE
    if _FFMPEG_CACHE:
        return _FFMPEG_CACHE

    def _valid(p) -> str | None:
        p = str(p) if p else ""
        if p and Path(p).is_file():
            try:                     # 能跑通才算数（残缺/站错架构的 exe 会被挡掉）
                r = subprocess.run([p, "-version"], capture_output=True, timeout=20)
                if r.returncode == 0:
                    return p
            except Exception:
                return None
        return None

    for env in ("NODUS_FFMPEG", "FFMPEG_BIN"):
        ok = _valid(os.environ.get(env))
        if ok:
            _FFMPEG_CACHE = ok
            return ok
    ok = _valid(shutil.which("ffmpeg"))
    if ok:
        _FFMPEG_CACHE = ok
        return ok
    if os.name == "nt":
        for base in (os.environ.get("LOCALAPPDATA", ""),
                     os.environ.get("ProgramFiles", ""),
                     os.environ.get("ProgramData", "")):
            if base:
                ok = _valid(Path(base) / "Programs" / "ffmpeg" / "bin" / "ffmpeg.exe")
                if not ok:
                    ok = _valid(Path(base) / "ffmpeg" / "bin" / "ffmpeg.exe")
                if ok:
                    _FFMPEG_CACHE = ok
                    return ok
    try:                             # 可选依赖：pip install imageio-ffmpeg
        import imageio_ffmpeg        # type: ignore
        ok = _valid(imageio_ffmpeg.get_ffmpeg_exe())
        if ok:
            _FFMPEG_CACHE = ok
            return ok
    except Exception:
        pass
    raise RuntimeError(
        "未找到 ffmpeg，请先安装（编码 H.265/MP4 必需）。"
        "可用环境变量 NODUS_FFMPEG 指定完整路径。")


_FFMPEG_CACHE: str = ""


def encode_frames_to_mp4(frames: Iterator[np.ndarray], out_path: str | Path, fps: int,
                         size: tuple[int, int], crf: int = 18,
                         audio_path: str | Path | None = None,
                         codec: str = "h264") -> None:
    """把 uint8 RGB 帧流通过管道实时编码为 MP4（可选混入音轨）。

    E27：逐帧校验形状/类型——旧代码把帧长度不对的数据直接塞进管道，ffmpeg
    只会产出花屏或静默截断；E28：ffmpeg 中途退出时给出明确报错（而非
    只抛 BrokenPipeError）。

    codec：默认 h264——浏览器（Web UI 播放器）能直接解码；h265/hevc 体积
    更小、画质更好，但 Chromium 在多数 Windows 机器上放不了。调用方可以
    通过 `cfg.gen.codec` 显式选择。
    """
    w, h = size
    # -nostdin：ffmpeg 绝不读父进程 stdin（GUI/pytest 管道环境下会永久阻塞）
    cmd = [ffmpeg_bin(), "-nostdin", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if audio_path:
        cmd += ["-i", str(audio_path)]
    codec = str(codec or "h264").lower()
    if codec in ("h265", "hevc", "x265"):
        cmd += ["-c:v", "libx265", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]
    else:
        # veryfast：3GB CPU 机器上优先保证生成速度；CRF 仍按用户配置。
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-tag:v", "avc1",
                "-movflags", "+faststart"]
    if audio_path:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd += [str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    n = 0
    broken = False
    err: BaseException | None = None
    try:
        for frame in frames:
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                raise ValueError(f"第 {n} 帧 dtype={arr.dtype}，编码器要求 uint8")
            if arr.ndim != 3 or arr.shape[0] != h or arr.shape[1] != w or arr.shape[2] != 3:
                raise ValueError(
                    f"第 {n} 帧形状 {arr.shape} 与编码尺寸 ({h},{w},3) 不符")
            try:
                proc.stdin.write(np.ascontiguousarray(arr).tobytes())
            except (BrokenPipeError, OSError) as e:
                broken = True
                raise RuntimeError(
                    f"ffmpeg 编码进程提前退出（已写入 {n} 帧），"
                    f"请检查 ffmpeg 安装与磁盘空间") from e
            n += 1
    except BaseException as e:               # noqa: BLE001（记录后原样抛出）
        err = e
        raise
    finally:
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=1800)          # 卡死的编码进程不再无限等待
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            if err is None:                  # 不要把已有异常换成超时异常
                raise RuntimeError(f"ffmpeg 编码超时（已写入 {n} 帧），已终止编码进程")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 编码失败（退出码 {proc.returncode}，共写入 {n} 帧）")
    if n == 0 and not broken:
        raise RuntimeError("没有可编码的帧（帧流为空），未生成视频文件")


def concat_mp4(parts: list[str | Path], out_path: str | Path) -> None:
    """无损拼接分段 MP4（分段缺失直接报错，避免产出半截成片）。"""
    missing = [str(p) for p in parts if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"待拼接的分段不存在：{missing}")
    if not parts:
        raise ValueError("concat_mp4 收到空的分段列表")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for p in parts:
            f.write(f"file '{Path(p).resolve()}'\n")
        list_file = f.name
    try:
        subprocess.run([ffmpeg_bin(), "-nostdin", "-loglevel", "error", "-y",
                        "-f", "concat", "-safe", "0", "-i", list_file,
                        "-c", "copy", str(out_path)],
                       check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                       timeout=3600)
    finally:
        os.remove(list_file)


# ---------------------------------------------------------------- 图像 IO

def _png_bytes(arr: np.ndarray) -> bytes:
    """最小 PNG 编码器（zlib + CRC），不依赖 cv2/PIL。"""
    import struct
    import zlib
    h, w, c = arr.shape
    ctype = {1: 0, 3: 2, 4: 6}[c]
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def write_png(path: str | Path, image) -> Path:
    """把图像写成 PNG，接受多种输入形态：

    - torch.Tensor (3,H,W) 或 (H,W,3)，取值 [0,1] 或 [0,255]，cpu/cuda 均可；
    - numpy.ndarray uint8/float (H,W) / (H,W,3) / (H,W,4)。

    替代原先散落各处的 cv2.imwrite（cv2 是可选依赖，缺了会静默丢预览图）。
    """
    path = Path(path)
    if isinstance(image, torch.Tensor):
        t = image.detach().float().cpu()
        if t.ndim == 3 and t.shape[0] in (1, 3, 4) and t.shape[0] != t.shape[-1]:
            t = t.permute(1, 2, 0)
        if t.numel() and float(t.max()) <= 1.0 + 1e-6:
            t = (t.clamp(0, 1) * 255.0).round()
        arr = t.clamp(0, 255).to(torch.uint8).numpy()
    else:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).round().astype(np.uint8)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3 or arr.shape[-1] not in (1, 3, 4):
        raise ValueError(f"write_png 不支持的图像形状：{arr.shape}")
    arr = np.ascontiguousarray(arr)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(arr))
    return path


# ---------------------------------------------------------------- 数值小工具

def overlap_blend(prev: torch.Tensor, cur: torch.Tensor, overlap: int) -> torch.Tensor:
    """滑动窗口重叠区域线性混合。prev/cur: (T, ...)。"""
    if overlap <= 0 or prev.shape[0] == 0:
        return torch.cat([prev, cur], dim=0)
    n = min(overlap, prev.shape[0], cur.shape[0])
    w = torch.linspace(0, 1, n + 2, device=cur.device, dtype=cur.dtype)[1:-1]
    w = w.view(n, *([1] * (cur.ndim - 1)))
    blended = prev[-n:] * (1 - w) + cur[:n] * w
    return torch.cat([prev[:-n], blended, cur[n:]], dim=0)


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0


def read_json(path: str | Path) -> Any:
    """读取 JSON；文件不存在/损坏时返回 None（调用方自行决定是否致命，H9/健壮性）。"""
    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- 统一日志（H9）
# 实现放在 logutil.py（stdlib-only）；这里 re-export，兼容旧调用方。
from logutil import log_file, setup_logging  # noqa: E402,F401

