"""memguard.py — 内存管家（专治 4GB 机器被训练/生成拖进交换区）。

为什么需要：默认配置按 8K@60 规划，单帧 RGB float32 就有 ~100MB，
再加上 DataLoader 多进程预取、模型参数/梯度/优化器状态，4GB 内存的
机器很容易把系统拖进交换区——表现就是"整个电脑卡死"。

本模块只做三件事：

1. **读内存**：优先 `psutil`，没有就用 Windows `GlobalMemoryStatusEx` /
   Linux `/proc/meminfo`，再不济返回 unknown（0），绝不抛异常。
2. **算预算**：按总内存/可用内存给出 DataLoader workers、batch、分辨率
   上限、最大分辨率档位；`install()` 会把它们写回 cfg 并记日志。
3. **运行期巡检**：`MemoryGuard` 守护线程在可用内存过低时调用回调
   （清缓存、打标记、写日志），把"卡死"变成"降级并提示"。

设计约束：
- 只依赖标准库（psutil 可选），导入本模块不能拉起 torch；
- 任何探测失败都返回"未知"而不是抛异常，免得把训练/生成搞崩；
- 阈值偏保守：宁可慢一点，也不要让 4GB 机器开始换页。
"""
from __future__ import annotations

import ctypes
import gc
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

MiB = 1 << 20
GiB = 1 << 30

# 经验值（本项目）：每个 DataLoader worker（独立导入 torch + 解码）约 280MB；
# 一条训练样本（64×64×4 片段 + 中间激活）按 128MB 估；渲染每像素在飞行中
# 按 96B 估（RGB float32 12B/px × 8 帧缓冲）。
_WORKER_BYTES = 280 * MiB
_SAMPLE_BYTES = 128 * MiB
_RENDER_BYTES_PER_PIXEL = 96
_MIN_RENDER_PIXELS = 640 * 360


# ---------------------------------------------------------------- 内存探测

@dataclass
class MemoryStatus:
    total: int = 0
    available: int = 0
    used: int = 0
    process_rss: int = 0
    percent: float = 0.0
    source: str = "unknown"

    @property
    def known(self) -> bool:
        return self.total > 0

    def as_dict(self) -> dict:
        return {"total": self.total, "available": self.available,
                "used": self.used, "process_rss": self.process_rss,
                "percent": round(self.percent, 1), "source": self.source}

    def describe(self) -> str:
        if not self.known:
            return "内存：无法读取（psutil / 系统接口均不可用）"
        return (f"内存：总 {format_bytes(self.total)} · 可用 "
                f"{format_bytes(self.available)}（{self.percent:.0f}% 已用）"
                f" · 本进程 {format_bytes(self.process_rss)}")


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


class _ProcessEntry32(ctypes.Structure):
    _fields_ = [("dwSize", ctypes.c_ulong), ("cntUsage", ctypes.c_ulong),
                ("th32ProcessID", ctypes.c_ulong),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", ctypes.c_ulong),
                ("cntThreads", ctypes.c_ulong),
                ("th32ParentProcessID", ctypes.c_ulong),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", ctypes.c_ulong),
                ("szExeFile", ctypes.c_wchar * 260)]


_WINAPI: dict[str, Any] = {}


def _winapi() -> dict[str, Any] | None:
    """配置并缓存 Win32 函数签名。

    ctypes 在未声明 argtypes/restype 时按 32 位 int 传参：x64 下
    `GetCurrentProcess()` 返回的伪句柄 0xFFFFFFFFFFFFFFFF 会被截成
    0x00000000FFFFFFFF，`GetProcessMemoryInfo` 因此直接失败（本机实测
    RSS 恒为 0）。这里一次性声明清楚，后面的调用才可靠。
    """
    if _WINAPI:
        return _WINAPI
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)

        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_WinMemoryStatusEx)]
        k32.GlobalMemoryStatusEx.restype = wintypes.BOOL
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.Process32FirstW.argtypes = [wintypes.HANDLE,
                                        ctypes.POINTER(_ProcessEntry32)]
        k32.Process32FirstW.restype = wintypes.BOOL
        k32.Process32NextW.argtypes = [wintypes.HANDLE,
                                       ctypes.POINTER(_ProcessEntry32)]
        k32.Process32NextW.restype = wintypes.BOOL
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
        psapi.EmptyWorkingSet.restype = wintypes.BOOL

        _WINAPI.update(k32=k32, psapi=psapi)
        return _WINAPI
    except Exception:
        return None


def _win_memory() -> tuple[int, int] | None:
    try:
        api = _winapi()
        if not api:
            return None
        stat = _WinMemoryStatusEx()
        stat.dwLength = ctypes.sizeof(stat)
        if api["k32"].GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
    except Exception:
        pass
    return None


def _posix_memory() -> tuple[int, int] | None:
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                info[key] = int(rest.strip().split()[0]) * 1024
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable") or info.get("MemFree", 0)
        if total:
            return total, avail
    except Exception:
        pass
    return None


def _win_rss() -> int:
    try:
        api = _winapi()
        if not api:
            return 0
        pmc = _ProcessMemoryCounters()
        pmc.cb = ctypes.sizeof(pmc)
        handle = api["k32"].GetCurrentProcess()
        if api["psapi"].GetProcessMemoryInfo(handle, ctypes.byref(pmc),
                                             ctypes.sizeof(pmc)):
            return int(pmc.WorkingSetSize or 0)
    except Exception:
        pass
    return 0


def _posix_rss() -> int:
    try:
        with open("/proc/self/statm", encoding="ascii") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0


_PSUTIL_TRIED = False
_PSUTIL_MOD: Any = None


def _psutil_module():
    """只尝试导入一次 psutil。

    旧实现每次 `system_memory()` 都 `import psutil`：未安装时 Python 仍要
    走完整 import 机制（find_spec/stat），在这台慢盘机器上实测约 100ms；
    而 MemoryGuard / GUI 面板 / release_caches 会高频调用它，仅仅为了
    "每次确认一次 psutil 不存在"就付出 ~0.1s。这里缓存探测结果。
    """
    global _PSUTIL_TRIED, _PSUTIL_MOD
    if not _PSUTIL_TRIED:
        _PSUTIL_TRIED = True
        try:
            import psutil  # type: ignore
            _PSUTIL_MOD = psutil
        except Exception:
            _PSUTIL_MOD = None
    return _PSUTIL_MOD


def system_memory() -> MemoryStatus:
    """读取系统内存；任何失败都返回 unknown（total=0），不抛异常。"""
    total = avail = 0
    source = "unknown"
    ps = _psutil_module()
    if ps is not None:
        try:
            vm = ps.virtual_memory()
            total, avail = int(vm.total), int(vm.available)
            source = "psutil"
        except Exception:
            pass
    if not total:
        got = _win_memory() if os.name == "nt" else _posix_memory()
        if got:
            total, avail = got
            source = "win32" if os.name == "nt" else "procfs"
    rss = 0
    if ps is not None:
        try:
            rss = int(ps.Process().memory_info().rss)
        except Exception:
            rss = 0
    if not rss:
        rss = _win_rss() if os.name == "nt" else _posix_rss()
    used = max(0, total - avail)
    pct = (used / total * 100.0) if total else 0.0
    return MemoryStatus(total=total, available=avail, used=used,
                        process_rss=rss, percent=pct, source=source)


def format_bytes(n: float) -> str:
    n = float(max(0, n))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# ---------------------------------------------------------------- 预算

@dataclass
class MemoryBudget:
    """一次任务的内存预算（由 install() 计算并写回 cfg）。"""
    limit: int = 0                  # 允许本任务使用的上限
    usable: int = 0                 # 扣掉系统余量后的可用量
    available: int = 0              # 当前系统可用
    total: int = 0
    workers: int = 0
    batch_size: int = 1
    max_pixels: int = 0
    max_tier: str = "1080p"
    level: str = "ok"               # ok / tight / critical
    notes: list[str] = field(default_factory=list)
    stamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {"limit": self.limit, "usable": self.usable,
                "available": self.available, "total": self.total,
                "workers": self.workers, "batch_size": self.batch_size,
                "max_pixels": self.max_pixels, "max_tier": self.max_tier,
                "level": self.level, "notes": list(self.notes),
                "stamp": self.stamp}

    def describe(self) -> str:
        if not self.total:
            return "内存预算：未知（无法读取内存信息）"
        return (f"内存预算：上限 {format_bytes(self.limit)} · 可用 "
                f"{format_bytes(self.usable)} · workers {self.workers} · "
                f"batch {self.batch_size} · 最高 {self.max_tier}"
                f"（{format_bytes(self.max_pixels * _RENDER_BYTES_PER_PIXEL)}"
                f" 单帧渲染）/ 状态 {self.level}")


_TIER_BYTES = (("16K", 24 * GiB), ("8K", 12 * GiB), ("4K", 6 * GiB),
               ("2K", 3 * GiB), ("1080p", 0))


def suggest_max_tier(usable: int) -> str:
    """按可用内存给出最高分辨率档位（保守：宁可低一档，也别换页）。"""
    for name, need in _TIER_BYTES:
        if usable >= need:
            return name
    return "1080p"


def compute_budget(total: int, available: int, cfg_workers: int = 2,
                   cfg_batch: int = 1, mem_limit_gb: float = 0.0,
                   reserve_ratio: float = 0.25, max_workers: int = 2) -> MemoryBudget:
    """把"有多少内存"换算成"能开多少 worker / 多大 batch / 多高分辨率"。

    纯函数（不读系统、不写 cfg），便于单元测试。total=0 表示未知：此时
    不做任何下调，返回 `level="ok"`，避免在拿不到信息的平台上误伤。
    """
    b = MemoryBudget(total=int(total), available=int(available))
    if total <= 0:
        b.workers, b.batch_size = max(0, int(cfg_workers)), max(1, int(cfg_batch))
        b.max_pixels, b.max_tier, b.level = 7680 * 4320, "8K", "ok"
        b.notes.append("无法读取系统内存，内存管家不介入")
        return b

    ratio = min(0.6, max(0.05, float(reserve_ratio or 0.25)))
    limit = int(mem_limit_gb * GiB) if mem_limit_gb and mem_limit_gb > 0 else int(total)
    limit = min(limit, int(total))
    # 可用量取"系统当前可用"与"上限扣掉余量"的较小值
    usable = max(0, min(int(available), limit - int(limit * ratio)))
    b.limit, b.usable = limit, usable

    # --- workers：留出 1 个进程的位置给主进程/系统
    w_cap = max(0, int(usable * 0.30 // _WORKER_BYTES))
    b.workers = max(0, min(int(cfg_workers), int(max_workers), w_cap))

    # --- batch：至少 1，别把 batch 压到 0
    b_cap = max(1, int(usable * 0.35 // _SAMPLE_BYTES))
    b.batch_size = max(1, min(int(cfg_batch), b_cap))

    # --- 分辨率：单帧缓冲占可用内存的 15% 以内；再低就失去意义，按 360p 兜底
    b.max_pixels = max(_MIN_RENDER_PIXELS,
                       int(usable * 0.15 // _RENDER_BYTES_PER_PIXEL))
    b.max_tier = suggest_max_tier(usable)

    # --- 压力等级
    low = max(384 * MiB, int(total * 0.10))
    tight = max(1 * GiB, int(total * 0.25))
    if available < low:
        b.level = "critical"
    elif available < tight:
        b.level = "tight"
    else:
        b.level = "ok"
    if b.level == "critical":
        b.notes.append("可用内存极低：建议先关掉浏览器/其他程序再开始；"
                       "本任务会以最低画质运行，仍可能变慢")

    if b.workers < int(cfg_workers):
        b.notes.append(f"workers {cfg_workers} → {b.workers}（每 worker 约 "
                       f"{format_bytes(_WORKER_BYTES)}）")
    if b.batch_size < int(cfg_batch):
        b.notes.append(f"batch {cfg_batch} → {b.batch_size}（每条样本约 "
                       f"{format_bytes(_SAMPLE_BYTES)}）")
    if b.level != "ok":
        b.notes.append(f"可用内存偏低（{format_bytes(available)}），已进入 {b.level} 模式")
    return b


def cap_resolution(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    """把分辨率压到 max_pixels 以内（保持比例、偶数、不放大）。"""
    if width <= 0 or height <= 0 or max_pixels <= 0:
        return int(width), int(height)
    if width * height <= max_pixels:
        return int(width), int(height)
    scale = (max_pixels / float(width * height)) ** 0.5
    w = max(2, int(width * scale) // 2 * 2)
    h = max(2, int(height * scale) // 2 * 2)
    return w, h


# ---------------------------------------------------------------- 清缓存

# 各模块（如 render 的 cov3d 缓存）在导入时注册清理函数；这里集中调用，
# 避免内存管家反向 import torch/业务模块（本模块的设计约束）。
_CACHE_CLEARERS: list[Callable[[], Any]] = []


def register_cache_clearer(fn: Callable[[], Any]) -> None:
    """注册一个可回收缓存的清理函数（幂等；release_caches/压力回调会执行）。"""
    if fn not in _CACHE_CLEARERS:
        _CACHE_CLEARERS.append(fn)


def _run_cache_clearers() -> None:
    for fn in list(_CACHE_CLEARERS):
        try:
            fn()
        except Exception:
            pass


def release_caches(aggressive: bool = False) -> dict:
    """回收可交还给系统的内存（返回前后 RSS 与释放量）。

    - 先执行已注册的缓存清理函数（如大数组缓存），代价很小；
    - 默认只做 `gc.collect()`（+ CUDA 缓存），代价约几毫秒；
    - `aggressive=True` 追加平台级回收：Windows `EmptyWorkingSet`
      （把冷页移出工作集）、Linux `malloc_trim`。这把内存还给系统的
      效果最明显，但下次访问会重新缺页，所以只在"确实有压力"时用
      （内存管家巡检 / GUI 的「释放缓存」按钮），不要每轮训练都来一次。
    """
    before = system_memory().process_rss
    _run_cache_clearers()
    gc.collect()
    # 只在 torch 已经加载时清 CUDA 缓存：Web 服务/GUI 这类轻量进程
    # 不能为了“释放内存”反而先 import torch（3GB 机器上一次 import
    # 就是几百 MB 的常驻开销，而且会卡住接口几十秒）。
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    if aggressive and os.name == "nt":
        try:
            api = _winapi()
            if api:
                api["psapi"].EmptyWorkingSet(api["k32"].GetCurrentProcess())
        except Exception:
            pass
    elif aggressive:
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
    after = system_memory().process_rss
    freed = max(0, int(before) - int(after))
    return {"before": before, "after": after, "freed": freed}


def _trim_child_processes() -> None:
    """Windows 下把子进程（DataLoader worker）的工作集也压一压。

    只对当前进程的直接子进程里名字含 python 的进程操作，失败即忽略。
    """
    if os.name != "nt":
        return
    try:
        api = _winapi()
        if not api:
            return
        k32 = api["k32"]
        snap = k32.CreateToolhelp32Snapshot(2, 0)
        if not snap or snap == -1:
            return
        me = k32.GetCurrentProcessId()
        entry = _ProcessEntry32()
        entry.dwSize = ctypes.sizeof(entry)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if (entry.th32ParentProcessID == me
                    and "python" in entry.szExeFile.lower()):
                h = k32.OpenProcess(0x0100 | 0x0400, False, entry.th32ProcessID)
                if h:
                    api["psapi"].EmptyWorkingSet(h)
                    k32.CloseHandle(h)
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
        k32.CloseHandle(snap)
    except Exception:
        pass


# ---------------------------------------------------------------- torch 运行参数

def tune_runtime(max_threads: int = 4) -> dict:
    """低内存机器上收紧 torch 的线程数（>8GB 的机器不动）。

    torch 默认按 CPU 核数开线程，每线程都有独立的 arena/栈；在 3-4GB
    内存的机器上并行反而会加重换页，降到 4 线程通常更快也更稳。
    必须在真正开始计算前调用；导入 torch 失败时静默返回。
    """
    out = {"threads": 0, "interop": 0}
    st = system_memory()
    if not st.known or st.total > 8 * GiB:
        return out
    try:
        import torch  # type: ignore
        n = max(1, min(int(max_threads), os.cpu_count() or 1))
        torch.set_num_threads(n)
        out["threads"] = int(torch.get_num_threads())
        try:
            torch.set_num_interop_threads(1)
            out["interop"] = 1
        except Exception:
            pass
    except Exception:
        pass
    return out


# ---------------------------------------------------------------- 守护线程

class MemoryGuard(threading.Thread):
    """后台巡检：可用内存低于阈值时触发降级回调。

    - 守护线程（daemon），进程退出即消失；`stop()` 可显式结束；
    - 回调异常被吞掉并记录，绝不打断训练/生成；
    - `on_pressure` 只在"进入压力状态"时触发，恢复后重新武装，避免刷屏。
    """

    def __init__(self, interval: float = 5.0, threshold: int = 0,
                 on_pressure: Callable[[MemoryStatus], Any] | None = None,
                 on_recover: Callable[[MemoryStatus], Any] | None = None,
                 name: str = "memguard"):
        super().__init__(name=name, daemon=True)
        self.interval = max(1.0, float(interval or 5.0))
        self.threshold = int(threshold or 0)
        self.on_pressure = on_pressure
        self.on_recover = on_recover
        self._stop = threading.Event()
        self._armed = True
        self.pressure_events = 0
        self.last_status: MemoryStatus | None = None

    def _limit(self, st: MemoryStatus) -> int:
        if self.threshold > 0:
            return self.threshold
        if st.total:
            return max(384 * MiB, int(st.total * 0.10))
        return 512 * MiB

    def check_once(self) -> MemoryStatus:
        st = system_memory()
        self.last_status = st
        if not st.known:
            return st
        limit = self._limit(st)
        if st.available < limit:
            if self._armed:
                self._armed = False
                self.pressure_events += 1
                if self.on_pressure:
                    try:
                        self.on_pressure(st)
                    except Exception:
                        pass
        elif st.available > limit * 1.25:
            if not self._armed:
                self._armed = True
                if self.on_recover:
                    try:
                        self.on_recover(st)
                    except Exception:
                        pass
        return st

    def run(self) -> None:                       # pragma: no cover（线程体）
        while not self._stop.wait(self.interval):
            self.check_once()

    def stop(self) -> None:
        self._stop.set()
        if self.is_alive():
            self.join(timeout=max(1.0, self.interval + 1.0))


# ---------------------------------------------------------------- 装配入口

_STATE: dict[str, Any] = {"budget": None, "guard": None}


def current_budget() -> MemoryBudget | None:
    return _STATE.get("budget")


def current_guard() -> MemoryGuard | None:
    return _STATE.get("guard")


def stop_guard() -> None:
    g = _STATE.get("guard")
    if isinstance(g, MemoryGuard):
        g.stop()
    _STATE["guard"] = None


def _cfg_section(cfg: Any, name: str) -> dict:
    try:
        sec = cfg.get(name)
    except Exception:
        return {}
    return dict(sec or {}) if hasattr(sec, "keys") else {}


def _cfg_get_nested(cfg: Any, section: str, key: str, default: Any) -> Any:
    try:
        sec = cfg.get(section) or {}
        return sec.get(key, default)
    except Exception:
        return default


def install(cfg: Any, log: Callable[[str], None] | None = None,
            shared: Any = None, start_guard: bool = True) -> MemoryBudget:
    """按 cfg.system / cfg.train 计算预算、写回 cfg，并（可选）启动巡检。

    - 只在 `auto_downscale` 为真时下调 batch/workers/分辨率；
    - 未知内存（total=0）时原样返回，不做任何修改；
    - 记录到 `shared["mem_budget"]`（Manager dict），供 GUI 展示。
    """
    log = log or (lambda _m: None)
    st = system_memory()
    sys_cfg = _cfg_section(cfg, "system")
    workers = int(_cfg_get_nested(cfg, "train", "num_workers", 0) or 0)
    batch = int(_cfg_get_nested(cfg, "train", "batch_size", 1) or 1)

    budget = compute_budget(
        st.total, st.available, cfg_workers=workers, cfg_batch=batch,
        mem_limit_gb=float(sys_cfg.get("mem_limit_gb", 0) or 0),
        reserve_ratio=float(sys_cfg.get("reserve_ratio", 0.25) or 0.25),
        max_workers=int(sys_cfg.get("max_workers", 2) or 2))

    auto = bool(sys_cfg.get("auto_downscale", True))
    if st.known:
        log(f"[mem] {st.describe()}")
        log(f"[mem] {budget.describe()}")
        for note in budget.notes:
            log(f"[mem] {note}")
    else:
        log("[mem] 无法读取系统内存，内存管家不介入")

    if st.known and auto:
        try:
            train = cfg.get("train") or {}
            if budget.workers != workers:
                train["num_workers"] = budget.workers
            if budget.batch_size != batch:
                train["batch_size"] = budget.batch_size
            # 分辨率：仅在非自适应模式下直接压低；自适应模式降 max_tier
            gen = cfg.get("gen") or {}
            if not bool(gen.get("adaptive_resolution", True)):
                res = list(gen.get("resolution") or [0, 0])
                if len(res) == 2:
                    w, h = cap_resolution(int(res[0]), int(res[1]), budget.max_pixels)
                    if (w, h) != (int(res[0]), int(res[1])):
                        gen["resolution"] = [w, h]
                        log(f"[mem] 分辨率 {res[0]}x{res[1]} → {w}x{h}"
                            f"（单帧预算 {format_bytes(budget.max_pixels * _RENDER_BYTES_PER_PIXEL)}）")
            tiers = ["1080p", "2K", "4K", "8K", "16K"]
            cur = str(gen.get("max_tier", "8K"))
            if cur in tiers and budget.max_tier in tiers:
                if tiers.index(cur) > tiers.index(budget.max_tier):
                    gen["max_tier"] = budget.max_tier
                    log(f"[mem] 最高档位 {cur} → {budget.max_tier}")
        except Exception as e:                      # 配置结构异常也不影响训练
            log(f"[mem] 应用预算失败（忽略）：{type(e).__name__}: {e}")

    _STATE["budget"] = budget
    if shared is not None:
        try:
            shared["mem_budget"] = budget.as_dict()
            shared["mem_pressure"] = budget.level == "critical"
        except Exception:
            pass

    if start_guard and st.known and bool(sys_cfg.get("guard", True)):
        stop_guard()
        threshold = max(512 * MiB, int(st.total * 0.10))

        def _pressure(s: MemoryStatus) -> None:
            r = release_caches(aggressive=True)
            _trim_child_processes()
            log(f"[mem] 内存压力：可用 {format_bytes(s.available)}，"
                f"已清理缓存（释放 {format_bytes(r['freed'])}）")
            if shared is not None:
                try:
                    shared["mem_pressure"] = True
                except Exception:
                    pass

        def _recover(s: MemoryStatus) -> None:
            log(f"[mem] 内存恢复：可用 {format_bytes(s.available)}")
            if shared is not None:
                try:
                    shared["mem_pressure"] = False
                except Exception:
                    pass

        guard = MemoryGuard(interval=float(sys_cfg.get("guard_interval_s", 5) or 5),
                            threshold=threshold, on_pressure=_pressure,
                            on_recover=_recover)
        guard.start()
        _STATE["guard"] = guard
    return budget


def describe_plan() -> str:
    """给自检/GUI 用的一行摘要（不启动线程、不改配置）。"""
    st = system_memory()
    if not st.known:
        return "内存：无法读取（安装 psutil 可改善）"
    budget = compute_budget(st.total, st.available, cfg_workers=2, cfg_batch=4)
    return (f"总 {format_bytes(st.total)} · 可用 {format_bytes(st.available)}"
            f" · 本进程 {format_bytes(st.process_rss)} · 建议 workers "
            f"{budget.workers} / batch {budget.batch_size} / 最高 {budget.max_tier}")
