"""train.py — 训练子系统（独立进程）。

全自动流水线：数据爬取 -> 抽取/缓存 -> 按序训练全部自研模型。
- 权重已存在且未选“重新训练”则跳过
- 支持停止（当前 epoch 完成后保存退出）与断点续训（读取最新 checkpoint）
- loss 通过 Queue 回传 GUI 曲线，同时落 JSONL（logs/train.jsonl）

v15 修复/优化：
- B20：`run_epochs` 旧实现对 loader_fn() 反复求值（每个 epoch 重建 DataLoader，
  num_workers>0 时反复拉起 worker 进程）。现只构建一次并复用。
- B21：AMP 路径缺 GradScaler（fp16 梯度会溢出/下溢）；非有限 loss 会直接写坏
  参数。现按需启用 GradScaler，非有限 loss 跳过该批并告警。
- G1：不再有 `lambda: None` 占位阶段——每个模型都有真实训练函数；缺数据时
  显式记录跳过原因，而不是静默"训练成功"。
- G2：数据准备集中到 `prepare_datasets()`：raw 视频 -> 抽帧缓存 -> 渲染/超分/
  插帧/调色数据；程序性合成 text2shape/motion/physics 数据；音频轨抽取或谐波兜底。
- G3：权重名与生成侧一致（vocoder/mixer；旧代码训练 "audio.pth" 而生成侧
  读的是 "vocoder.pth"，等于白训）。
- G4：CascadeSR 分级训练并组装成完整 "sr.pth"（生成侧此前从不加载超分权重）。
- G5：每个阶段结束都落盘（旧实现只在 save_every_epochs 命中或停止时保存，
  epoch 数不整除时最后一次训练白跑）。
- G6：跳过/完成/失败三态汇总（`_SKIP_REASONS` + 结束时打印）。
- G7：JSONL 损失日志 + checkpoint 元数据（阶段/版本/epoch/配置指纹）。

对应技术文档 §4。
"""
from __future__ import annotations

# cuBLAS 工作区固定（确定性矩阵乘）：必须在 import torch / 首次创建 cuBLAS 句柄
# 之前设置。只有 CUDA 路径会读取该变量，CPU-only 环境无副作用。
import os
if os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cfg import Cfg
from flow import RectifiedFlow
from ipc import Event, Message
import memguard
from moe import STYLE_NAMES
from utils import (EMA, WarmupCosine, amp_dtype, apply_determinism, autocast,
                   count_parameters, get_device, load_checkpoint, make_optimizer,
                   save_checkpoint, save_rng_state, restore_rng_state, set_seed)

MODEL_VERSION = "v15"

# 权重名必须与 gen.py 的 `_load(name)` 一致（G3）
MODEL_ORDER = ["llm", "optimizer", "text_cond", "text2shape", "motion", "physics",
               "render", "sr", "interp", "color", "vocoder", "mixer", "edit"]

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv", ".ts"}


# ---------------------------------------------------------------- 训练器基座

def _make_grad_scaler(device: torch.device, enabled: bool):
    """fp16 + CUDA 才需要 GradScaler；bf16/CPU 返回 None（B21）。"""
    if not enabled or device.type != "cuda":
        return None
    if amp_dtype(device) != torch.float16:
        return None
    try:
        return torch.amp.GradScaler(device.type)
    except (AttributeError, TypeError):        # torch < 2.3
        return torch.cuda.amp.GradScaler()


class Trainer:
    """单模型训练循环：AMP + 余弦退火 + 梯度裁剪 + EMA + checkpoint。"""

    def __init__(self, name: str, cfg: Cfg, logq, shared, device: torch.device):
        self.name = name
        self.cfg = cfg
        self.logq = logq
        self.shared = shared
        self.device = device
        self.weights_dir = cfg.path("weights_dir")
        self.ckpt_path = self.weights_dir / f"{name}.ckpt"
        self.weight_path = self.weights_dir / f"{name}.pth"
        self.loss_log = cfg.path("logs_dir") / "train.jsonl"
        self._loss_buf: list[str] = []

    # ---------------------------------------------------------- 日志 / 状态

    def log(self, text: str) -> None:
        self.logq.put(Message.event(Event.LOG, text=f"[{self.name}] {text}"))

    def report_loss(self, step: int, loss: float, epoch: int | None = None) -> None:
        self.logq.put(Message.event(Event.LOSS, model=self.name, step=step,
                                    loss=float(loss)))
        rec = {"model": self.name, "step": int(step), "loss": float(loss),
               "epoch": epoch, "ts": time.time()}
        self._loss_buf.append(json.dumps(rec, ensure_ascii=False))
        if len(self._loss_buf) >= 20:          # 批量落盘，避免每步开文件
            self._flush_loss_log()

    def _flush_loss_log(self) -> None:
        if not self._loss_buf:
            return
        try:
            self.loss_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.loss_log, "a", encoding="utf-8") as f:
                f.write("\n".join(self._loss_buf) + "\n")
        except OSError as e:
            self.log(f"警告：损失日志写入失败（{e}）")
        self._loss_buf.clear()

    def should_stop(self) -> bool:
        return bool(self.shared.get("train_stop", False))

    def should_skip(self) -> bool:
        """跳过已完成阶段前先比对配置指纹（G7）。

        旧实现只看 ``weights/<name>.pth`` 是否存在，改了模型结构/超参后仍会
        静默复用旧权重。现在的策略：
        * retrain=true -> 不跳过（重新训练）；
        * 指纹一致 -> 跳过；
        * 指纹不一致 -> 抛错并给出修复指引（绝不静默使用旧结构权重）；
        * 旧权重没有指纹 -> 显式告警后跳过（保持既有权重目录可运行）。
        """
        if not self.weight_path.exists():
            return False
        if bool(self.shared.get("retrain", False)):
            return False
        cur = _cfg_fingerprint(self.cfg)
        try:
            meta = _read_weight_meta(self.weight_path)
        except Exception as e:
            self.log(f"警告：{self.name}.pth 元数据读取失败"
                     f"（{type(e).__name__}: {e}），无法确认配置一致，将重训该阶段")
            return False
        saved = meta.get("cfg_fingerprint")
        if saved == cur:
            return True
        if not saved:
            self.log(f"警告：{self.name}.pth 缺少配置指纹（旧权重），无法确认与当前"
                     "配置结构一致；按“权重已存在”跳过。若要绝对可复现，"
                     "请设置 train.retrain=true")
            return True
        raise RuntimeError(
            f"{self.name}.pth 的配置指纹 {saved} 与当前 {cur} 不一致"
            "（模型/数据目录等超参已变化）。为避免静默使用旧结构权重，"
            "请设置 train.retrain=true 重新训练该阶段")

    # ---------------------------------------------------------- checkpoint

    def _meta(self, model) -> dict:
        return {
            "model_version": MODEL_VERSION,
            "name": self.name,
            "params": count_parameters(model),
            "cfg_fingerprint": _cfg_fingerprint(self.cfg),
            "saved_at": time.time(),
        }

    def resume(self, model: torch.nn.Module, optimizer, ema: EMA | None = None,
               scaler=None) -> int:
        start_epoch = 0
        if not self.ckpt_path.exists():
            return 0
        ck = load_checkpoint(self.ckpt_path, map_location=self.device)
        ver = ck.get("meta", {}).get("model_version")
        if ver and ver != MODEL_VERSION:
            self.log(f"警告：checkpoint 版本 {ver} 与当前 {MODEL_VERSION} 不一致，"
                     f"按 strict=False 载入（可能丢失部分权重）")
        try:
            model.load_state_dict(ck["model"])
        except (RuntimeError, KeyError) as e:
            self.log(f"警告：权重结构与 checkpoint 不一致（{e.__class__.__name__}），"
                     f"改为 strict=False 载入")
            model.load_state_dict(ck.get("model", {}), strict=False)
        if optimizer is not None and "optimizer" in ck:
            try:
                optimizer.load_state_dict(ck["optimizer"])
            except (ValueError, KeyError) as e:
                self.log(f"警告：优化器状态无法恢复（{e}），从零开始")
        if ema is not None and "ema" in ck:
            try:
                ema.load_state_dict(ck["ema"])
            except (KeyError, RuntimeError):
                pass
        if scaler is not None and "scaler" in ck:
            try:
                scaler.load_state_dict(ck["scaler"])
                self.log("已恢复 AMP GradScaler 状态（续训可复现）")
            except (KeyError, ValueError, RuntimeError) as e:
                self.log(f"警告：GradScaler 状态无法恢复（{e}），从默认缩放开始")
        start_epoch = int(ck.get("epoch", 0)) + 1
        if "rng" in ck:
            restore_rng_state(ck["rng"])
        self.log(f"从 epoch {start_epoch} 续训")
        return start_epoch

    def save(self, model, optimizer, epoch: int, ema: EMA | None = None,
             extra: dict | None = None, scaler=None) -> None:
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch, "rng": save_rng_state(),
                 "meta": self._meta(model)}
        if ema:
            state["ema"] = ema.state_dict()
        if scaler is not None:
            try:
                state["scaler"] = scaler.state_dict()
            except Exception as e:
                self.log(f"警告：GradScaler 状态保存失败（{e}）")
        if extra:
            state["extra"] = extra
        save_checkpoint(state, self.ckpt_path)
        # 正式权重保存 EMA（若有）
        if ema:
            raw = {k: v.clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            save_checkpoint({"model": model.state_dict(), "meta": state["meta"]},
                            self.weight_path)
            model.load_state_dict(raw)
        else:
            save_checkpoint({"model": model.state_dict(), "meta": state["meta"]},
                            self.weight_path)
        self._flush_loss_log()

    # ---------------------------------------------------------- epoch 循环

    def run_epochs(self, model, optimizer, loader_fn: Callable[[], DataLoader],
                   loss_fn: Callable[[torch.nn.Module, dict, torch.Tensor], torch.Tensor],
                   epochs: int, log_every: int = 20) -> bool:
        """通用 epoch 循环。loss_fn(model, batch, sched) -> scalar loss。"""
        tcfg = self.cfg.train
        loader = loader_fn()                  # B20：只构建一次
        n_batches = len(loader)
        if n_batches == 0:
            self.log("数据集为空，跳过该阶段（不产生权重）")
            return False
        epochs = max(1, int(epochs))
        total_steps = epochs * n_batches
        lr_sched = WarmupCosine(tcfg["warmup_steps"], total_steps)
        ema = EMA(model, tcfg["ema_decay"])
        scaler = _make_grad_scaler(self.device, bool(tcfg.get("amp", True)))
        if scaler is not None:
            self.log("启用 fp16 GradScaler（B21）")
        # GradScaler 必须在 resume 之前创建，才能从 checkpoint 恢复缩放状态
        start = self.resume(model, optimizer, ema, scaler)
        if start >= epochs:
            self.log(f"已训满 {epochs} 个 epoch（checkpoint={start}），跳过")
            return False
        step = start * n_batches
        for epoch in range(start, epochs):
            if self.should_stop():
                self.log("收到停止指令，保存后退出")
                self.save(model, optimizer, epoch - 1 if epoch > start else 0, ema,
                          scaler=scaler)
                return True
            model.train()
            t0 = time.time()
            losses: list[float] = []
            for batch in loader:
                if self.should_stop():
                    break
                for g in optimizer.param_groups:
                    g["lr"] = tcfg["lr"] * lr_sched(step)
                with autocast(self.device, tcfg["amp"]):
                    loss = loss_fn(model, batch, None)
                if not torch.isfinite(loss):
                    self.log(f"警告：step {step} loss 非有限值，跳过该批（B21）")
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
                    optimizer.step()
                ema.update(model)
                losses.append(loss.item())
                step += 1
                if step % log_every == 0:
                    self.report_loss(step, float(np.mean(losses[-log_every:])), epoch)
            if losses:
                self.log(f"epoch {epoch + 1}/{epochs} loss={np.mean(losses):.4f} "
                         f"({time.time() - t0:.1f}s)")
            else:
                self.log(f"epoch {epoch + 1}/{epochs} 无有效 batch（已停止）")
            # 每轮结束把可回收的页还给系统：4GB 机器上训练几轮后工作集会膨胀，
            # 不回收就会把浏览器/系统挤进交换区（内存管家）。
            memguard.release_caches()
            if (epoch + 1) % max(1, int(tcfg["save_every_epochs"])) == 0:
                self.save(model, optimizer, epoch, ema, scaler=scaler)
        # G5：无论 epoch 数是否整除，训练结束都落盘
        self.save(model, optimizer, epochs - 1, ema, scaler=scaler)
        return True


def _cfg_fingerprint(cfg: Cfg) -> str:
    """配置指纹：影响权重结构的超参变化时给出提示（G7）。"""
    keys = ("model", "data_dir")
    try:
        blob = json.dumps({k: cfg.to_dict().get(k) for k in keys},
                          ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        blob = str(keys)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def _read_weight_meta(path: Path) -> dict:
    """只读取权重文件的 meta（mmap 避免把整个模型载入内存）。"""
    try:
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except TypeError:                       # torch < 2.1 没有 mmap/weights_only
        ck = torch.load(path, map_location="cpu")
    if not isinstance(ck, dict):
        return {}
    return dict(ck.get("meta") or {})


def _to_device(batch, device):
    if isinstance(batch, (list, tuple)):
        return [b.to(device) if torch.is_tensor(b) else b for b in batch]
    return batch.to(device) if torch.is_tensor(batch) else batch


# ---------------------------------------------------------------- 数据准备（G2）

def raw_videos(cfg: Cfg) -> list[Path]:
    raw = cfg.path("data_dir") / "raw"
    if not raw.exists():
        return []
    return sorted(p for p in raw.rglob("*")
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def _resize_nearest(arr: np.ndarray, max_side: int) -> np.ndarray:
    """无依赖降采样（步长切片，等价于最近邻）。"""
    h, w = arr.shape[:2]
    k = max(1, int(math.ceil(max(h, w) / max_side)))
    return np.ascontiguousarray(arr[::k, ::k])


def _open_clip_cache(cache: Path, log: Callable[[str], None]) -> np.ndarray | None:
    """按只读 memmap 打开抽帧缓存（不把整段视频帧读进常驻内存）。

    `np.load(mmap_mode="r")` 返回 ndarray 子类，索引/切片/len 语义与
    原先的常驻数组完全一致，但页由 OS 按需换入；10 条 512×512×120 的
    片段从 ~940MB 常驻降到只占用实际触碰过的页。
    """
    try:
        clip = np.load(cache, mmap_mode="r")
    except (OSError, ValueError, EOFError) as e:
        log(f"[train] 抽帧缓存损坏，重抽 {cache.stem}（{e}）")
        return None
    if clip.ndim != 4 or clip.shape[-1] != 3:
        log(f"[train] 抽帧缓存维度异常 {tuple(clip.shape)}，重抽 {cache.stem}")
        return None
    return clip


def build_frame_clips(cfg: Cfg, log: Callable[[str], None], should_stop,
                      fps: float | None = None, max_side: int = 512) -> list[np.ndarray]:
    """raw 视频 -> 抽帧缓存（data/frames/<name>.npy，uint8 (T,H,W,3)），可续跑。

    缓存命中与新建缓存都以**只读 memmap** 返回（旧实现整段常驻内存，
    10 条 512×512×120 就接近 1GB）；逐帧仍是同样的 uint8 数据与顺序。
    """
    from data import extract_frames
    fps = float(fps or cfg.train.get("frame_fps", 2.0))
    cap = int(cfg.train.get("frames_per_video", 120))
    cache_dir = cfg.path("data_dir") / "frames"
    cache_dir.mkdir(parents=True, exist_ok=True)
    clips: list[np.ndarray] = []
    for vid in raw_videos(cfg):
        if should_stop():
            break
        cache = cache_dir / (vid.stem + ".npy")
        if cache.exists():
            clip = _open_clip_cache(cache, log)
            if clip is not None:
                clips.append(clip)
                continue
        try:
            frames = [_resize_nearest(f, max_side)
                      for f in extract_frames(vid, target_fps=fps, max_frames=cap)]
        except Exception as e:                 # cv2 缺失 / 解码失败
            log(f"[train] 抽帧失败 {vid.name}: {type(e).__name__}: {e}")
            continue
        if len(frames) < 2:
            log(f"[train] {vid.name} 有效帧不足，忽略")
            continue
        clip_mem = np.stack(frames)
        del frames                             # 抽帧峰值只留这一条视频
        try:
            np.save(cache, clip_mem)
        except OSError as e:
            log(f"[train] 抽帧缓存写入失败（{e}）")
        else:
            mm = _open_clip_cache(cache, log)
            if mm is not None:
                del clip_mem
                clip_mem = mm
        clips.append(clip_mem)
        log(f"[train] 抽帧 {vid.name}: {len(clip_mem)} 帧")
    return clips


def build_audio_clips(cfg: Cfg, log: Callable[[str], None], should_stop,
                      n_synth: int = 16) -> list[np.ndarray]:
    """音频片段：优先从 raw 视频抽轨（ffmpeg，单声道 WAV），否则谐波合成兜底。"""
    sr = int(cfg.model["audio"]["sample_rate"])
    hop = int(cfg.model["audio"].get("hop", 256))
    seg = hop * 64                              # ≈0.74s
    clips: list[np.ndarray] = []
    for vid in raw_videos(cfg)[:8]:
        if should_stop() or len(clips) >= 64:
            break
        wav = _extract_audio(vid, sr, log)
        if wav is None:
            continue
        for s in range(0, max(0, len(wav) - seg), seg):
            clips.append(wav[s:s + seg].copy())
            if len(clips) >= 64:
                break
    if clips:
        log(f"[train] 抽取到 {len(clips)} 段真实音频")
        return clips
    log("[train] 未取到真实音频（缺 ffmpeg/视频无音轨），使用谐波合成音频兜底")
    rng = np.random.default_rng(7)
    t = np.arange(seg, dtype=np.float32) / sr
    for i in range(n_synth):
        f0 = float(rng.uniform(90.0, 320.0))
        env = np.exp(-3.0 * t / (seg / sr)).astype(np.float32)
        wave = sum(np.sin(2 * np.pi * f0 * (h + 1) * t) * (0.6 ** h)
                   for h in range(5)).astype(np.float32)
        clips.append((wave * env / (np.abs(wave).max() + 1e-6) * 0.8).astype(np.float32))
    return clips


def _extract_audio(video: Path, sr: int, log: Callable[[str], None]) -> np.ndarray | None:
    """ffmpeg 抽音轨 -> mono float32。失败返回 None（不中断训练）。"""
    import subprocess
    import tempfile
    import wave as wave_mod
    from utils import ffmpeg_bin
    try:
        exe = ffmpeg_bin()
    except RuntimeError as e:
        log(f"[train] {e}")
        return None
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "a.wav"
        cmd = [exe, "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", str(sr),
               "-acodec", "pcm_s16le", str(out)]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=180)
        except (subprocess.SubprocessError, OSError) as e:
            log(f"[train] 抽音轨失败 {video.name}: {type(e).__name__}")
            return None
        try:
            with wave_mod.open(str(out), "rb") as w:
                raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        except (wave_mod.Error, OSError) as e:
            log(f"[train] 读取音轨失败 {video.name}: {e}")
            return None
    return (raw.astype(np.float32) / 32768.0)


def build_shape_npz(cfg: Cfg, log: Callable[[str], None],
                    n_samples: int | None = None) -> Path | None:
    """程序性 text2shape 数据：图元并集的解析 SDF + 文本描述（可缓存）。

    真实 3D 数据集缺失时的自监督替代：模型学的是"文本 -> 解析 SDF 场"，
    与生成侧 Text2ShapeLDM 的接口完全一致。
    """
    res = int(cfg.model["text2shape"]["sdf_res"])
    n_samples = int(n_samples or cfg.train.get("shape_samples", 48))
    cache = cfg.path("data_dir") / "datasets" / f"shape_synth_{res}.npz"
    if cache.exists():
        return cache
    try:
        rng = np.random.default_rng(11)
        texts: list[str] = []
        grids = np.zeros((n_samples, res, res, res), dtype=np.float32)
        for i in range(n_samples):
            prims, text = _sample_primitives(rng)
            texts.append(text)
            grids[i] = _sdf_grid(res, prims)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, sdf=grids, texts=np.array(texts, dtype=object))
        log(f"[train] 生成程序性形状数据 {n_samples} 例 -> {cache.name}")
        return cache
    except (OSError, ValueError) as e:
        log(f"[train] 形状数据生成失败：{type(e).__name__}: {e}")
        return None


_SHAPE_WORDS = {0: "球体", 1: "立方体", 2: "圆柱体"}
_SHAPE_COLORS = ["红色", "蓝色", "绿色", "白色", "灰色", "黄色"]


def _sample_primitives(rng):
    """随机图元组合 + 中文描述。size 为半长（球体取半径）。"""
    n = int(rng.integers(1, 4))
    prims, parts = [], []
    for _ in range(n):
        kind = int(rng.integers(0, 3))
        c = rng.uniform(-0.4, 0.4, 3).tolist()
        s = rng.uniform(0.15, 0.45, 3).tolist()
        if kind == 0:
            s = [s[0]] * 3                          # 球体各轴相同
        prims.append((kind, c, s))
        parts.append(f"{_SHAPE_COLORS[int(rng.integers(len(_SHAPE_COLORS)))]}的"
                     f"{_SHAPE_WORDS[kind]}")
    return prims, "一个" + "和".join(parts)


def _sdf_grid(res: int, prims, bound: float = 1.5) -> np.ndarray:
    """解析 SDF 并集（内部为负），网格坐标与 shape.sdf_to_mesh 的空间约定一致。"""
    lin = np.linspace(-bound, bound, res, dtype=np.float32)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    out = np.full((res, res, res), 1e6, dtype=np.float32)
    for kind, c, s in prims:
        dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
        if kind == 0:                              # 球体
            d = np.sqrt(dx * dx + dy * dy + dz * dz) - s[0]
        elif kind == 1:                            # 立方体
            qx, qy, qz = np.abs(dx) - s[0], np.abs(dy) - s[1], np.abs(dz) - s[2]
            d = (np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2
                         + np.maximum(qz, 0) ** 2)
                 + np.minimum(np.maximum(np.maximum(qx, qy), qz), 0))
        else:                                      # 圆柱体（轴向 z）
            radial = np.sqrt(dx * dx + dy * dy) - s[0]
            d = np.maximum(radial, np.abs(dz) - s[2])
        np.minimum(out, d, out=out)
    return out


def build_motion_dataset(cfg: Cfg, log: Callable[[str], None]) -> list[np.ndarray]:
    """姿态序列：优先 data/poses/*.npy；否则用物理模拟轨迹合成 144 维序列。

    pose_dim=144 = 48 刚体 × 3 坐标，正好对上 motion 模型的输入宽度。
    """
    poses_dir = cfg.path("data_dir") / "poses"
    seqs: list[np.ndarray] = []
    if poses_dir.exists():
        for p in sorted(poses_dir.glob("*.npy")):
            try:
                seqs.append(np.load(p).astype(np.float32))
            except (OSError, ValueError) as e:
                log(f"[train] 姿态数据损坏 {p.name}: {e}")
    if seqs:
        return seqs
    from data import generate_physics_data
    dim = int(cfg.model["motion"]["pose_dim"])
    n_bodies = max(1, dim // 3)
    for seed in range(4):
        d = generate_physics_data(220, n_bodies, seed=seed)
        pos = d["pos"].reshape(len(d["pos"]), -1)
        seqs.append(np.ascontiguousarray(pos[:, :dim]).astype(np.float32))
    log(f"[train] 用物理轨迹合成 {len(seqs)} 段姿态序列（{dim} 维）")
    return seqs


def build_physics_dataset(cfg: Cfg, log: Callable[[str], None]):
    """物理数据：磁盘缓存 npz（避免每次训练重跑模拟）。"""
    from data import PhysicsDataset, generate_physics_data
    cache = cfg.path("data_dir") / "datasets" / "physics.npz"
    if cache.exists():
        try:
            with np.load(cache) as z:
                return PhysicsDataset({k: z[k] for k in ("pos", "vel", "acc")})
        except (OSError, ValueError, KeyError) as e:
            log(f"[train] 物理数据缓存损坏（{e}），重新生成")
    steps = int(cfg.train.get("physics_steps", 3000))
    data = generate_physics_data(steps)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **data)
    return PhysicsDataset(data)


class ShapeTextDataset(Dataset):
    """(sdf (1,res,res,res), text_ids (L,))；文本用 cfg 的 tokenizer 编码。"""

    def __init__(self, npz_path: Path, tokenizer, text_len: int = 32):
        with np.load(npz_path, allow_pickle=True) as z:
            self.sdf = z["sdf"]
            self.texts = [str(t) for t in z["texts"]]
        self.tokenizer = tokenizer
        self.text_len = text_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        ids = self.tokenizer.encode(self.texts[i], add_bos=True, add_eos=True)
        ids = (ids + [self.tokenizer.pad_id] * self.text_len)[:self.text_len]
        return (torch.from_numpy(self.sdf[i]).float().unsqueeze(0),
                torch.tensor(ids, dtype=torch.long))


class AudioPairDataset(Dataset):
    """声码器数据：波形 (1,L) + 对数梅尔 (n_mels,L/hop) + 说话人/情感 id。

    mel 帧数取 L//hop（log_mel center=True 会多一帧），保证 T = Tt × hop，
    与 MelVocoder.forward 的帧率校验一致。
    """

    def __init__(self, clips: list[np.ndarray], cfg: Cfg, hop: int = 256,
                 n_speakers: int = 32):
        from audio import log_mel
        self._log_mel = log_mel
        self.sr = int(cfg.model["audio"]["sample_rate"])
        self.n_mels = int(cfg.model["audio"]["n_mels"])
        self.hop = hop
        self.n_speakers = n_speakers
        self.clips = [c for c in clips if len(c) >= hop * 4]

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        wave = torch.from_numpy(np.ascontiguousarray(self.clips[i]))[None]
        # log_mel 接收 (B,T) 并返回 (B,n_mels,Tt)；这里去掉样本内的 batch 维，
        # 否则 DataLoader 叠加后变成 (B,1,n_mels,Tt)，声码器的 interpolate 会报 4D。
        mel = self._log_mel(wave, self.sr, self.n_mels, hop=self.hop)[0]
        tt = wave.shape[-1] // self.hop
        mel = mel[..., :tt]                        # 丢掉 center padding 多的那帧
        spk = torch.tensor(i % self.n_speakers, dtype=torch.long)
        emo = torch.tensor(i % 8, dtype=torch.long)
        return wave, mel, spk, emo                # wave (1,L), mel (n_mels,Tt)


class MixerDataset(Dataset):
    """混音数据：把长音频切成 3 轨 + 参考混音（解析混音器蒸馏，自监督）。"""

    def __init__(self, clips: list[np.ndarray], cfg: Cfg, n_tracks: int = 3,
                 feat_dim: int = 16):
        sr = int(cfg.model["audio"]["sample_rate"])
        hop = int(cfg.model["audio"].get("hop", 256))
        need = hop * 48 * n_tracks
        self.parts: list[list[np.ndarray]] = []
        for c in clips:
            if len(c) >= need:
                seg = len(c) // n_tracks
                self.parts.append([c[k * seg:(k + 1) * seg] for k in range(n_tracks)])
        self.sr = sr
        self.n_tracks = n_tracks
        self.feat_dim = feat_dim

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        tracks = self.parts[i]
        feats = torch.zeros(self.n_tracks, self.feat_dim)
        for k in range(self.n_tracks):
            feats[k, k % max(1, self.feat_dim - 1)] = 1.0
            feats[k, -1] = min(1.0, len(tracks[k]) / (self.sr * 30.0))
        audio = torch.stack([torch.from_numpy(np.ascontiguousarray(t)) for t in tracks])
        return feats, audio


def reference_mix(tracks: list[torch.Tensor], sample_rate: int) -> torch.Tensor:
    """参考混音：等功率声像按轨散开 + 统一增益（蒸馏目标）。"""
    from audio import apply_mix
    n = len(tracks)
    params = torch.zeros(1, n, 6)
    params[0, :, 0] = 1.0 / math.sqrt(max(n, 1))          # 增益
    if n > 1:
        params[0, :, 5] = torch.linspace(-0.8, 0.8, n)    # 声像散开
    params[0, :, 4] = 0.15                                # 少量混响
    return apply_mix(tracks, params, sample_rate)


class EditStateDataset(Dataset):
    """剪辑策略数据：(state (27,), reward)。奖励为无标注美学代理指标。

    reward = 对比度 + 锐度 + 运动幅度（归一化）：
    视觉质量越高奖励越高，可直接给 PPO 当优势基准（无需人工标注）。
    """

    def __init__(self, clips: list[np.ndarray], clip_len: int = 4, size: int = 64,
                 max_items: int = 256, seed: int = 3):
        self.samples: list[tuple[torch.Tensor, int]] = []
        rng = np.random.default_rng(seed)
        for c in clips:
            if len(c) < clip_len:
                continue
            starts = rng.integers(0, len(c) - clip_len + 1, size=8)
            for s in starts:
                self.samples.append((_resize_nearest_clip(c[s:s + clip_len], size),
                                     int(rng.integers(0, 8))))
                if len(self.samples) >= max_items:
                    break
            if len(self.samples) >= max_items:
                break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        clip, label = self.samples[i]
        from edit import shot_features
        x = torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255.0
        state = shot_features(x, label)
        sharp = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + \
            (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
        motion = (x[1:] - x[:-1]).abs().mean() if x.shape[0] > 1 else x.new_zeros(())
        reward = (x.std() * 2.0 + sharp * 6.0 + (1.0 - motion) * 0.5 - 1.0).clamp(-1, 1)
        return state, reward.float()


def _resize_nearest_clip(clip: np.ndarray, size: int) -> np.ndarray:
    h, w = clip.shape[1:3]
    ys = (np.arange(size) * h // size).clip(0, h - 1)
    xs = (np.arange(size) * w // size).clip(0, w - 1)
    return np.ascontiguousarray(clip[:, ys][:, :, xs])


def prepare_datasets(cfg: Cfg, tokenizer, log: Callable[[str], None],
                     should_stop, need: set[str]) -> dict:
    """按需准备数据（只做需要的抽取，避免无谓开销）。"""
    out: dict = {}
    wants_frames = bool(need & {"render", "sr", "interp", "color", "edit"})
    if wants_frames:
        clips = build_frame_clips(cfg, log, should_stop)
        out["clips"] = clips
        if not clips:
            log("[train] 提示：data/raw 下没有可用视频，渲染/超分/插帧/调色/剪辑"
                "阶段将跳过（可先运行爬取或在 GUI 里选择本地视频）")
    if "text2shape" in need:
        out["shape_npz"] = build_shape_npz(cfg, log)
    if "motion" in need:
        out["motion"] = build_motion_dataset(cfg, log)
    if "physics" in need:
        out["physics"] = build_physics_dataset(cfg, log)
    if need & {"vocoder", "mixer"}:
        out["audio"] = build_audio_clips(cfg, log, should_stop)
    return out


# ---------------------------------------------------------------- 各模型训练

def train_llm(tr: Trainer, tokenizer, corpus_ids: list[int]) -> bool:
    from data import LMDataset
    from llm import GPT, GPTConfig
    mcfg = dict(tr.cfg.model["llm"])
    mcfg["vocab_size"] = max(int(mcfg["vocab_size"]), tokenizer.real_vocab_size)
    mcfg["moe_kw"] = dict(tr.cfg.model["moe"])
    block = int(mcfg["block_size"])
    ds = LMDataset(corpus_ids, block)
    if len(ds) == 0:
        tr.log(f"语料 token 数 {len(corpus_ids)} 不足以切出 {block} 长样本，跳过 llm")
        return False
    model = GPT(GPTConfig(**mcfg)).to(tr.device)
    tr.log(f"LLM 参数量: {count_parameters(model) / 1e6:.1f}M（MoE 专家 "
           f"{tr.cfg.model['moe']['n_experts']}）")
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])
    tcfg = tr.cfg.train
    loader_fn = lambda: DataLoader(ds, batch_size=tcfg["batch_size"], shuffle=True,
                                   num_workers=tcfg["num_workers"],
                                   pin_memory=tr.device.type == "cuda",
                                   drop_last=True)
    n_styles = len(STYLE_NAMES)

    def loss_fn(model, batch, _):
        x, y = [b.to(tr.device) for b in batch]
        # 随机风格训练：每个 batch 随机一种风格，路由自发特化
        style = torch.randint(0, n_styles, (1,), device=tr.device)
        _, loss, _, aux = model(x[:, :-1], y[:, 1:], style=style)
        return loss + 0.01 * aux

    return tr.run_epochs(model, opt, loader_fn, loss_fn, tcfg["epochs"]["llm"])


def train_optimizer(tr: Trainer, tokenizer, pairs: list[tuple[str, str]]) -> bool:
    """pairs: (原始剧本文本, 目标 JSON 字符串)。"""
    from llm import OptimizerConfig, ScriptOptimizer
    if not pairs:
        tr.log("没有 (剧本, JSON) 训练对，跳过 optimizer")
        return False
    mcfg = dict(tr.cfg.model["optimizer"])
    mcfg["vocab_size"] = max(int(mcfg["vocab_size"]), tokenizer.real_vocab_size)
    block = int(mcfg["block_size"])
    model = ScriptOptimizer(OptimizerConfig(**mcfg)).to(tr.device)
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])

    def encode(s: str) -> torch.Tensor:
        ids = tokenizer.encode(s, add_bos=True, add_eos=True)[:block]
        return torch.tensor(ids + [tokenizer.pad_id] * (block - len(ids)), dtype=torch.long)

    data = [(encode(s), encode(t)) for s, t in pairs]
    loader_fn = lambda: DataLoader(data, batch_size=tr.cfg.train["batch_size"], shuffle=True)

    def loss_fn(model, batch, _):
        # DataLoader 已经把样本堆成 (B, block)，这里的 batch 是
        # [src_batch, tgt_batch]；旧写法又把 batch 当样本列表遍历，B=1 时
        # 直接 IndexError，B>1 时形状悄悄变成 (2, block)。
        src = batch[0].to(tr.device)
        tgt = batch[1].to(tr.device)
        tgt_in = torch.cat([torch.full((tgt.shape[0], 1), tokenizer.bos_id,
                                       device=tgt.device), tgt[:, :-1]], 1)
        mask = tgt != tokenizer.pad_id
        tgt_out = tgt.masked_fill(~mask, -100)
        _, loss = model(src, tgt_in, tgt_out)
        return loss

    return tr.run_epochs(model, opt, loader_fn, loss_fn, tr.cfg.train["epochs"]["optimizer"])


def restore_text_cond(tr: Trainer, text_encoder) -> bool:
    """把已保存的文本条件编码器载回内存，保证训练条件与生成端一致。

    旧权重目录没有 text_cond.pth 时只告警、继续用新初始化编码器（不崩溃），
    训练结束会保存一份供生成端加载。
    """
    if not tr.weight_path.exists():
        tr.log("警告：旧权重缺少 text_cond.pth；本次使用新初始化的文本条件编码器，"
               "训练结束后会保存 text_cond.pth（生成端将加载同一权重）")
        return False
    if bool(tr.shared.get("retrain", False)):
        tr.log("retrain：文本条件编码器使用新初始化（结束后覆盖 text_cond.pth）")
        return False
    try:
        ck = load_checkpoint(tr.weight_path, map_location=tr.device)
        text_encoder.load_state_dict(ck["model"])
    except (RuntimeError, KeyError, ValueError) as e:
        tr.log(f"警告：text_cond.pth 无法载入（{type(e).__name__}: {e}），"
               "使用新初始化并在训练结束后覆盖")
        return False
    tr.log("已载入 text_cond.pth（训练/生成条件编码保持一致）")
    return True


def save_text_cond(tr: Trainer, text_encoder) -> bool:
    save_checkpoint({"model": text_encoder.state_dict(),
                     "meta": tr._meta(text_encoder)}, tr.weight_path)
    tr.log("文本条件编码器已保存 text_cond.pth（生成端将加载同一权重）")
    return True


def train_text2shape(tr: Trainer, text_encoder, dataset, tokenizer) -> bool:
    from shape import Text2ShapeLDM
    if dataset is None or len(dataset) == 0:
        tr.log("没有形状数据，跳过 text2shape")
        return False
    mcfg = tr.cfg.model["text2shape"]
    moe_kw = dict(tr.cfg.model["moe"])
    model = Text2ShapeLDM(mcfg["latent_ch"], mcfg["base_ch"],
                          tr.cfg.model["text_cond_dim"], moe_kw=moe_kw).to(tr.device)
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])
    flow = RectifiedFlow(device=tr.device)
    loader_fn = lambda: DataLoader(dataset, batch_size=tr.cfg.train["batch_size"],
                                   shuffle=True, drop_last=True)
    n_styles = len(STYLE_NAMES)

    def loss_fn(model, batch, _):
        sdf, text_ids = [b.to(tr.device) for b in batch]
        with torch.no_grad():
            cond = text_encoder(text_ids)
        style = torch.randint(0, n_styles, (1,), device=tr.device)
        return model.training_loss(sdf, cond, flow, style=style)

    return tr.run_epochs(model, opt, loader_fn, loss_fn,
                         tr.cfg.train["epochs"]["text2shape"])


def train_motion(tr: Trainer, text_encoder, dataset) -> bool:
    from data import MotionSeqDataset
    from motion import MotionDiffusion
    mcfg = tr.cfg.model["motion"]
    horizon = int(mcfg["horizon"])
    ds = dataset if isinstance(dataset, MotionSeqDataset) else \
        MotionSeqDataset(dataset, horizon)
    if len(ds) == 0:
        tr.log(f"没有长度 ≥{horizon} 的姿态序列，跳过 motion")
        return False
    moe_kw = dict(tr.cfg.model["moe"])
    model = MotionDiffusion(mcfg["pose_dim"], horizon, mcfg["base_ch"],
                            tr.cfg.model["text_cond_dim"], moe_kw=moe_kw).to(tr.device)
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])
    flow = RectifiedFlow(device=tr.device)
    loader_fn = lambda: DataLoader(ds, batch_size=tr.cfg.train["batch_size"],
                                   shuffle=True, drop_last=True)
    n_styles = len(STYLE_NAMES)

    def loss_fn(model, batch, _):
        poses, state = [b.to(tr.device) for b in batch]
        text_ids = torch.zeros(poses.shape[0], 4, dtype=torch.long, device=tr.device)
        with torch.no_grad():
            cond = text_encoder(text_ids)
        style = torch.randint(0, n_styles, (1,), device=tr.device)
        return model.training_loss(poses, cond, state, flow, style=style)

    return tr.run_epochs(model, opt, loader_fn, loss_fn, tr.cfg.train["epochs"]["motion"])


def train_physics(tr: Trainer, dataset) -> bool:
    from physics import PhysicsGNN, PhysicsSimulator, build_radius_graph
    if dataset is None or len(dataset) == 0:
        tr.log("物理数据为空，跳过 physics")
        return False
    mcfg = tr.cfg.model["physics"]
    model = PhysicsGNN(mcfg["hidden"], mcfg["n_layers"]).to(tr.device)
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])
    loader_fn = lambda: DataLoader(dataset, batch_size=1, shuffle=True)

    def loss_fn(model, batch, _):
        pos, vel, acc = [b.squeeze(0).to(tr.device) for b in batch]
        n = pos.shape[0]
        # 世界状态里的 shape_latent 固定 16 维（world.Character），PhysicsGNN
        # 的输入宽度也是按 16 定义的；cfg 值不同只提示、不照做，避免矩阵乘崩。
        if int(mcfg.get("shape_latent", 16)) != 16:
            tr.log(f"physics.shape_latent={mcfg.get('shape_latent')} 与世界状态"
                   f"（16 维）不一致，按 16 维训练")
        latent = torch.zeros(n, 16, device=tr.device)
        cls = torch.zeros(n, dtype=torch.long, device=tr.device)
        x = PhysicsSimulator.make_node_features(pos, vel, latent, cls)
        pred = model(x, pos, build_radius_graph(pos))
        return F.mse_loss(pred[:, :3], acc)

    return tr.run_epochs(model, opt, loader_fn, loss_fn, tr.cfg.train["epochs"]["physics"])


def train_render(tr: Trainer, clips: list[np.ndarray], max_frames: int = 512) -> bool:
    """高斯泼溅自监督重建：对抽帧视频拟合高斯参数（文档 §6.4）。

    训练目标帧（每视频均匀取样），分辨率插值到 cfg.gen["render_res"]。
    """
    from render import Camera, GaussianRenderer, GaussianSet, render_loss
    if not clips:
        tr.log("没有抽帧数据，跳过 render")
        return False
    frames: list[tuple[int, int]] = []      # (clip 下标, 帧下标)：按需读取，不常驻
    per = max(1, max_frames // max(1, len(clips)))
    for ci, c in enumerate(clips):
        idx = np.linspace(0, len(c) - 1, min(per, len(c))).astype(int)
        frames.extend((ci, int(i)) for i in idx)
    if len(frames) < 2:
        tr.log("可用帧不足，跳过 render")
        return False
    res = tr.cfg.gen["render_res"]
    n = min(int(tr.cfg.gen["gaussians_per_scene"]), int(tr.cfg.train.get("render_gaussians", 20000)))
    gauss = GaussianSet(n).to(tr.device)
    renderer = GaussianRenderer().to(tr.device)
    opt = make_optimizer(gauss.parameters(), tr.cfg.train["lr"], 0.0)
    cam = Camera(torch.tensor([0.0, 0.0, 5.0]), torch.tensor([0.0, 0.0, 0.0]),
                 1.0, int(res[0]), int(res[1]))
    loader_fn = lambda: DataLoader(list(range(len(frames))), batch_size=1, shuffle=True)

    def loss_fn(model, batch, _):
        ci, fi = frames[int(batch[0][0])]
        # 复制成可写数组：memmap 只读视图直接 from_numpy 会触发 PyTorch 告警
        target = torch.from_numpy(np.array(clips[ci][fi])).float()
        target = target.permute(2, 0, 1)[None]
        target = F.interpolate(target, size=(int(res[1]), int(res[0])),
                               mode="area", antialias=False)[0] / 255.0
        pred, _ = renderer(gauss, cam)
        return render_loss(pred, target)

    return tr.run_epochs(gauss, opt, loader_fn, loss_fn,
                         tr.cfg.train["epochs"]["render"])


def _sr_stage_ckpt(cfg: Cfg, stage: int) -> Path:
    return cfg.path("weights_dir") / f"sr_stage{stage}.ckpt"


def train_sr(tr: Trainer, clips: list[np.ndarray], n_stages: int = 2) -> bool:
    """级联超分：逐级训练 VideoSRFlow，最后组装为完整 "sr.pth"（G4）。

    组装后的 state_dict 键名与生成侧 CascadeSR.stages.{k}.* 一致，
    gen.py 直接 load_state_dict(strict=False) 即可生效。
    """
    from data import SRPairsDataset
    from enhance import CascadeSR
    from enhance import VideoSRFlow
    if not clips:
        tr.log("没有抽帧数据，跳过 sr")
        return False
    mcfg = tr.cfg.model["sr"]
    window = int(mcfg["window"])
    ds = SRPairsDataset(clips, window, scale=2)
    if len(ds) == 0:
        tr.log(f"抽帧片段不足 {window} 帧，跳过 sr")
        return False
    moe_kw = dict(tr.cfg.model["moe"])
    n_stages = max(1, int(n_stages))
    loader_fn = lambda: DataLoader(ds, batch_size=1, shuffle=True)
    n_styles = len(STYLE_NAMES)
    stage_paths: list[Path] = []
    trained_any = False

    for k in range(n_stages):
        st = Trainer(f"sr_stage{k}", tr.cfg, tr.logq, tr.shared, tr.device)
        if st.should_skip():
            st.log("权重已存在，跳过该级")
            stage_paths.append(st.weight_path)
            continue
        model = VideoSRFlow(mcfg["base_ch"], window, moe_kw=moe_kw).to(tr.device)
        opt = make_optimizer(model.parameters(), tr.cfg.train["lr"],
                             tr.cfg.train["weight_decay"])
        flow = RectifiedFlow(device=tr.device)

        def loss_fn(model, batch, _, flow=flow):
            hr, lr = [b.to(tr.device) for b in batch]
            style = torch.randint(0, n_styles, (1,), device=tr.device)
            return model.training_loss(hr, lr, flow, style=style)

        ok = st.run_epochs(model, opt, loader_fn, loss_fn, tr.cfg.train["epochs"]["sr"])
        trained_any = trained_any or ok
        if st.weight_path.exists():
            stage_paths.append(st.weight_path)

    # 组装：把每一级权重塞进 CascadeSR，导出 sr.pth（键名 → stages.{k}.*）
    if stage_paths:
        cascade = CascadeSR(mcfg["base_ch"], window, n_stages, moe_kw=moe_kw).to(tr.device)
        for k, p in enumerate(stage_paths[:n_stages]):
            try:
                ck = load_checkpoint(p, map_location=tr.device)
                cascade.stages[k].load_state_dict(ck["model"])
            except (RuntimeError, KeyError, IndexError) as e:
                tr.log(f"警告：超分第 {k} 级权重装配失败（{type(e).__name__}: {e}）")
        save_checkpoint({"model": cascade.state_dict(),
                         "meta": tr._meta(cascade)}, tr.weight_path)
        tr.log(f"已组装 sr.pth（{len(cascade.stages)} 级级联）")
    if not trained_any and tr.should_skip():
        tr.log("超分权重已存在，跳过")
    return trained_any


def train_interp(tr: Trainer, clips: list[np.ndarray]) -> bool:
    from data import SRPairsDataset
    from enhance import FlowInterpolator
    if not clips:
        tr.log("没有抽帧数据，跳过 interp")
        return False
    ds = SRPairsDataset(clips, window=3, scale=1)
    if len(ds) == 0:
        tr.log("抽帧片段不足 3 帧，跳过 interp")
        return False
    mcfg = tr.cfg.model["interp"]
    model = FlowInterpolator(mcfg["base_ch"]).to(tr.device)
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])
    loader_fn = lambda: DataLoader(ds, batch_size=1, shuffle=True)

    def loss_fn(model, batch, _):
        hr, _ = [b.to(tr.device) for b in batch]
        a, mid, b = hr[:, 0], hr[:, hr.shape[1] // 2], hr[:, -1]
        return F.l1_loss(model(a, b, 0.5), mid)

    return tr.run_epochs(model, opt, loader_fn, loss_fn, tr.cfg.train["epochs"]["interp"])


def train_color(tr: Trainer, clips: list[np.ndarray]) -> bool:
    from data import SRPairsDataset
    from enhance import LUTNet, apply_lut, lut_temporal_loss
    mcfg = tr.cfg.model["color"]
    window = int(mcfg["window"])
    ds = SRPairsDataset(clips, window + 2, scale=1) if clips else None
    if ds is None or len(ds) == 0:
        tr.log(f"没有长度 ≥{window + 2} 的抽帧片段，跳过 color")
        return False
    model = LUTNet(mcfg["lut_size"],
                   in_max=float(mcfg.get("in_max", 0) or 0),
                   sample_size=int(mcfg.get("sample_size", 256) or 0)).to(tr.device)
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])
    loader_fn = lambda: DataLoader(ds, batch_size=1, shuffle=True)

    def loss_fn(model, batch, _):
        hr, _ = [b.to(tr.device) for b in batch]
        x1 = hr[:, :window]
        x2 = hr[:, 2:window + 2]
        lut1, lut2 = model(x1), model(x2)
        # 自监督：LUT 应近似恒等（不改变画面）
        rec = F.l1_loss(apply_lut(x1, lut1, mcfg["lut_size"]), x1) + \
            F.l1_loss(apply_lut(x2, lut2, mcfg["lut_size"]), x2)
        smooth = lut_temporal_loss(torch.cat([lut1, lut2], 0))
        return rec * 0.1 + smooth * 0.05 + (lut1.abs().mean() + lut2.abs().mean()) * 1e-4

    return tr.run_epochs(model, opt, loader_fn, loss_fn, tr.cfg.train["epochs"]["color"])


def train_vocoder(tr: Trainer, clips: list[np.ndarray]) -> bool:
    """声码器：mel -> 波形流匹配（权重名 vocoder.pth，与生成侧一致）。"""
    from audio import MelVocoder
    if not clips:
        tr.log("没有音频片段，跳过 vocoder")
        return False
    acfg = tr.cfg.model["audio"]
    hop = int(acfg.get("hop", 256))
    n_spk = int(acfg.get("n_speakers", 32))
    ds = AudioPairDataset(clips, tr.cfg, hop=hop, n_speakers=n_spk)
    if len(ds) == 0:
        tr.log("音频片段过短，跳过 vocoder")
        return False
    model = MelVocoder(int(acfg["n_mels"]), int(acfg["vocoder_ch"]),
                       n_speakers=n_spk).to(tr.device)
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])
    flow = RectifiedFlow(device=tr.device)
    loader_fn = lambda: DataLoader(ds, batch_size=int(tr.cfg.train.get("audio_batch", 4)),
                                   shuffle=True, drop_last=True)

    def loss_fn(model, batch, _):
        wave, mel, spk, emo = [b.to(tr.device) for b in batch]
        return model.training_loss(wave, mel, spk, emo, flow)

    return tr.run_epochs(model, opt, loader_fn, loss_fn, tr.cfg.train["epochs"]["audio"])


def train_mixer(tr: Trainer, clips: list[np.ndarray]) -> bool:
    """混音 GCN：以解析参考混音为目标的蒸馏训练（自监督）。"""
    from audio import MixerGCN, apply_mix, build_mixer_adj
    if not clips:
        tr.log("没有音频片段，跳过 mixer")
        return False
    n_tracks = int(tr.cfg.train.get("mixer_tracks", 3))
    ds = MixerDataset(clips, tr.cfg, n_tracks=n_tracks)
    if len(ds) == 0:
        tr.log(f"音频片段不足 {n_tracks} 段，跳过 mixer")
        return False
    model = MixerGCN().to(tr.device)
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])
    sr = int(tr.cfg.model["audio"]["sample_rate"])
    adj = build_mixer_adj(n_tracks, tr.device)
    loader_fn = lambda: DataLoader(ds, batch_size=1, shuffle=True)

    def loss_fn(model, batch, _):
        feats, audio = batch[0].to(tr.device), batch[1].to(tr.device)
        tracks = [audio[0, k] for k in range(audio.shape[1])]
        target = reference_mix(tracks, sr)
        adj_b = adj.expand(feats.shape[0], -1, -1)
        params = model(feats, adj_b)
        mixed = apply_mix(tracks, params, sr)
        return F.l1_loss(mixed, target)

    return tr.run_epochs(model, opt, loader_fn, loss_fn, tr.cfg.train["epochs"]["audio"])


def train_edit(tr: Trainer, clips: list[np.ndarray]) -> bool:
    """剪辑策略 PPO：状态 = 镜头特征，奖励 = 无标注美学代理指标。"""
    from edit import EditorPolicy, ppo_update
    ds = EditStateDataset(clips) if clips else None
    if ds is None or len(ds) == 0:
        tr.log("没有抽帧数据，跳过 edit")
        return False
    model = EditorPolicy().to(tr.device)
    opt = make_optimizer(model.parameters(), tr.cfg.train["lr"], tr.cfg.train["weight_decay"])
    epochs = max(1, int(tr.cfg.train["epochs"]["edit"]))
    batch_size = int(tr.cfg.train.get("edit_batch", 32))
    loader_fn = lambda: DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    loader = loader_fn()
    if len(loader) == 0:
        tr.log("剪辑数据不足一个 batch，跳过 edit")
        return False
    start = tr.resume(model, opt)
    if start >= epochs:
        tr.log(f"已训满 {epochs} 个 epoch，跳过")
        return False
    step = start * len(loader)
    for epoch in range(start, epochs):
        if tr.should_stop():
            tr.log("收到停止指令，保存后退出")
            tr.save(model, opt, max(0, epoch - 1))
            return True
        losses: list[float] = []
        for states, rewards in loader:
            states, rewards = states.to(tr.device), rewards.to(tr.device)
            logits, _, value = model(states)
            dist = torch.distributions.Categorical(logits=logits)
            acts = dist.sample()
            logp = dist.log_prob(acts).detach()
            stats = ppo_update(model, opt, states, acts, logp,
                               rewards - value.detach(), rewards, epochs=2)
            losses.append(float(stats["pi_loss"]))
            step += 1
            if step % 20 == 0:
                tr.report_loss(step, float(np.mean(losses[-20:])), epoch)
        if losses:
            tr.log(f"epoch {epoch + 1}/{epochs} pi_loss={np.mean(losses):.4f} "
                   f"平均奖励={float(rewards.mean()):.3f}")
        if (epoch + 1) % max(1, int(tr.cfg.train["save_every_epochs"])) == 0:
            tr.save(model, opt, epoch)
    tr.save(model, opt, epochs - 1)
    return True


# ---------------------------------------------------------------- 主调度

def _synth_optimizer_pairs(cfg: Cfg, tokenizer, n: int = 64) -> list[tuple[str, str]]:
    """从语料/模板合成 (剧本, JSON) 训练对（自监督：原文 -> 结构化 JSON）。"""
    from gen import GenerationPipeline
    corpus: list[str] = []
    ann = cfg.path("data_dir") / "annotations"
    if ann.exists():
        for p in sorted(ann.glob("*.txt"))[:200]:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            corpus.extend([s.strip() for s in txt.split("\n\n") if s.strip()])
    if not corpus:
        corpus = ["角色李明推开仓库大门，雨水顺着屋檐落下。他看见小美站在阴影里。"
                  "李明：你还是来了。", "海边黄昏，两个孩子在沙滩上追逐风筝。"]
    rng = np.random.default_rng(5)
    pairs: list[tuple[str, str]] = []
    for i in range(n):
        text = corpus[int(rng.integers(len(corpus)))]
        js = GenerationPipeline._fallback_script(text)
        pairs.append((text, json.dumps(js, ensure_ascii=False)))
    return pairs


def _resolve_training_data(cfg: Cfg, tokenizer, log, should_stop) -> dict:
    """收集通用训练数据：文本语料 + 抽取/合成数据集。"""
    data: dict = {}
    # 语料（LM / optimizer）
    ann = cfg.path("data_dir") / "annotations"
    corpus: list[str] = []
    if ann.exists():
        for p in sorted(ann.glob("*.txt")):
            try:
                corpus.append(p.read_text(encoding="utf-8", errors="ignore"))
            except OSError as e:
                log(f"[train] 语料读取失败 {p.name}: {e}")
    if not corpus:
        log("[train] 未找到 data/annotations/*.txt，使用内置种子语料")
        corpus = ["Nodus filmaker 自研语料：剧本 场景 角色 对白 动作 光影。" * 200]
    data["corpus"] = corpus
    return data


def run_training_process(cfg_path: str | None, logq, shared) -> None:
    """训练进程入口（由 GUI 子进程调用）。"""
    from cfg import load_cfg
    from utils import setup_logging
    cfg = load_cfg(cfg_path)
    logger = setup_logging("train", cfg.path("logs_dir", create=True))
    set_seed(42)
    det = bool(cfg.get("deterministic", True))
    apply_determinism(det)
    logger.info("[train] deterministic=%s（cudnn.deterministic / warn_only）", det)
    device = get_device()
    shared["train_running"] = True
    logq.put(Message.event(Event.LOG, text=f"[train] 训练进程启动，设备: {device}"))

    skipped: dict[str, str] = {}
    trained: list[str] = []

    def log(text: str) -> None:
        logger.info(text)                       # H9：同时落盘 logs/train.log
        logq.put(Message.event(Event.LOG, text=text))

    def skip(name: str, reason: str) -> None:
        skipped[name] = reason
        log(f"[train] 跳过 {name}：{reason}")

    def should_stop() -> bool:
        return bool(shared.get("train_stop", False))

    # 内存管家：按可用内存下调 workers/batch、限制 torch 线程数，并启动巡检。
    # 放在 try 之前：即使后续阶段失败，预算信息也已经写进 shared 供 GUI 展示。
    budget = memguard.install(cfg, log=log, shared=shared)
    tuned = memguard.tune_runtime()
    if tuned.get("threads"):
        log(f"[mem] torch 线程数限制为 {tuned['threads']}（低内存机器）")
    log(f"[train] 实际 batch={cfg.train['batch_size']} "
        f"workers={cfg.train['num_workers']}（内存预算 {budget.level}）")

    try:
        # 0. 可选爬取（多来源/去重/续跑/配额；失败不阻断后续阶段）
        crawl_cfg = dict(cfg.train.get("crawl") or {})
        if crawl_cfg.get("enable", True) and (crawl_cfg.get("keywords") or []):
            try:
                from crawl import search_and_download
                videos = search_and_download(
                    crawl_cfg.get("keywords") or [],
                    int(crawl_cfg.get("max_videos_per_keyword", 1000)),
                    cfg.path("data_dir", create=True) / "raw",
                    min_duration=int(crawl_cfg.get("min_duration", 30)),
                    min_height=int(crawl_cfg.get("min_height", 1080)),
                    min_likes=int(crawl_cfg.get("min_likes", 0)),
                    log=log, should_stop=should_stop, crawl_cfg=crawl_cfg)
                log(f"[train] 爬取完成：本次下载 {len(videos)} 个视频")
            except Exception as e:
                log(f"[train] 爬取失败（不阻断训练）：{type(e).__name__}: {e}")

        # 1. 分词器
        from tokenizer import BPETokenizer
        tok_path = cfg.path("data_dir") / "datasets" / "bpe.json"
        text_data = _resolve_training_data(cfg, None, log, should_stop)
        if tok_path.exists():
            tokenizer = BPETokenizer.load(tok_path)
        else:
            tokenizer = BPETokenizer(int(cfg.model["llm"]["vocab_size"]))
            tokenizer.train(text_data["corpus"])
            tok_path.parent.mkdir(parents=True, exist_ok=True)
            tokenizer.save(tok_path)
        log(f"[train] 分词器就绪：词表 {tokenizer.real_vocab_size}")

        # 2. 文本编码器（text2shape / motion 共用）
        from data import MotionSeqDataset, load_corpus_ids
        from llm import TextConditioner
        text_encoder = TextConditioner(tokenizer.real_vocab_size,
                                       cfg.model["text_cond_dim"]).to(device)
        restore_text_cond(Trainer("text_cond", cfg, logq, shared, device),
                          text_encoder)

        # 3. 数据准备（G2：按需抽取/合成，全部带缓存；已完成阶段不需要数据）
        # G7：待训练阶段不能只看权重是否存在——指纹不一致的阶段会重训，
        # 这里必须同样判定，否则数据不会准备，重训阶段只能空跑。
        cur_fp = _cfg_fingerprint(cfg)

        def _needs_training(name: str) -> bool:
            if bool(shared.get("retrain", False)):
                return True
            p = cfg.path("weights_dir") / f"{name}.pth"
            if not p.exists():
                return True
            try:
                meta = _read_weight_meta(p)
            except Exception:
                return True
            saved = meta.get("cfg_fingerprint")
            return bool(saved) and saved != cur_fp

        pending = [n for n in MODEL_ORDER if _needs_training(n)]
        log(f"[train] 待训练阶段：{pending or '-'}")
        prepared = prepare_datasets(cfg, tokenizer, log, should_stop, set(pending))
        clips = prepared.get("clips") or []

        shape_ds = None
        npz = prepared.get("shape_npz")
        if npz is not None:
            shape_ds = ShapeTextDataset(npz, tokenizer)

        corpora_ids = load_corpus_ids(text_data["corpus"], tokenizer,
                                      cfg.path("data_dir") / "datasets" / "lm_ids.json")
        opt_pairs = _synth_optimizer_pairs(cfg, tokenizer)

        # 4. 按序训练（跳过已完成/无数据）
        stages: dict[str, Callable[[Trainer], bool]] = {
            "llm": lambda tr: train_llm(tr, tokenizer, corpora_ids),
            "optimizer": lambda tr: train_optimizer(tr, tokenizer, opt_pairs),
            "text_cond": lambda tr: save_text_cond(tr, text_encoder),
            "text2shape": lambda tr: train_text2shape(tr, text_encoder, shape_ds, tokenizer),
            "motion": lambda tr: train_motion(tr, text_encoder,
                                              MotionSeqDataset(prepared.get("motion") or [],
                                                               int(cfg.model["motion"]["horizon"]))),
            "physics": lambda tr: train_physics(tr, prepared.get("physics")),
            "render": lambda tr: train_render(tr, clips),
            "sr": lambda tr: train_sr(tr, clips,
                                      n_stages=int(cfg.train.get("sr_stages", 2))),
            "interp": lambda tr: train_interp(tr, clips),
            "color": lambda tr: train_color(tr, clips),
            "vocoder": lambda tr: train_vocoder(tr, prepared.get("audio") or []),
            "mixer": lambda tr: train_mixer(tr, prepared.get("audio") or []),
            "edit": lambda tr: train_edit(tr, clips),
        }

        for name in MODEL_ORDER:
            if should_stop():
                break
            tr = Trainer(name, cfg, logq, shared, device)
            if tr.should_skip():
                log(f"[train] 跳过 {name}（权重已存在）")
                skipped[name] = "权重已存在"
                continue
            shared["current_model"] = name
            logq.put(Message.event(Event.TRAIN_STATE, model=name))
            try:
                ok = stages[name](tr)
            except Exception as e:               # 单阶段失败不拖垮整条线
                import traceback
                log(f"[train] 阶段 {name} 失败：{type(e).__name__}: {e}")
                log("[train] " + traceback.format_exc().replace("\n", "\n[train] "))
                skipped[name] = f"异常 {type(e).__name__}"
                continue
            if ok:
                trained.append(name)
            else:
                skipped.setdefault(name, "无可用数据/未产生权重")

        # 5. 汇总（G6）
        if shared.get("train_stop", False):
            log("[train] 已停止（checkpoint 已保存）")
        else:
            log(f"[train] 全部完成：{len(trained)} 个阶段产出权重 {trained or '-'}；"
                f"跳过 {len(skipped)} 个 {skipped or '-'}")
        shared["train_summary"] = {"trained": trained, "skipped": skipped}
    except Exception as e:
        logq.put(Message.event(Event.ERROR, text=f"[train] 异常: {type(e).__name__}: {e}"))
        raise
    finally:
        memguard.stop_guard()
        memguard.release_caches(aggressive=True)
        shared["train_running"] = False
        shared["current_model"] = ""
