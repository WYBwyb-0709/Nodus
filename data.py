"""data.py — 数据预处理流水线与数据集定义。

- 抽帧（OpenCV，按目标帧率）
- 光流运动检测（Farneback）分割动作片段
- CLIP-lite 自训练标注器（图像 CNN + 文本 Transformer 对比学习）
- PoseEstimator：Hourglass + 时序卷积 -> SMPL-X 姿态参数（6D 旋转）
- 高低分辨率帧对、Foley 片段等数据集
- Bullet 物理模拟数据生成

对应技术文档 §4.2、§7.1。
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from utils import lazy_import


# ---------------------------------------------------------------- 抽帧与光流

def extract_frames(video_path: str | Path, target_fps: float | None = None,
                   max_frames: int | None = None) -> Iterator[np.ndarray]:
    """逐帧产出 RGB uint8。target_fps=None 保留原帧率。

    E14：用累积误差最小的抽取器（旧实现 `idx % step < 1` 在非整数倍抽帧
    时会漏帧/抖动），并保证异常路径也释放 VideoCapture。
    """
    cv2 = lazy_import("cv2", "视频抽帧")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = 1.0 if not target_fps else max(float(src_fps) / float(target_fps), 1.0)
        if step <= 0 or not np.isfinite(step):
            step = 1.0
        produced = 0
        idx = 0
        next_take = 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= next_take:
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                produced += 1
                next_take += step
                if max_frames and produced >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()


def motion_segments(frames: list[np.ndarray], threshold: float = 2.0,
                    min_len: int = 30) -> list[tuple[int, int]]:
    """Farneback 光流幅度分割：返回 [(start, end)] 运动片段下标。"""
    cv2 = lazy_import("cv2", "光流运动检测")
    if len(frames) < 2:
        return []
    mags = [0.0]
    for i in range(1, len(frames)):
        prev = cv2.cvtColor(frames[i - 1], cv2.COLOR_RGB2GRAY)
        cur = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mags.append(float(np.linalg.norm(flow, axis=-1).mean()))
    segs, start = [], None
    for i, m in enumerate(mags):
        if m > threshold and start is None:
            start = i
        elif m <= threshold and start is not None:
            if i - start >= min_len:
                segs.append((start, i))
            start = None
    if start is not None and len(mags) - start >= min_len:
        segs.append((start, len(mags)))
    return segs


# ---------------------------------------------------------------- CLIP-lite 标注器

class ImageEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256):
        super().__init__()
        c = 32
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 3, 2, 1), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(c, c * 2, 3, 2, 1), nn.SiLU(), nn.Conv2d(c * 2, c * 2, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(c * 2, c * 4, 3, 2, 1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1))
        self.proj = nn.Linear(c * 4, embed_dim)

    def forward(self, x):
        return F.normalize(self.proj(self.net(x).flatten(1)), dim=-1)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 256, n_head: int = 4, n_layer: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        layer = nn.TransformerEncoderLayer(embed_dim, n_head, embed_dim * 4,
                                           batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layer)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, ids):
        return F.normalize(self.proj(self.enc(self.emb(ids)).mean(1)), dim=-1)


class ClipAnnotator(nn.Module):
    """图像-文本对比学习标注器：训练后为视频片段检索最近文本描述。"""

    def __init__(self, vocab_size: int, embed_dim: int = 256):
        super().__init__()
        self.image = ImageEncoder(embed_dim)
        self.text = TextEncoder(vocab_size, embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))  # ln(1/0.07)

    def forward(self, images, text_ids):
        vi, vt = self.image(images), self.text(text_ids)
        scale = self.logit_scale.exp()
        logits = scale * vi @ vt.t()
        labels = torch.arange(images.shape[0], device=images.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

    @torch.no_grad()
    def annotate(self, frames: torch.Tensor, candidate_ids: torch.Tensor) -> list[int]:
        """返回每帧最匹配候选文本的下标。"""
        vi = self.image(frames)
        vt = self.text(candidate_ids)
        return (vi @ vt.t()).argmax(-1).tolist()


# ---------------------------------------------------------------- 姿态估计（Hourglass + TCN）

class HourglassBlock(nn.Module):
    """单次下采样-上采样的轻量沙漏块。"""

    def __init__(self, ch: int):
        super().__init__()
        self.down1 = nn.Conv2d(ch, ch, 3, 2, 1)
        self.mid = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))
        self.up1 = nn.ConvTranspose2d(ch, ch, 4, 2, 1)
        self.skip = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        s = self.skip(x)
        h = self.up1(self.mid(F.silu(self.down1(x))))
        if h.shape[-2:] != s.shape[-2:]:
            h = F.pad(h, (0, s.shape[-1] - h.shape[-1], 0, s.shape[-2] - h.shape[-2]))
        return F.silu(h + s)


class PoseEstimator(nn.Module):
    """Hourglass 提 2D 热图 -> 时序卷积 -> SMPL-X 姿态（24 关节 6D = 144 维/帧）。

    输入 (B, T, 3, H, W)，输出 (B, T, 144)。
    """

    def __init__(self, n_joints: int = 24, base_ch: int = 32):
        super().__init__()
        c = base_ch
        self.n_joints = n_joints
        self.stem = nn.Sequential(nn.Conv2d(3, c, 3, 2, 1), nn.SiLU())
        self.hg1 = HourglassBlock(c)
        self.hg2 = HourglassBlock(c)
        self.heat = nn.Conv2d(c, n_joints, 1)
        self.tcn = nn.Sequential(
            nn.Conv1d(n_joints * 2, 128, 5, padding=4, dilation=2), nn.SiLU(),
            nn.Conv1d(128, 128, 5, padding=4, dilation=2), nn.SiLU(),
            nn.Conv1d(128, n_joints * 6, 1))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = frames.shape
        h = self.hg2(self.hg1(self.stem(frames.reshape(B * T, C, H, W))))
        hm = self.heat(h).flatten(2).softmax(-1).reshape(
            B * T, self.n_joints, h.shape[-2], h.shape[-1])
        # soft-argmax 2D 坐标（B8：归一化到 [0,1]，旧实现一是留着 `if False`
        # 死代码，二是直接把像素坐标喂给 TCN，分辨率一变姿态尺度就跟着变）
        ys = torch.arange(h.shape[-2], device=h.device, dtype=torch.float32)
        xs = torch.arange(h.shape[-1], device=h.device, dtype=torch.float32)
        ys = ys / max(h.shape[-2] - 1, 1)
        xs = xs / max(h.shape[-1] - 1, 1)
        py = (hm.sum(-1) * ys).sum(-1)
        px = (hm.sum(-2) * xs).sum(-1)
        coords = torch.stack([px, py], -1).reshape(B, T, -1)      # (B,T,2J)
        return self.tcn(coords.transpose(1, 2)).transpose(1, 2)   # (B,T,144)


# ---------------------------------------------------------------- Bullet 物理数据

def generate_physics_data(n_steps: int, n_bodies: int = 6,
                          dt: float = 1 / 60.0, seed: int = 0) -> dict:
    """pybullet 随机场景模拟 -> 位置/速度/加速度序列。无 pybullet 时退回解析重力+弹跳。

    D10：pybullet 的失败**不只是** ImportError——`loadURDF("plane.urdf")`
    在找不到内置资源时会抛 `pybullet.error`，旧实现只捕获 ImportError，
    装了 pybullet 但缺资源的环境会直接崩掉整条数据流水线。
    """
    if n_steps < 2:
        raise ValueError(f"加速度用中心差分计算，n_steps 至少为 2（收到 {n_steps}）")
    rng = np.random.default_rng(seed)
    try:
        import pybullet as p  # type: ignore
        cid = p.connect(p.DIRECT)
        try:
            p.setGravity(0, -9.8, 0)
            p.loadURDF("plane.urdf")
            bodies = []
            for _ in range(n_bodies):
                shape = rng.choice(["box", "sphere"])
                if shape == "box":
                    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.2] * 3)
                else:
                    col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.2)
                pos = rng.uniform(-2, 2, 3).tolist()
                pos[1] = abs(pos[1]) + 1.0
                bodies.append(p.createMultiBody(1, col, -1, pos))
            states = []
            for _ in range(n_steps):
                p.stepSimulation()
                pos, vel = [], []
                for b in bodies:
                    p0, _ = p.getBasePositionAndOrientation(b)
                    v0, _ = p.getBaseVelocity(b)
                    pos.append(p0)
                    vel.append(v0)
                states.append((np.asarray(pos), np.asarray(vel)))
        finally:
            p.disconnect(cid)
        pos_arr = np.stack([s[0] for s in states])
        vel_arr = np.stack([s[1] for s in states])
    except Exception as e:                      # ImportError / pybullet.error / 资源缺失
        if not isinstance(e, ImportError):
            print(f"[data] pybullet 模拟失败（{type(e).__name__}: {e}），改用解析回退")
        # 解析回退：重力 + 地面弹性碰撞
        pos = rng.uniform(-2, 2, (n_bodies, 3))
        pos[:, 1] = np.abs(pos[:, 1]) + 1.0
        vel = rng.uniform(-1, 1, (n_bodies, 3))
        pos_list, vel_list = [], []
        for _ in range(n_steps):
            vel[:, 1] -= 9.8 * dt
            pos += vel * dt
            floor = pos[:, 1] < 0.2
            pos[floor, 1] = 0.2
            vel[floor, 1] *= -0.6
            pos_list.append(pos.copy())
            vel_list.append(vel.copy())
        pos_arr = np.stack(pos_list)
        vel_arr = np.stack(vel_list)
    acc = np.gradient(vel_arr, dt, axis=0)
    return {"pos": pos_arr.astype(np.float32), "vel": vel_arr.astype(np.float32),
            "acc": acc.astype(np.float32)}


# ---------------------------------------------------------------- 数据集

class LMDataset(Dataset):
    """自回归语言建模：语料 token 流切块。"""

    def __init__(self, ids: list[int], block_size: int, stride: int | None = None):
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.block = max(1, int(block_size))
        self.stride = max(1, int(stride or self.block))

    def __len__(self):
        if len(self.ids) <= 1:
            return 0
        return max(0, (len(self.ids) - 1 - self.block) // self.stride + 1)

    def __getitem__(self, i):
        s = i * self.stride
        x = self.ids[s:s + self.block]
        y = self.ids[s + 1:s + self.block + 1]
        if len(y) < len(x):          # 末尾不足一块：截断对齐（x/y 等长）
            x = x[:len(y)]
        return x, y


class SRPairsDataset(Dataset):
    """超分训练对：HR 帧序列 + 双三次下采样 LR。

    E15/E16：1) 不再在 __init__ 里把全部片段转成 float32（长片会吃满内存），
    改为取用时转换；2) 下采样开启 antialias（否则 bicubic 直接抽样会产生
    混叠，训练目标本身就是错的）；3) 预计算片段偏移，__getitem__ O(1)。
    """

    def __init__(self, clips: list[np.ndarray], window: int = 8, scale: int = 2):
        self.clips = [c for c in clips if len(c) >= window]
        self.window = window
        self.scale = max(1, int(scale))
        self._offsets = np.cumsum([0] + [max(0, c.shape[0] - window + 1)
                                        for c in self.clips])

    def __len__(self):
        return int(self._offsets[-1]) if len(self._offsets) else 0

    def __getitem__(self, i):
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(f"索引越界: {i} / {len(self)}")
        ci = int(np.searchsorted(self._offsets, i, side="right") - 1)
        off = i - int(self._offsets[ci])
        # 先切窗口再复制：clip 可能是只读 memmap（磁盘抽帧缓存），
        # 整段 ascontiguousarray 会把整条视频帧（~94MB）拉进内存。
        c = torch.from_numpy(np.array(self.clips[ci][off:off + self.window]))
        c = c.permute(0, 3, 1, 2).float() / 255.0
        hr = c                                            # (T,3,H,W)
        _, _, H, W = hr.shape
        lr = F.interpolate(hr, size=(max(1, H // self.scale), max(1, W // self.scale)),
                           mode="bicubic", align_corners=False, antialias=True)
        return hr, lr


class MotionSeqDataset(Dataset):
    """运动片段（姿态序列 + 文本意图 + 初始状态）。

    E17：切片起点用**按索引可复现**的随机数（旧实现用全局 np.random，
    多 worker 下每个 epoch 的采样不可复现，也没法复现训练结果）。
    """

    def __init__(self, poses: list[np.ndarray], horizon: int = 120, seed: int = 0):
        self.poses = [torch.from_numpy(p).float() for p in poses if len(p) >= horizon]
        self.horizon = horizon
        self.seed = seed

    def __len__(self):
        return len(self.poses)

    def __getitem__(self, i):
        p = self.poses[i]
        g = np.random.default_rng([self.seed, int(i)])
        s = int(g.integers(0, len(p) - self.horizon + 1)) if len(p) > self.horizon else 0
        seq = p[s:s + self.horizon]
        state = torch.zeros(6)
        if seq.shape[1] >= 3:
            state[:3] = seq[0, :3]
        return seq, state


class PhysicsDataset(Dataset):
    def __init__(self, data: dict):
        self.pos = torch.from_numpy(data["pos"])
        self.vel = torch.from_numpy(data["vel"])
        self.acc = torch.from_numpy(data["acc"])

    def __len__(self):
        return self.pos.shape[0]

    def __getitem__(self, i):
        return self.pos[i], self.vel[i], self.acc[i]


def corpus_fingerprint(texts: list[str], tokenizer) -> str:
    """语料缓存指纹：覆盖词表（含 merges）与语料原文，任一变更都会失效。"""
    h = hashlib.sha1()
    try:
        tok2id = getattr(tokenizer, "tok2id", None)
        if tok2id:
            for tok, idx in sorted(tok2id.items(), key=lambda kv: kv[1]):
                h.update(str(int(idx)).encode("utf-8"))
                h.update(b":")
                h.update(bytes(tok).hex().encode("ascii"))
                h.update(b"\n")
        h.update(json.dumps(getattr(tokenizer, "merges", []),
                            separators=(",", ":")).encode("utf-8"))
        h.update(str(getattr(tokenizer, "real_vocab_size", "")).encode("utf-8"))
    except Exception:
        # 自定义/旧分词器：至少把可观测到的词表规模纳入，避免完全无指纹
        h.update(repr(getattr(tokenizer, "real_vocab_size", 0)).encode("utf-8"))
    h.update(b"\x00corpus\x00")
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return hashlib.sha1(h.digest()).hexdigest()[:16]


def load_corpus_ids(texts: list[str], tokenizer, cache: str | Path | None = None) -> list[int]:
    """语料 -> token id 流（带指纹磁盘缓存）。

    旧缓存是裸 id 列表，无法判断分词器/语料是否变化；现在统一存
    ``{"hash": ..., "ids": [...]}``，hash 不匹配（或旧格式）时自动重建。
    """
    fp = corpus_fingerprint(texts, tokenizer)
    if cache:
        cache_path = Path(cache)
        if cache_path.exists():
            try:
                # E18：显式 utf-8，避免 Windows 默认编码（cp936/cp1252）读坏缓存
                data = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                logging.getLogger("data").warning(
                    "语料缓存读取失败，重建 %s：%s", cache_path, e)
                data = None
            if isinstance(data, dict) and data.get("hash") == fp \
                    and isinstance(data.get("ids"), list):
                return data["ids"]
            if data is not None:
                logging.getLogger("data").warning(
                    "语料缓存指纹不匹配（语料或分词器已变化），重建 %s",
                    cache_path)
    ids: list[int] = []
    for t in texts:
        ids.extend(tokenizer.encode(t, add_eos=True))
    if cache:
        cache_path = Path(cache)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"hash": fp, "ids": ids}),
                              encoding="utf-8")
    return ids
