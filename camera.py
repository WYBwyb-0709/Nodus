"""camera.py — 镜头计划生成器与摄像机插值。

- ShotPlanner：编码器-解码器 Transformer。输入场景图特征
  （角色位置、动作标签嵌入、对话情感），输出摄像机关键帧序列
  （时间、位置、目标点、FOV、运动类型）。
- interpolate_camera（别名 cubic_spline_camera）：关键帧三次 Hermite /
  Catmull-Rom 插值，逐帧得到相机矩阵。

对应技术文档 §5.5。
"""
from __future__ import annotations

import bisect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from render import Camera

MOTION_TYPES = ["static", "pan", "tilt", "dolly", "orbit", "crane"]
KEYFRAME_DIM = 1 + 3 + 3 + 1 + len(MOTION_TYPES)  # t, pos, target, fov, motion one-hot


class ShotPlanner(nn.Module):
    """场景图 -> 镜头关键帧序列。

    scene_feat: (B, N_nodes, feat_dim)；输出 (B, K, KEYFRAME_DIM)。
    """

    def __init__(self, node_feat: int = 32, d_model: int = 256, n_head: int = 8,
                 n_layers: int = 4, max_keyframes: int = 32):
        super().__init__()
        self.node_proj = nn.Linear(node_feat, d_model)
        self.kf_query = nn.Parameter(torch.randn(max_keyframes, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model,
                                               batch_first=True, activation="gelu",
                                               norm_first=True)
        # norm_first=True 时 fast-path（nested tensor）不可用，显式关闭以消除
        # "enable_nested_tensor is True, but self.use_nested_tensor is False" 警告
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers,
                                             enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(d_model, n_head, 4 * d_model,
                                               batch_first=True, activation="gelu",
                                               norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, n_layers)
        self.out = nn.Linear(d_model, KEYFRAME_DIM)

    def forward(self, scene_feat: torch.Tensor) -> torch.Tensor:
        mem = self.encoder(self.node_proj(scene_feat))
        q = self.kf_query.unsqueeze(0).expand(scene_feat.shape[0], -1, -1)
        h = self.decoder(q, mem)
        raw = self.out(h)
        t = torch.sigmoid(raw[..., :1])                       # 归一化时间
        pos = torch.tanh(raw[..., 1:4]) * 20.0                # 场景范围 ±20m
        target = torch.tanh(raw[..., 4:7]) * 20.0
        fov = torch.sigmoid(raw[..., 7:8]) * math.radians(100) + math.radians(20)
        motion = F.softmax(raw[..., 8:], dim=-1)
        return torch.cat([t, pos, target, fov, motion], dim=-1)


def _catmull_rom(p0, p1, p2, p3, s: torch.Tensor) -> torch.Tensor:
    """均匀参数化 Catmull-Rom（保留向后兼容；内部插值用 _hermite）。"""
    s2, s3 = s * s, s * s * s
    return 0.5 * ((2 * p1) + (-p0 + p2) * s +
                  (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2 +
                  (-p0 + 3 * p1 - 3 * p2 + p3) * s3)


def _hermite(p0, p1, p2, p3, s: torch.Tensor,
             d0: float, d1: float, d2: float) -> torch.Tensor:
    """非均匀节点的三次 Hermite 插值（Catmull-Rom 的一般化）。

    d0/d1/d2 是相邻关键帧的**实际时间间隔**。均匀间隔时与经典
    Catmull-Rom 等价；间隔不均匀时不会像均匀参数化那样在密集关键帧
    附近剧烈过冲（关键帧时间由 sigmoid 生成，本来就不均匀）。
    """
    d0 = max(float(d0), 1e-6)
    d1 = max(float(d1), 1e-6)
    d2 = max(float(d2), 1e-6)
    m1 = (p2 - p0) / (d0 + d1)      # 节点 1 处切线（有限差分）
    m2 = (p3 - p1) / (d1 + d2)      # 节点 2 处切线
    s2, s3 = s * s, s * s * s
    h00 = 2 * s3 - 3 * s2 + 1
    h10 = s3 - 2 * s2 + s
    h01 = -2 * s3 + 3 * s2
    h11 = s3 - s2
    return h00 * p1 + h10 * d1 * m1 + h01 * p2 + h11 * d1 * m2


def _keyframe_times(kf: torch.Tensor) -> torch.Tensor:
    """关键帧累计时间（归一化到 [0, 1]，严格递增）。"""
    gaps = kf[:, 0].detach().clamp_min(1e-3)
    times = torch.cumsum(gaps, 0)
    return times / times[-1].clamp_min(1e-6)


# 逐帧渲染时同一组关键帧会被调用上千次，时间轴只依赖 kf 本身。
# 缓存键含 data_ptr/_version/shape/dtype；值里同时持有 kf 引用，
# 避免张量释放后 data_ptr 被新张量复用造成串味。命中时无需任何张量运算。
_KF_TIME_CACHE: dict[tuple, tuple[list[float], torch.Tensor]] = {}
_KF_CACHE_MAX = 16


def _keyframe_times_cached(kf: torch.Tensor) -> list[float]:
    key = (kf.data_ptr(), kf._version, tuple(kf.shape), kf.dtype)
    ent = _KF_TIME_CACHE.get(key)
    if ent is not None:
        return ent[0]
    with torch.no_grad():
        times = _keyframe_times(kf)
    tv = [float(x) for x in times]
    if len(_KF_TIME_CACHE) >= _KF_CACHE_MAX:
        _KF_TIME_CACHE.pop(next(iter(_KF_TIME_CACHE)))
    _KF_TIME_CACHE[key] = (tv, kf)          # 持有 kf，防止 data_ptr 复用
    return tv


def interpolate_camera(keyframes: torch.Tensor, t: float,
                       width: int, height: int, device=None) -> Camera:
    """关键帧 (K, KEYFRAME_DIM) + 归一化时间 t ∈ [0,1] -> Camera。

    非均匀 Catmull-Rom（C1 连续，天然过关键帧）；K=1 时退化为固定机位。
    """
    kf = torch.as_tensor(keyframes)
    K = int(kf.shape[0])
    if K == 0:
        raise ValueError("关键帧序列为空")
    device = torch.device(device) if device is not None else kf.device
    t = min(max(float(t), 0.0), 1.0)
    if K == 1:
        return Camera(kf[0, 1:4].to(device), kf[0, 4:7].to(device),
                      float(kf[0, 7]), width, height)
    # 关键帧可能来自带梯度的网络输出：时间轴本身只取标量，不影响反传
    times = _keyframe_times_cached(kf)
    seg = min(bisect.bisect_left(times, t), K - 2)
    t0, t1 = times[seg], times[seg + 1]
    d_cur = max(t1 - t0, 1e-6)
    t_prev = times[seg - 1] if seg > 0 else t0 - d_cur
    i0 = max(0, seg - 1)
    i3 = min(K - 1, seg + 2)
    d_prev = max(t0 - t_prev, 1e-6)
    d_next = max(times[i3] - t1, 1e-6) if i3 > seg + 1 else d_cur
    s = torch.tensor(min(max((t - t0) / d_cur, 0.0), 1.0), dtype=kf.dtype)
    pos = _hermite(kf[i0, 1:4], kf[seg, 1:4], kf[seg + 1, 1:4], kf[i3, 1:4],
                   s, d_prev, d_cur, d_next)
    tgt = _hermite(kf[i0, 4:7], kf[seg, 4:7], kf[seg + 1, 4:7], kf[i3, 4:7],
                   s, d_prev, d_cur, d_next)
    fov = _hermite(kf[i0, 7:8], kf[seg, 7:8], kf[seg + 1, 7:8], kf[i3, 7:8],
                   s, d_prev, d_cur, d_next)
    return Camera(pos.to(device), tgt.to(device),
                  float(fov.detach().clamp(0.2, 2.2)), width, height)


# 兼容旧文档/旧调用点（技术文档 §5.5 用这个名字）
cubic_spline_camera = interpolate_camera


def motion_at(keyframes: torch.Tensor, t: float) -> str:
    """t 处最可能的运动类型名（供日志/报告使用）。"""
    kf = torch.as_tensor(keyframes)
    times = _keyframe_times_cached(kf)
    i = min(bisect.bisect_left(times, min(max(t, 0.0), 1.0)), kf.shape[0] - 1)
    idx = int(kf[i, 8:].argmax())
    return MOTION_TYPES[min(idx, len(MOTION_TYPES) - 1)]
