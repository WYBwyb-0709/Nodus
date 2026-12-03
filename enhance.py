"""enhance.py — 后期流水线模型（v14：流匹配 SR + MoE 风格、PWC 金字塔插帧、LUT 时序平滑）。

- VideoSRFlow：视频流匹配超分（3D U-Net：2D 空间卷积 + 时间注意力 + 瓶颈 MoE），
  两级实例 1080p→4K→8K，滑动窗口 8 帧、重叠线性混合，8 步采样。
- FlowInterpolator：PWC 金字塔（coarse-to-fine 3 级）双向光流 + 合成网络，
  大运动场景鬼影显著少于单尺度（30fps→60fps）。
- LUTNet：3D CNN 输入 5 帧，输出 33³×3 LUT；附带时序平滑损失防闪烁。

对应技术文档 §5.7、§6.5、§10.2 伪代码 3（v14 升级）。
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow import RectifiedFlow
from moe import MoEFeedForward
from shape import SinusoidalTimeEmb
from utils import overlap_blend


# ---------------------------------------------------------------- 视频流匹配超分

class SpaceTimeBlock(nn.Module):
    """2D 空间残差 + 时间自注意力；use_moe=True 附加 MoE 通道混合（风格特化）。

    显存控制（修正前 4K 单帧 H·W≈8M，时间注意力一次性构造
    (B·H·W, T, C) 必然 OOM）：
    - 时间注意力按**空间位置分块**（attn_max_positions）逐块计算，块间无交互；
    - MoE 按 **token 数分块**（moe_max_tokens）逐块计算，负载均衡损失按样本数加权。
    两者都只是把同一算子切片执行，数值结果与整块计算一致（无状态算子）。
    """

    def __init__(self, ch: int, time_dim: int, n_head: int = 4,
                 use_moe: bool = False, moe_kw: dict | None = None,
                 attn_max_positions: int = 4096, moe_max_tokens: int = 16384):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, 2 * ch)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.t_attn = nn.MultiheadAttention(ch, n_head, batch_first=True)
        self.t_norm = nn.LayerNorm(ch)
        self.use_moe = use_moe
        self.attn_max_positions = max(1, int(attn_max_positions))
        self.moe_max_tokens = max(1, int(moe_max_tokens))
        if use_moe:
            self.moe_norm = nn.LayerNorm(ch)  # token 形式 (N, S, C) 上做归一化
            self.moe = MoEFeedForward(ch, ch * 4, **(moe_kw or {}))

    def _time_attention(self, h: torch.Tensor) -> torch.Tensor:
        """逐空间块做 T 维时间注意力，(B,T,C,H,W) -> (B,H,W,T,C)。"""
        B, T, C, H, W = h.shape
        S = H * W
        ht = h.permute(0, 3, 4, 1, 2).reshape(B * S, T, C)      # (B·S, T, C)
        out = torch.empty_like(ht)
        step = max(1, self.attn_max_positions // max(B, 1))
        for s0 in range(0, B * S, step):
            blk = ht[s0:s0 + step]
            attn, _ = self.t_attn(blk, blk, blk, need_weights=False)
            out[s0:s0 + step] = blk + attn
        return self.t_norm(out).reshape(B, H, W, T, C)

    def _moe_forward(self, x: torch.Tensor, style):
        """逐 token 块做 MoE，(B,T,C,H,W) -> (B,T,C,H,W) + aux。"""
        B, T, C, H, W = x.shape
        S = H * W
        flat = self.moe_norm(x.reshape(B * T, C, S).transpose(1, 2))   # (B·T, S, C)
        step = max(1, min(S, self.moe_max_tokens // max(flat.shape[0], 1)))
        out = torch.empty_like(flat)
        aux_total = flat.new_zeros(())
        seen = 0
        for s0 in range(0, S, step):
            blk = flat[:, s0:s0 + step]
            m, aux = self.moe(blk, style=style)
            out[:, s0:s0 + step] = m
            n = blk.shape[0] * blk.shape[1]
            aux_total = aux_total + aux * n      # 按 token 数加权，还原全局均值
            seen += n
        return out.transpose(1, 2).reshape(B, T, C, H, W), aux_total / max(seen, 1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, style=None):
        B, T, C, H, W = x.shape
        h = x.reshape(B * T, C, H, W)
        h = self.conv1(F.silu(self.norm1(h)))
        scale, shift = self.time_proj(t_emb).chunk(2, -1)
        scale = scale.repeat_interleave(T, 0)[..., None, None]
        shift = shift.repeat_interleave(T, 0)[..., None, None]
        h = h * (1 + scale) + shift
        h = h + self.conv2(F.silu(self.norm2(h)))
        h = h.reshape(B, T, C, H, W)
        # 时间注意力（每个像素位置独立做 T 维注意力，分块执行）
        x = h + self._time_attention(h).permute(0, 3, 4, 1, 2)
        aux = x.new_zeros(())
        if self.use_moe:
            m, aux = self._moe_forward(x, style)
            x = x + m
        return x, aux


class VideoSRFlow(nn.Module):
    """单级视频超分（×2，Rectified Flow）：输入 8 帧 LR（上采样后 concat），输出 8 帧 HR。

    张量约定 (B, T, C, H, W)。
    """

    def __init__(self, base_ch: int = 64, window: int = 8, moe_kw: dict | None = None):
        super().__init__()
        c = base_ch
        self.window = window
        self.time_emb = nn.Sequential(SinusoidalTimeEmb(c * 4), nn.Linear(c * 4, c * 4),
                                      nn.SiLU(), nn.Linear(c * 4, c * 4))
        self.inp = nn.Conv2d(3 + 3, c, 3, padding=1)  # 噪声 HR + 上采样 LR 条件
        self.b1 = SpaceTimeBlock(c, c * 4)
        self.down = nn.Conv2d(c, c * 2, 3, stride=2, padding=1)
        self.b2 = SpaceTimeBlock(c * 2, c * 4, use_moe=True, moe_kw=moe_kw)  # 瓶颈 MoE
        self.mid = SpaceTimeBlock(c * 2, c * 4)
        self.up = nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1)
        self.fuse = nn.Conv2d(c * 2, c, 1)
        self.b3 = SpaceTimeBlock(c, c * 4)
        self.out = nn.Conv2d(c, 3, 3, padding=1)
        self.aux_weight = 0.01

    def forward(self, x_t: torch.Tensor, lr_up: torch.Tensor, t: torch.Tensor,
                style=None, return_aux: bool = False):
        """x_t: (B,T,3,H,W) 含噪 HR；lr_up: 同尺寸上采样 LR；输出预测速度 v。"""
        B, T, C, H, W = x_t.shape
        t_emb = self.time_emb(t)
        h = torch.cat([x_t, lr_up], dim=2).reshape(B * T, C * 2, H, W)
        h0 = self.inp(h).reshape(B, T, -1, H, W)
        h1, _ = self.b1(h0, t_emb)
        h2 = self.down(h1.reshape(B * T, -1, H, W)).reshape(B, T, -1, H // 2, W // 2)
        h2, aux = self.b2(h2, t_emb, style=style)
        h2, _ = self.mid(h2, t_emb)
        u = self.up(h2.reshape(B * T, -1, H // 2, W // 2)).reshape(B, T, -1, H, W)
        u, _ = self.b3(self.fuse(torch.cat([u, h1], dim=2).reshape(B * T, -1, H, W))
                       .reshape(B, T, -1, H, W), t_emb)
        out = self.out(u.reshape(B * T, -1, H, W)).reshape(B, T, 3, H, W)
        return (out, aux) if return_aux else out

    def training_loss(self, hr: torch.Tensor, lr: torch.Tensor, flow: RectifiedFlow,
                      style: torch.Tensor | None = None) -> torch.Tensor:
        lr_up = F.interpolate(lr.reshape(-1, *lr.shape[2:]), scale_factor=2,
                              mode="bicubic", align_corners=False).reshape_as(hr)
        t = flow.sample_t(hr.shape[0], hr.device)
        x_t, v = flow.noisy_and_target(hr, t)
        v_pred, aux = self(x_t.clamp(-4, 4), lr_up, t, style=style, return_aux=True)
        return F.mse_loss(v_pred, v) + self.aux_weight * aux

    @torch.no_grad()
    def upscale_video(self, lr: torch.Tensor, flow: RectifiedFlow, steps: int = 8,
                      overlap: int = 2, style: torch.Tensor | None = None) -> torch.Tensor:
        """滑动窗口处理整段视频：lr (T,3,H,W) -> hr (T,3,2H,2W)。重叠区线性混合。"""
        T = lr.shape[0]
        out: torch.Tensor | None = None
        for s in range(0, T, self.window - overlap):
            chunk = lr[s:s + self.window]
            if chunk.shape[0] < 2:
                break
            if chunk.shape[0] < self.window:
                chunk = torch.cat([chunk, chunk[-1:].expand(self.window - chunk.shape[0], -1, -1, -1)], 0)
            hr_chunk = self._flow_sample(chunk.unsqueeze(0), flow, steps, style).squeeze(0)
            out = hr_chunk if out is None else overlap_blend(out, hr_chunk, overlap)
        if out is None:
            return lr
        return out[:T]  # 裁掉末窗口补齐的帧，保持时长相等

    def _flow_sample(self, lr: torch.Tensor, flow: RectifiedFlow, steps: int,
                     style) -> torch.Tensor:
        lr_up = F.interpolate(lr.reshape(-1, *lr.shape[2:]), scale_factor=2,
                              mode="bicubic", align_corners=False).reshape(
            lr.shape[0], lr.shape[1], 3, lr.shape[3] * 2, lr.shape[4] * 2)

        def fwd(x_t, t_scalar, **_):
            tt = torch.full((lr.shape[0],), float(t_scalar), device=lr.device)
            return self(x_t, lr_up, tt, style=style)

        return flow.sample(fwd, lr_up.shape, steps=steps, device=lr.device).clamp(0, 1)


class CascadeSR(nn.Module):
    """级联超分：1080p→…→最高 16K（v15：按镜头自适应决定跑前 k 级）。"""

    def __init__(self, base_ch: int = 64, window: int = 8, n_stages: int = 4,
                 moe_kw: dict | None = None):
        super().__init__()
        self.stages = nn.ModuleList(
            VideoSRFlow(base_ch, window, moe_kw) for _ in range(n_stages))

    @torch.no_grad()
    def forward(self, frames: torch.Tensor, flow: RectifiedFlow, steps: int = 8,
                style: torch.Tensor | None = None,
                n_stages: int | None = None) -> torch.Tensor:
        """n_stages=None 跑全部级；传入 k 则只跑前 k 级（自适应分辨率）。"""
        x = frames
        if n_stages is None:
            stages = list(self.stages)
        else:
            k = int(n_stages)
            if k < 0 or k > len(self.stages):
                raise ValueError(
                    f"n_stages={k} 越界：级联超分只实例化了 {len(self.stages)} 级。"
                    f"（此前会静默少跑，输出分辨率与档位不符）")
            stages = list(self.stages[:k])
        for stage in stages:
            x = stage.upscale_video(x, flow, steps, style=style)
        return x


# ---------------------------------------------------------------- PWC 金字塔帧插值

class FlowLevel(nn.Module):
    """金字塔单级：输入当前层两帧 + 上一层上采样光流，输出残差细化后的双向光流。"""

    def __init__(self, cin: int, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, 4, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """反向采样：out(p) = x(p + flow(p))。

    flow 语义（全模块统一）：`flow_a→b(p_a) = p_b - p_a`，即 a 图某个像素
    在 b 图中的位移，定义在 a 的像素网格上。因此：
    - 用 `warp(b, f_ab)` 可把 b 对齐到 a；
    - 中间时刻 s 的帧 ≈ `warp(a, -s·f_ab)` ≈ `warp(b, (1-s)·f_ba)`。
    """
    B, _, H, W = x.shape
    gy, gx = torch.meshgrid(torch.arange(H, device=x.device, dtype=torch.float32),
                            torch.arange(W, device=x.device, dtype=torch.float32),
                            indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0) + flow.permute(0, 2, 3, 1)
    grid[..., 0] = grid[..., 0] / max(W - 1, 1) * 2 - 1
    grid[..., 1] = grid[..., 1] / max(H - 1, 1) * 2 - 1
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border",
                         align_corners=True)


class PWCFlow(nn.Module):
    """PWC 金字塔双向光流：3 级 coarse-to-fine，逐级残差细化。"""

    def __init__(self, base_ch: int = 32, levels: int = 3):
        super().__init__()
        self.levels = levels
        self.level_nets = nn.ModuleList(
            FlowLevel(12, base_ch * (2 ** (levels - 1 - i)))  # 两帧×2(原图+预对齐)=12 通道
            for i in range(levels))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """a, b: (B,3,H,W)。返回最细层的双向光流 (B,2,H,W) ×2。"""
        B, _, H, W = a.shape
        flow = torch.zeros(B, 4, H // (2 ** (self.levels - 1)),
                           W // (2 ** (self.levels - 1)), device=a.device)
        for lv in range(self.levels - 1, -1, -1):
            scale = 2 ** lv
            a_l = F.interpolate(a, scale_factor=1 / scale, mode="area")
            b_l = F.interpolate(b, scale_factor=1 / scale, mode="area")
            if lv < self.levels - 1:
                flow = F.interpolate(flow, scale_factor=2, mode="bilinear",
                                     align_corners=False) * 2
            # 用上采样光流预对齐 b，再估计残差
            f_ab, f_ba = flow[:, :2], flow[:, 2:]
            b_w = warp(b_l, f_ab)
            a_w = warp(a_l, f_ba)
            residual = self.level_nets[self.levels - 1 - lv](
                torch.cat([a_l, b_w, a_w, b_l], dim=1))
            flow = flow + residual
        return flow[:, :2], flow[:, 2:]


class FlowInterpolator(nn.Module):
    """PWC 金字塔光流 + 卷积合成：输入相邻两帧 + 时间比 s，输出中间帧。"""

    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.flow = PWCFlow(base_ch)
        c = base_ch
        self.synth = nn.Sequential(
            nn.Conv2d(6 + 4, c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, a: torch.Tensor, b: torch.Tensor, s: float = 0.5) -> torch.Tensor:
        """合成 a、b 之间时刻 s 的帧（s=0 → a，s=1 → b）。

        光流方向（修正前反了：`warp(a, f_ba·s)` 把"b→a"的流用在了 a 上，
        合成网络学到的补偿分布与推理分布不一致）：
        - a 侧：I_s(p) ≈ a(p - s·f_ab(p)) = warp(a, -s·f_ab)(p)
        - b 侧：I_s(p) ≈ b(p + (1-s)·f_ba(p)) = warp(b, (1-s)·f_ba)(p)
        """
        f_ab, f_ba = self.flow(a, b)
        ga = -f_ab * s                 # 作用于 a 的采样位移
        gb = f_ba * (1 - s)            # 作用于 b 的采样位移
        wa = warp(a, ga)
        wb = warp(b, gb)
        fused = (1 - s) * wa + s * wb
        res = self.synth(torch.cat([wa, wb, ga, gb], dim=1))
        return (fused + res).clamp(0, 1)

    @torch.no_grad()
    def interpolate_video(self, frames: torch.Tensor, ratio: int = 2) -> torch.Tensor:
        """(T,3,H,W) 30fps -> ((T-1)*ratio+1, 3,H,W) 60fps。"""
        out = [frames[0:1]]
        for i in range(frames.shape[0] - 1):
            a, b = frames[i:i + 1], frames[i + 1:i + 2]
            for k in range(1, ratio):
                out.append(self(a, b, k / ratio))
            out.append(b)
        return torch.cat(out, dim=0)


# ---------------------------------------------------------------- 3D LUT 调色

# 长边超过该值且 sample_size=0 时告警：8K 首层 Conv3d 激活约 5.3GB，3GB 机器必 OOM。
_LUT_WARN_LONG_SIDE = 3840


class LUTNet(nn.Module):
    """3D CNN 输入 window 帧（前后各 2），输出 lut_size³×3 颜色查找表。

    参数压缩：输出头改为**低秩分解**（Linear(c*4→rank) → Linear(rank→L³*3)）。
    原实现是单层 `Linear(128, 33³×3=107811)` ≈ 13.8M 参数，占整个调色模型
    的绝大部分且几乎无法训练；rank=16 时降到 ~1.7M，初始输出仍是恒等 LUT。
    """

    def __init__(self, lut_size: int = 33, base_ch: int = 32, lut_rank: int = 16,
                 in_max: float = 0.0, sample_size: int = 0):
        super().__init__()
        c = base_ch
        self.lut_size = lut_size
        self.lut_rank = int(lut_rank)
        self.base_ch = int(c)
        # 输入封顶：>0 时把输入 clamp 到 [0, in_max]，抑制高光极端值；
        # 0（默认）= 不封顶，与旧实现完全一致。
        self.in_max = float(in_max or 0.0)
        # 空间降采样：>0 且 max(H,W) 超过该值时，先降采样再进 3D CNN。
        # 8K 下首层整段激活约 5.3GB，这是真正的 OOM 来源；0（默认）= 关闭，
        # 与旧实现完全一致。
        self.sample_size = int(sample_size or 0)
        self._warned_oom = False
        self.net = nn.Sequential(
            nn.Conv3d(3, c, 3, stride=(1, 2, 2), padding=1), nn.SiLU(),
            nn.Conv3d(c, c * 2, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(c * 2, c * 4, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool3d(1))
        self.head = nn.Sequential(
            nn.Linear(c * 4, self.lut_rank), nn.SiLU(),
            nn.Linear(self.lut_rank, lut_size ** 3 * 3))
        # 恒等网格只算一次并缓存（旧实现每次 forward 重建 33³ 网格）
        self.register_buffer("ident", _identity_lut(lut_size), persistent=False)
        with torch.no_grad():
            last = self.head[-1]
            last.bias.copy_(self.ident.reshape(-1))
            last.weight.zero_()

    def _resize_input(self, frames: torch.Tensor) -> torch.Tensor:
        """按长边 sample_size 用 area 插值降采样；sample_size<=0 或无需降采样时原样返回。"""
        h, w = frames.shape[-2:]
        long_side = max(h, w)
        if self.sample_size <= 0 or long_side <= self.sample_size:
            return frames
        scale = self.sample_size / float(long_side)
        nh = max(1, int(round(h * scale)))
        nw = max(1, int(round(w * scale)))
        # F.interpolate 只对最后 k 个维度做空间插值；把 (B,T,3,H,W) 展平成
        # (B*T,3,H,W) 再 area 降采样，避免把窗口维/通道维当成空间维。
        b, t = frames.shape[:2]
        flat = frames.reshape(b * t, 3, h, w)
        flat = F.interpolate(flat, size=(nh, nw), mode="area")
        return flat.reshape(b, t, 3, nh, nw)

    def _maybe_warn_oom(self, h: int, w: int, window: int) -> None:
        """大分辨率且未开降采样时告警一次（首层 Conv3d 激活约 base_ch·T·(H/2)·(W/2)·4B）。"""
        if self.sample_size > 0 or max(h, w) < _LUT_WARN_LONG_SIDE or self._warned_oom:
            return
        self._warned_oom = True
        oh = (h + 2 - 3) // 2 + 1
        ow = (w + 2 - 3) // 2 + 1
        gib = self.base_ch * window * oh * ow * 4 / (1024 ** 3)
        warnings.warn(
            f"LUTNet 输入 {h}x{w}（窗口 {window} 帧）且 sample_size=0："
            f"首层 Conv3d 激活约 {gib:.1f} GiB，可能 OOM；"
            f"建议设置 model.color.sample_size=256（>0 时先降采样长边）。",
            RuntimeWarning, stacklevel=3)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (B, window, 3, H, W) -> LUT (B, L³, 3)（初始即恒等映射）。"""
        h, w = frames.shape[-2:]
        frames = self._resize_input(frames)
        self._maybe_warn_oom(h, w, frames.shape[1])
        if self.in_max > 0:
            frames = frames.clamp(max=self.in_max)
        h = self.net(frames.transpose(1, 2)).flatten(1)
        return self.head(h).reshape(-1, self.lut_size ** 3, 3)


def _identity_lut(lut_size: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(1, L³, 3) 恒等颜色查找表（r 变化最慢，与 apply_lut 的 reshape 顺序一致）。"""
    return torch.stack(torch.meshgrid(
        torch.linspace(0, 1, lut_size, device=device, dtype=dtype),
        torch.linspace(0, 1, lut_size, device=device, dtype=dtype),
        torch.linspace(0, 1, lut_size, device=device, dtype=dtype),
        indexing="ij"), dim=-1).reshape(1, -1, 3)


def lut_temporal_loss(lut_seq: torch.Tensor) -> torch.Tensor:
    """时序平滑损失：相邻帧 LUT 的 L2 约束，防止调色闪烁（v14 新增）。"""
    if lut_seq.shape[0] < 2:
        return lut_seq.sum() * 0.0
    return F.mse_loss(lut_seq[1:], lut_seq[:-1])


def smooth_luts(lut_seq: torch.Tensor, alpha: float = 0.7,
                block: int = 64) -> torch.Tensor:
    """EMA 平滑 LUT 序列（推理侧防闪烁）。alpha 越大越接近当前帧。

    分块闭式解（不再是逐帧 Python 循环）：
    y_i = α^(i+1)·y_{-1} + (1-α)·Σ_{j≤i} α^(i-j)·x_j
    块内用下三角权重矩阵一次算完，块间只传一个状态。
    """
    T = lut_seq.shape[0]
    if T <= 1:
        return lut_seq.clone()
    device, dtype = lut_seq.device, lut_seq.dtype
    b = min(int(block), T)
    ar = torch.arange(b, device=device, dtype=dtype)
    W = (alpha ** (ar[:, None] - ar[None, :])).tril()      # (b,b)
    decay = alpha ** (ar + 1)                              # (b,)
    flat = lut_seq.reshape(T, -1)
    out = torch.empty_like(flat)
    prev = flat[0]                                         # y_{-1} = x_0 → y_0 = x_0
    for s in range(0, T, b):
        blk = flat[s:s + b]
        nb = blk.shape[0]
        y = (1 - alpha) * (W[:nb, :nb] @ blk) + decay[:nb, None] * prev[None]
        out[s:s + nb] = y
        prev = y[-1]
    return out.reshape(lut_seq.shape)


def apply_lut(frames: torch.Tensor, lut: torch.Tensor, lut_size: int | None = None) -> torch.Tensor:
    """可微三线性 LUT 应用：frames (B,T,3,H,W) ∈ [0,1]。

    lut_size 不传时从 lut 长度推断（L³ = lut.shape[1]）。尺寸不匹配时**抛错**
    （旧实现用 assert，`python -O` 下会被整段跳过，导致乱索引出静默错误结果）。
    """
    B, T, _, H, W = frames.shape
    if lut_size is None:
        cube = round(lut.shape[1] ** (1 / 3))
        if cube ** 3 != lut.shape[1]:
            raise ValueError(f"LUT 条目数 {lut.shape[1]} 不是完全立方数，无法推断尺寸")
        lut_size = cube
    if lut.shape[0] != B or lut.numel() != B * lut_size ** 3 * 3:
        raise ValueError(
            f"LUT 形状 {tuple(lut.shape)} 与 batch={B}、lut_size={lut_size} 不匹配"
            f"（应为 ({B}, {lut_size ** 3}, 3)）")
    lut_vol = lut.reshape(B, lut_size, lut_size, lut_size, 3).permute(0, 4, 1, 2, 3)
    grid = frames.permute(0, 1, 3, 4, 2).reshape(B, 1, T * H, W, 3) * 2 - 1
    grid = grid[..., [2, 1, 0]]
    out = F.grid_sample(lut_vol, grid, mode="bilinear", align_corners=True)
    return out.reshape(B, 3, T, H, W).permute(0, 2, 1, 3, 4).clamp(0, 1)
