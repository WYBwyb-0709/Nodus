"""motion.py — 运动扩散模型与唇形同步（v14：Rectified Flow + MoE 风格化）。

- MotionUNet1D：时序 1D U-Net，输入含噪姿态序列 (T=120, D=144)，
  条件 = 文本意图嵌入 + 当前世界状态；瓶颈层 MoE（不同动作风格走不同专家）。
- MotionDiffusion：流匹配训练 + 8 步 Euler 采样未来 1 秒姿态。
- 姿态表示：24 关节 × 6D 旋转 = 144 维（Zhou et al. 表示，文档 §5.4）。
- Audio2Face：MFCC -> blendshape 系数（GRU）。

对应技术文档 §5.4、§6.3。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow import RectifiedFlow
from moe import MoEFeedForward
from shape import SinusoidalTimeEmb


class ConvBlock1D(nn.Module):
    def __init__(self, ch: int, time_dim: int, cond_dim: int,
                 use_moe: bool = False, moe_kw: dict | None = None):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv1d(ch, ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, 2 * ch)
        self.cond_proj = nn.Linear(cond_dim, ch)
        self.use_moe = use_moe
        if use_moe:
            self.moe_norm = nn.GroupNorm(8, ch)
            self.moe = MoEFeedForward(ch, ch * 4, **(moe_kw or {}))

    def forward(self, x, t_emb, cond, style=None):
        h = self.conv1(F.silu(self.norm(x)))
        scale, shift = self.time_proj(t_emb).chunk(2, -1)
        h = h * (1 + scale[..., None]) + shift[..., None]
        h = h + self.cond_proj(cond)[..., None]
        x = x + self.conv2(F.silu(h))
        aux = x.new_zeros(())
        if self.use_moe:
            B, C, T = x.shape
            m, aux = self.moe(self.moe_norm(x).transpose(1, 2), style=style)  # (B,T,C)
            x = x + m.transpose(1, 2)
        return x, aux


class MotionUNet1D(nn.Module):
    """时序 U-Net：输入 (B, pose_dim, T)，预测流速度 v。"""

    def __init__(self, pose_dim: int = 144, base_ch: int = 128, cond_dim: int = 256,
                 state_dim: int = 6, moe_kw: dict | None = None):
        super().__init__()
        c = base_ch
        self.time_emb = nn.Sequential(SinusoidalTimeEmb(c * 4), nn.Linear(c * 4, c * 4),
                                      nn.SiLU(), nn.Linear(c * 4, c * 4))
        self.state_proj = nn.Linear(state_dim, cond_dim)
        self.inp = nn.Conv1d(pose_dim, c, 3, padding=1)
        self.d1 = ConvBlock1D(c, c * 4, cond_dim)
        self.down1 = nn.Conv1d(c, c * 2, 4, stride=2, padding=1)
        self.d2 = ConvBlock1D(c * 2, c * 4, cond_dim)
        self.down2 = nn.Conv1d(c * 2, c * 4, 4, stride=2, padding=1)
        self.m1 = ConvBlock1D(c * 4, c * 4, cond_dim, use_moe=True, moe_kw=moe_kw)
        self.m2 = ConvBlock1D(c * 4, c * 4, cond_dim)
        self.up2 = nn.ConvTranspose1d(c * 4, c * 2, 4, stride=2, padding=1)
        self.fuse2 = nn.Conv1d(c * 4, c * 2, 1)
        self.u2 = ConvBlock1D(c * 2, c * 4, cond_dim)
        self.up1 = nn.ConvTranspose1d(c * 2, c, 4, stride=2, padding=1)
        self.fuse1 = nn.Conv1d(c * 2, c, 1)
        self.u1 = ConvBlock1D(c, c * 4, cond_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(),
                                 nn.Conv1d(c, pose_dim, 3, padding=1))

    @staticmethod
    def _match_len(u: torch.Tensor, ref_len: int) -> torch.Tensor:
        """把上采样结果对齐到跳跃连接的长度。

        B2/K7：旧实现用 `F.pad(u, (0, ref - u.shape[-1]))`——ref < u 时是
        "负 pad 即裁剪"，ref > u 时右对齐补零；两侧语义相反且对奇数长度
        时序是错的（补零那一侧会出现一帧静默偏差）。统一改为线性插值。
        """
        if u.shape[-1] == ref_len:
            return u
        return F.interpolate(u, size=ref_len, mode="linear", align_corners=False)

    def forward(self, x, t, text_cond, state, style=None, return_aux: bool = False):
        t_emb = self.time_emb(t)
        cond = text_cond + self.state_proj(state)
        aux = x.new_zeros(())
        h0, _ = self.d1(self.inp(x), t_emb, cond)
        h1, _ = self.d2(self.down1(h0), t_emb, cond)
        m, a1 = self.m1(self.down2(h1), t_emb, cond, style=style)
        m, _ = self.m2(m, t_emb, cond)
        aux = aux + a1
        u = self._match_len(self.up2(m), h1.shape[-1])
        u, _ = self.u2(self.fuse2(torch.cat([u, h1], dim=1)), t_emb, cond)
        u = self._match_len(self.up1(u), h0.shape[-1])
        u, _ = self.u1(self.fuse1(torch.cat([u, h0], dim=1)), t_emb, cond)
        out = self.out(u)
        return (out, aux) if return_aux else out


class MotionDiffusion(nn.Module):
    """运动流匹配：给定文本意图与当前状态，生成 horizon 帧姿态序列。"""

    def __init__(self, pose_dim: int = 144, horizon: int = 120, base_ch: int = 128,
                 cond_dim: int = 256, state_dim: int = 6, moe_kw: dict | None = None):
        super().__init__()
        self.pose_dim = pose_dim
        self.horizon = horizon
        self.unet = MotionUNet1D(pose_dim, base_ch, cond_dim, state_dim, moe_kw)
        self.aux_weight = 0.01

    def training_loss(self, poses: torch.Tensor, text_cond: torch.Tensor,
                      state: torch.Tensor, flow: RectifiedFlow,
                      style: torch.Tensor | None = None) -> torch.Tensor:
        """poses: (B, T, pose_dim)。"""
        x0 = poses.transpose(1, 2)  # (B, D, T)
        t = flow.sample_t(poses.shape[0], poses.device)
        x_t, v = flow.noisy_and_target(x0, t)
        v_pred, aux = self.unet(x_t, t, text_cond, state, style=style, return_aux=True)
        return F.mse_loss(v_pred, v) + self.aux_weight * aux

    @torch.no_grad()
    def sample(self, text_cond: torch.Tensor, state: torch.Tensor, flow: RectifiedFlow,
               steps: int = 8, style: torch.Tensor | None = None) -> torch.Tensor:
        """返回 (B, T, pose_dim) 姿态序列。"""
        B = text_cond.shape[0]

        def fwd(x_t, t_scalar, **_):
            tt = torch.full((B,), float(t_scalar), device=x_t.device)
            return self.unet(x_t, tt, text_cond, state, style=style)

        x = flow.sample(fwd, (B, self.pose_dim, self.horizon), steps=steps,
                        device=text_cond.device)
        return x.transpose(1, 2)


class Audio2Face(nn.Module):
    """MFCC -> blendshape 系数（唇形同步，文档 §5.4）。

    输入 (B, T, n_mfcc)，输出 (B, T, n_blend)。
    """

    def __init__(self, n_mfcc: int = 40, n_blend: int = 32, hidden: int = 256):
        super().__init__()
        self.inp = nn.Linear(n_mfcc, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True,
                          bidirectional=True)
        self.out = nn.Linear(hidden * 2, n_blend)

    def forward(self, mfcc: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(F.silu(self.inp(mfcc)))
        return torch.sigmoid(self.out(h))


_MFCC_CACHE: dict = {}


def _mfcc_ops(device, n_mels: int, n_mfcc: int, n_fft: int, sample_rate: int):
    """缓存 (mel 滤波器组, DCT 矩阵)：MFCC 每帧都要用，不该每次重算（K7）。"""
    key = (str(device), n_mels, n_mfcc, n_fft, int(sample_rate))
    cached = _MFCC_CACHE.get(key)
    if cached is not None:
        return cached
    # 复用 audio.mel_filterbank：mel 域均匀取点 + 浮点 bin 线性插值
    from audio import mel_filterbank
    fb = mel_filterbank(n_mels, n_fft, sample_rate, device=device)
    n = torch.arange(n_mels, device=device)
    k = torch.arange(n_mfcc, device=device)
    dct = torch.cos(math.pi / n_mels * (n[:, None] + 0.5) * k[None, :])
    norm = torch.full((n_mfcc,), math.sqrt(2.0 / n_mels), device=device)
    norm[0] = math.sqrt(1.0 / n_mels)
    dct = dct * norm[:, None]
    _MFCC_CACHE[key] = (fb, dct)
    return fb, dct


def compute_mfcc(waveform: torch.Tensor, sample_rate: int = 22050,
                 n_mfcc: int = 40, n_fft: int = 1024, hop: int = 256,
                 n_mels: int = 80) -> torch.Tensor:
    """纯 torch 的 MFCC：STFT -> mel 滤波 -> log -> DCT。waveform: (B, T)。

    旧实现自带一份 floor 取整的 mel 滤波器组（与 audio.py 修正前的同款
    缺陷：低频堆叠、出现空滤波器），且每次调用都重建滤波器组与 DCT。
    """
    win = torch.hann_window(n_fft, device=waveform.device)
    spec = torch.stft(waveform, n_fft, hop_length=hop, window=win,
                      return_complex=True).abs() ** 2  # (B, F, T)
    fb, dct = _mfcc_ops(waveform.device, n_mels, n_mfcc, n_fft, sample_rate)
    mel = torch.einsum("mf,bft->bmt", fb, spec).clamp_min(1e-9).log()
    return torch.einsum("km,bmt->bkt", dct, mel)
