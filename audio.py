"""audio.py — 音频模型族（v14：Rectified Flow）：DiffWave 声码器、Foley 扩散、混音 GCN。

- MelVocoder (DiffWave 风格，流匹配)：扩散波形合成，条件 = 对数梅尔谱 + 情感 + 角色身份。
- FoleyFlow：视频→音频流匹配（输入 8 帧 64×64，输出对数梅尔谱，再走声码器）。
- MixerGCN：图卷积（节点为音轨），预测增益 / 3 段 EQ / 混响发送量，混音为 5.1。

对应技术文档 §5.7、§6.6。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow import RectifiedFlow
from shape import SinusoidalTimeEmb


# ---------------------------------------------------------------- 梅尔谱工具

def hz_to_mel(f: torch.Tensor | float):
    """Hz -> mel（HTK 公式，2595·log10(1+f/700)）。"""
    if isinstance(f, torch.Tensor):
        return 2595.0 * torch.log10(1 + f / 700.0)
    return 2595.0 * math.log10(1 + f / 700.0)


def mel_to_hz(m):
    """mel -> Hz（HTK 公式逆变换）。"""
    if isinstance(m, torch.Tensor):
        return 700.0 * (10 ** (m / 2595.0) - 1)
    return 700.0 * (10 ** (m / 2595.0) - 1)


def mel_filterbank(n_mels: int, n_fft: int, sample_rate: int, fmin: float = 0.0,
                   fmax: float | None = None, device=None) -> torch.Tensor:
    """标准三角 mel 滤波器组 (n_mels, n_fft//2+1)。

    关键：**在 mel 域均匀取点**再转回 Hz（此前在 Hz 域均匀取点是错的，
    会让低频段滤波器过窄、高频段过宽）。
    """
    fmax = sample_rate / 2 if fmax is None else fmax
    n_bins = n_fft // 2 + 1
    mel_lo = hz_to_mel(fmin)
    mel_hi = hz_to_mel(fmax)
    if isinstance(mel_lo, torch.Tensor):
        mel_lo = float(mel_lo)
        mel_hi = float(mel_hi)
    mel_pts = torch.linspace(mel_lo, mel_hi, n_mels + 2, device=device)
    hz_pts = mel_to_hz(mel_pts)
    # 用浮点 bin 位置做线性插值，避免 .long() 取整带来的空滤波器
    bins = (n_fft + 1) * hz_pts / sample_rate
    fb = torch.zeros(n_mels, n_bins, device=device)
    for i in range(n_mels):
        a, b, c = float(bins[i]), float(bins[i + 1]), float(bins[i + 2])
        if not (c > a):
            continue
        left = torch.arange(max(0, int(a)), min(n_bins, int(b) + 1), device=device).float()
        fb[i, left.long()] = ((left - a) / max(b - a, 1e-6)).clamp(0, 1)
        right = torch.arange(max(0, int(b)), min(n_bins, int(c) + 1), device=device).float()
        if right.numel():
            fb[i, right.long()] = torch.where(
                right <= max(0, int(b)), fb[i, right.long()],
                ((c - right) / max(c - b, 1e-6)).clamp(0, 1))
    return fb


def log_mel(waveform: torch.Tensor, sample_rate: int = 22050, n_mels: int = 80,
            n_fft: int = 1024, hop: int = 256) -> torch.Tensor:
    """waveform (B, T) -> log-mel (B, n_mels, Tt)。

    Tt = 1 + T // hop（torch.stft center=True 的帧数），仅在 T 为 hop 整数倍时
    恰好等于 T/hop。
    """
    win = torch.hann_window(n_fft, device=waveform.device)
    spec = torch.stft(waveform, n_fft, hop_length=hop, window=win,
                      return_complex=True).abs()  # (B, F, Tt)
    fb = mel_filterbank(n_mels, n_fft, sample_rate, device=waveform.device)
    return torch.einsum("mf,bft->bmt", fb, spec).clamp_min(1e-5).log()


# ---------------------------------------------------------------- DiffWave 声码器

class DiffWaveBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, cond_dim: int):
        super().__init__()
        self.dilated = nn.Conv1d(ch, 2 * ch, 3, padding=dilation, dilation=dilation)
        self.cond_proj = nn.Conv1d(cond_dim, 2 * ch, 1)
        self.time_proj = nn.Linear(256, 2 * ch)
        self.skip = nn.Conv1d(ch, ch, 1)
        self.res = nn.Conv1d(ch, ch, 1)

    def forward(self, x, t_emb, cond):
        h = self.dilated(x) + self.cond_proj(cond) + self.time_proj(t_emb)[..., None]
        gate, filt = h.chunk(2, dim=1)
        h = torch.tanh(filt) * torch.sigmoid(gate)
        return x + self.res(h), self.skip(h)


class MelVocoder(nn.Module):
    """DiffWave 风格：对数梅尔谱 + 情感/角色嵌入 -> 波形（扩散）。"""

    def __init__(self, n_mels: int = 80, ch: int = 64, n_layers: int = 12,
                 n_speakers: int = 32, n_emotions: int = 8):
        super().__init__()
        self.inp = nn.Conv1d(1, ch, 1)
        self.time_emb = nn.Sequential(SinusoidalTimeEmb(256), nn.Linear(256, 256),
                                      nn.SiLU(), nn.Linear(256, 256))
        self.mel_up = nn.ConvTranspose1d(n_mels, n_mels, 4, stride=4, padding=0)
        self.spk_emb = nn.Embedding(n_speakers, ch)
        self.emo_emb = nn.Embedding(n_emotions, ch)
        dilations = [2 ** (i % 6) for i in range(n_layers)]
        self.blocks = nn.ModuleList(DiffWaveBlock(ch, d, n_mels + ch * 2) for d in dilations)
        self.out = nn.Sequential(nn.SiLU(), nn.Conv1d(ch, ch, 1), nn.SiLU(), nn.Conv1d(ch, 1, 1))

    def forward(self, noisy_wave: torch.Tensor, t: torch.Tensor, mel: torch.Tensor,
                speaker: torch.Tensor, emotion: torch.Tensor,
                hop: int = 256) -> torch.Tensor:
        """noisy_wave (B,1,T)；mel (B,n_mels,Tt)；返回预测噪声 (B,1,T)。

        mel 的帧率必须与波形一致（T == Tt * hop）；不一致时**报错**而不是
        静默插值缩放——静默缩放会让声码器学到错误的时长映射。
        """
        T = noisy_wave.shape[-1]
        mel_up = self._upsample_mel(mel, T, hop)
        t_emb = self.time_emb(t)
        spk = self.spk_emb(speaker)[..., None].expand(-1, -1, T)
        emo = self.emo_emb(emotion)[..., None].expand(-1, -1, T)
        cond = torch.cat([mel_up, spk, emo], dim=1)
        x = self.inp(noisy_wave)
        skip = 0
        for blk in self.blocks:
            x, s = blk(x, t_emb, cond)
            skip = skip + s
        return self.out(skip)

    def _upsample_mel(self, mel: torch.Tensor, T: int, hop: int) -> torch.Tensor:
        """把 mel 上采样到波形长度，并校验帧率一致性。"""
        Tt = mel.shape[-1]
        if Tt <= 0:
            raise ValueError("mel 帧数为 0，无法合成波形")
        if Tt == T:
            return mel
        if T % Tt != 0:
            raise ValueError(
                f"mel 帧数 {Tt} 与波形长度 {T} 不成整数倍，"
                f"无法确定 hop（期望 T = Tt × hop）")
        implied = T // Tt
        if hop and implied != hop:
            raise ValueError(
                f"mel/波形长度比 {implied} 与声码器 hop={hop} 不一致："
                f"mel 帧数 {Tt}、波形长度 {T}。请用 log_mel(..., hop={hop}) 提取 mel。")
        if implied == 4:
            return self.mel_up(mel)[..., :T]
        return F.interpolate(mel, size=T, mode="linear", align_corners=False)

    def training_loss(self, wave: torch.Tensor, mel: torch.Tensor,
                      speaker: torch.Tensor, emotion: torch.Tensor,
                      flow: RectifiedFlow) -> torch.Tensor:
        t = flow.sample_t(wave.shape[0], wave.device)
        x_t, v = flow.noisy_and_target(wave, t)
        v_pred = self(x_t, t, mel, speaker, emotion)
        return F.mse_loss(v_pred, v)

    @torch.no_grad()
    def synthesize(self, mel: torch.Tensor, speaker: torch.Tensor,
                   emotion: torch.Tensor, flow: RectifiedFlow, hop: int = 256,
                   steps: int = 8) -> torch.Tensor:
        B = mel.shape[0]
        T = mel.shape[-1] * hop

        def fwd(x_t, t_scalar, **_):
            tt = torch.full((B,), float(t_scalar), device=mel.device)
            return self(x_t, tt, mel, speaker, emotion)

        return flow.sample(fwd, (B, 1, T), steps=steps, device=mel.device).squeeze(1)


# ---------------------------------------------------------------- Foley 扩散

class FoleyFlow(nn.Module):
    """视频 -> 对数梅尔谱流匹配。输入 8 帧 64×64，3D CNN 提取条件特征。"""

    def __init__(self, n_mels: int = 80, mel_len: int = 128, ch: int = 64):
        super().__init__()
        c = ch
        self.n_mels, self.mel_len = n_mels, mel_len
        self.video_enc = nn.Sequential(
            nn.Conv3d(3, c, 3, stride=(1, 2, 2), padding=1), nn.SiLU(),
            nn.Conv3d(c, c * 2, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(c * 2, c * 4, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool3d(1))
        self.cond_proj = nn.Linear(c * 4, c * 2)
        self.time_emb = nn.Sequential(SinusoidalTimeEmb(c * 4), nn.Linear(c * 4, c * 4),
                                      nn.SiLU(), nn.Linear(c * 4, c * 4))
        # 谱图去噪 UNet（2D）
        self.inp = nn.Conv2d(1, c, 3, padding=1)
        self.b1 = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))
        self.down = nn.Conv2d(c, c * 2, 3, stride=2, padding=1)
        self.b2 = nn.Sequential(nn.GroupNorm(8, c * 2), nn.SiLU(), nn.Conv2d(c * 2, c * 2, 3, padding=1))
        self.up = nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1)
        self.fuse = nn.Conv2d(c * 2, c, 1)
        self.out = nn.Conv2d(c, 1, 3, padding=1)
        self.cond_time = nn.Linear(c * 4 + c * 2, 2 * c * 2)

    def forward(self, noisy_mel: torch.Tensor, t: torch.Tensor,
                video: torch.Tensor) -> torch.Tensor:
        """noisy_mel (B,1,n_mels,T)，video (B,8,3,64,64)。"""
        cond = self.cond_proj(self.video_enc(video.transpose(1, 2)).flatten(1))
        t_emb = self.time_emb(t)
        h0 = self.b1(self.inp(noisy_mel))
        h1 = self.b2(self.down(h0))
        scale, shift = self.cond_time(torch.cat([t_emb, cond], -1)).chunk(2, -1)
        h1 = h1 * (1 + scale[..., None, None]) + shift[..., None, None]
        u = self.up(h1)
        if u.shape[-2:] != h0.shape[-2:]:
            u = F.pad(u, (0, h0.shape[-1] - u.shape[-1], 0, h0.shape[-2] - u.shape[-2]))
        return self.out(self.fuse(torch.cat([u, h0], dim=1)))

    def training_loss(self, mel: torch.Tensor, video: torch.Tensor,
                      flow: RectifiedFlow) -> torch.Tensor:
        t = flow.sample_t(mel.shape[0], mel.device)
        x_t, v = flow.noisy_and_target(mel, t)
        v_pred = self(x_t, t, video)
        return F.mse_loss(v_pred, v)

    @torch.no_grad()
    def generate(self, video: torch.Tensor, flow: RectifiedFlow,
                 steps: int = 8) -> torch.Tensor:
        B = video.shape[0]

        def fwd(x_t, t_scalar, **_):
            tt = torch.full((B,), float(t_scalar), device=video.device)
            return self(x_t, tt, video)

        return flow.sample(fwd, (B, 1, self.n_mels, self.mel_len), steps=steps,
                           device=video.device)


# ---------------------------------------------------------------- 混音 GCN

class MixerGCN(nn.Module):
    """节点为音轨的 GCN：预测每轨增益、3 段 EQ、混响发送量、声像。

    输出通道固定为 6，布局 `[gain, eq_low, eq_mid, eq_high, reverb, pan]`，
    与 `apply_mix` 的索引约定严格对应（改动此布局必须同步改 apply_mix）。
    """

    OUT_LAYOUT = ("gain", "eq_low", "eq_mid", "eq_high", "reverb", "pan")

    def __init__(self, feat_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.inp = nn.Linear(feat_dim, hidden)
        self.g1 = nn.Linear(hidden, hidden)
        self.g2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, len(self.OUT_LAYOUT))

    def forward(self, feats: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        """feats (B, N, F)，adj (B, N, N) 邻接（可为 None/未归一化）-> 参数 (B, N, 6)。"""
        B, N, _ = feats.shape
        if adj is None:
            adj = build_mixer_adj(N, feats.device, feats.dtype)
        else:
            adj = normalize_adj(adj)
        h = F.silu(self.inp(feats))
        h = F.silu(self.g1(torch.bmm(adj, h)))
        h = F.silu(self.g2(torch.bmm(adj, h)))
        raw = self.out(h)
        gain = torch.sigmoid(raw[..., 0:1]) * 2           # 0..2
        eq = torch.tanh(raw[..., 1:4])                    # ±1
        reverb = torch.sigmoid(raw[..., 4:5])             # 0..1
        pan = torch.tanh(raw[..., 5:6])                   # -1..1
        return torch.cat([gain, eq, reverb, pan], dim=-1)


def build_mixer_adj(n: int, device, dtype=torch.float32) -> torch.Tensor:
    """音轨邻接矩阵 (1, N, N)：自环 + 全连接弱耦合，行归一化。

    音轨数很少（单场景几十条），O(N²) 可接受；旧代码用裸 eye 会让 GCN
    退化成逐轨 MLP（相邻音轨零耦合）。
    """
    if n <= 0:
        return torch.zeros(1, 0, 0, device=device, dtype=dtype)
    adj = torch.full((n, n), 0.15, device=device, dtype=dtype)
    adj.fill_diagonal_(1.0)
    return normalize_adj(adj.unsqueeze(0))


def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    """行归一化邻接（加自环，防止度数 0 的行变成全 0）。"""
    adj = adj.float() + torch.eye(adj.shape[-1], device=adj.device, dtype=torch.float32)
    return adj / adj.sum(-1, keepdim=True).clamp_min(1e-6)


def _lowpass(x: torch.Tensor, k: int) -> torch.Tensor:
    """(N, T) 低通：Hann 窗 FIR（depthwise conv 一次算完，替代多次 avg_pool1d）。

    逐通道（depthwise）滤波：输入视为 (1, N, T)、权重 (N, 1, k)、groups=N。
    旧实现把 (N, T) 直接当单通道输入、却给了 N 组权重，groups=N 时报
    "expected input[3, 1, ...] to have 3 channels"。
    """
    if k <= 1:
        return x
    k = k if k % 2 == 1 else k + 1                     # 只用奇数核，输出长度不变
    w = torch.hann_window(k, device=x.device, dtype=x.dtype)
    w = w / w.sum().clamp_min(1e-12)
    pad = k // 2
    n, t = x.shape
    mode = "reflect" if t > pad else "replicate"
    xp = F.pad(x.unsqueeze(0), (pad, pad), mode=mode)  # (1, N, T+2p)
    weight = w.view(1, 1, -1).expand(n, 1, k)          # (N, 1, k)
    return F.conv1d(xp, weight, groups=n)[0, :, :t]


def _peak_normalize(x: torch.Tensor, ceiling: float = 1.0) -> torch.Tensor:
    """峰值归一化限幅：整段等比缩放，**保持各声道能量比**。

    此前的 torch.tanh 全声道统一作用会同时压缩左右/LFE 的相对能量（染色），
    且低电平段也会被非线性弯曲；等比缩放只在过载时起作用。
    """
    peak = x.abs().amax().clamp_min(1e-8)
    if float(peak) <= ceiling:
        return x
    return x * (ceiling / peak)


def apply_mix(tracks: list[torch.Tensor], params: torch.Tensor,
              sample_rate: int = 22050) -> torch.Tensor:
    """按 GCN 参数混音为 5.1 (6, T)。tracks: list of (T,)。

    params: MixerGCN 输出 (B, N, 6)，通道布局
    **[0]=gain、[1:4]=低/中/高 EQ、[4]=reverb、[5]=pan**
    （曾把 reverb 读成 3:4、pan 读成 4，导致 EQ 末维当混响、混响当声像）。
    """
    n = len(tracks)
    if n == 0:
        return torch.zeros(6, 1)
    T = max(t.shape[-1] for t in tracks)
    padded = [F.pad(t, (0, T - t.shape[-1])) for t in tracks]
    stack = torch.stack(padded)                            # (N, T)
    p = params.reshape(-1, n, 6)[0]                        # (N, 6)

    gain = p[:, 0:1]                                       # (N,1) 0..2
    eq = p[:, 1:4]                                         # (N,3) ±1
    reverb = p[:, 4:5]                                     # (N,1) 0..1
    pan = p[:, 5].clamp(-1, 1)                             # (N,)

    mixed = stack * gain
    low = _lowpass(mixed, 65)
    high = mixed - low
    # 三段 EQ：低/中/高 分别增益（中频以原信号为基准，增益 0.5 归一化）
    mixed = low * (1 + eq[:, 0:1]) + mixed * (1 + eq[:, 1:2]) * 0.5 \
        + high * (1 + eq[:, 2:3])

    delay = int(0.08 * sample_rate)
    wet = F.pad(mixed, (delay, 0))[..., :T] * 0.3
    mixed = mixed * (1 - reverb * 0.5) + wet * reverb

    # 等功率声像（旧实现用 (1-pan)/(1+pan) 会随声像偏移整体电平）
    theta = (pan + 1) * (math.pi / 4)
    gl, gr = torch.cos(theta)[:, None], torch.sin(theta)[:, None]
    inv = 1.0 / max(n, 1)
    left = (mixed * gl).sum(0) * inv                       # (T,)
    right = (mixed * gr).sum(0) * inv
    center = mixed.sum(0) * inv
    lfe = _lowpass(center[None], 101).squeeze(0) * 0.5
    out = torch.stack([left, right, center, lfe, left * 0.7, right * 0.7])  # 5.1
    return _peak_normalize(out)


def save_wav(waveform: torch.Tensor, path: str, sample_rate: int = 22050) -> None:
    """waveform (C, T) float [-1,1] -> 16-bit PCM WAV。

    WAV 通道顺序按写入顺序原样保留；5.1 约定为
    [L, R, C, LFE, SL, SR]（见 apply_mix）。
    """
    import wave

    import numpy as np
    if waveform.ndim == 1:
        waveform = waveform[None, :]
    if waveform.ndim != 2:
        raise ValueError(f"save_wav 需要 (C, T) 或 (T,) 波形，收到 {tuple(waveform.shape)}")
    n_ch = waveform.shape[0]
    if not 1 <= n_ch <= 8:
        raise ValueError(f"不支持的通道数 {n_ch}（WAV 支持 1..8，5.1 为 6）")
    data = waveform.detach().clamp(-1, 1).cpu().numpy()
    data = (data * 32767).astype(np.int16).T               # (T, C) 交错
    with wave.open(path, "wb") as w:
        w.setnchannels(data.shape[1])
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(data.tobytes())
