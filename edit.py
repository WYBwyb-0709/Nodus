"""edit.py — 强化学习剪辑策略网络与 VQA 美学评分。

- VQAScorer：3D CNN，评估镜头美学质量（预训练于自标注数据）。
- EditorPolicy：MLP(256,256) 策略 + 价值双头，PPO 训练。
  状态 = 镜头特征（运动幅度、颜色直方图、情绪标签）；
  动作 = 选择镜头 / 切点；奖励 = VQA 分数 + 情绪曲线匹配度。

对应技术文档 §6.7。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VQAScorer(nn.Module):
    """3D CNN 美学评分：输入 (B, T, 3, H, W) 小分辨率片段 -> 分数 (B,) ∈ [0, 1]。"""

    def __init__(self, base_ch: int = 32):
        super().__init__()
        c = base_ch
        self.net = nn.Sequential(
            nn.Conv3d(3, c, 3, stride=(1, 2, 2), padding=1), nn.SiLU(),
            nn.Conv3d(c, c * 2, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(c * 2, c * 4, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool3d(1))
        self.head = nn.Linear(c * 4, 1)

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        if clip.ndim != 5:
            raise ValueError(f"VQAScorer 期望 (B,T,3,H,W)，得到 {tuple(clip.shape)}")
        h = self.net(clip.transpose(1, 2).float()).flatten(1)
        return torch.sigmoid(self.head(h)).squeeze(-1)


STATE_DIM = 3 + 16 + 8  # 运动幅度/亮度/对比度 + 颜色直方图(16) + 情绪 one-hot(8)
N_EMOTIONS = 8


class EditorPolicy(nn.Module):
    """PPO 演员-评论家：state (B, STATE_DIM) -> 动作分布参数 + 价值。"""

    def __init__(self, state_dim: int = STATE_DIM, n_shots: int = 16, hidden: int = 256):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(state_dim, hidden), nn.SiLU(),
                                      nn.Linear(hidden, hidden), nn.SiLU())
        self.policy = nn.Linear(hidden, n_shots)   # 选择镜头（离散）
        self.cut = nn.Linear(hidden, 1)            # 切点位置（连续 β 分布参数用）
        self.value = nn.Linear(hidden, 1)

    def forward(self, state: torch.Tensor):
        h = self.backbone(state)
        logits = self.policy(h)
        cut = torch.sigmoid(self.cut(h)).squeeze(-1)
        value = self.value(h).squeeze(-1)
        return logits, cut, value


def _standardize(adv: torch.Tensor) -> torch.Tensor:
    """优势标准化；样本数 <2 或方差为 0 时只去均值（避免除以 1e-8 放大噪声）。"""
    adv = adv.detach()
    if adv.numel() < 2:
        return adv - adv.mean()
    std = adv.std(unbiased=False)
    if float(std) < 1e-8:
        return adv - adv.mean()
    return (adv - adv.mean()) / (std + 1e-8)


def ppo_update(policy: EditorPolicy, optimizer: torch.optim.Optimizer,
               states: torch.Tensor, actions: torch.Tensor, old_logp: torch.Tensor,
               advantages: torch.Tensor, returns: torch.Tensor,
               clip_eps: float = 0.2, ent_coef: float = 0.01, vf_coef: float = 0.5,
               epochs: int = 4, kl_stop: float = 0.05) -> dict:
    """标准 PPO-clip 更新（离散镜头选择头）。

    F1：输入统一 detach（避免把上一个 batch 的图带进本次反传），
    并返回多轮平均统计 + 近似 KL，方便判断是否学到了东西。
    """
    adv = _standardize(advantages)
    actions = actions.detach().long().reshape(-1)
    old_logp = old_logp.detach().reshape(-1).float()
    ret = returns.detach().reshape(-1).float()
    if states.shape[0] != actions.shape[0]:
        raise ValueError(f"状态 {states.shape[0]} 与动作 {actions.shape[0]} 数量不一致")

    acc = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
    n = 0
    for _ in range(max(1, int(epochs))):
        logits, _, value = policy(states)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(actions)
        ratio = (logp - old_logp).exp()
        surr1 = ratio * adv
        surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
        pi_loss = -torch.min(surr1, surr2).mean()
        v_loss = F.mse_loss(value, ret)
        entropy = dist.entropy().mean()
        loss = pi_loss + vf_coef * v_loss - ent_coef * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            approx_kl = float((old_logp - logp).mean())
        acc["pi_loss"] += float(pi_loss)
        acc["v_loss"] += float(v_loss)
        acc["entropy"] += float(entropy)
        acc["approx_kl"] += approx_kl
        n += 1
        if approx_kl > kl_stop:  # 明显偏离行为策略：提前结束，避免跑飞
            break
    denom = max(n, 1)
    stats = {k: v / denom for k, v in acc.items()}
    stats["updates"] = n
    return stats


def compute_reward(vqa_score: torch.Tensor, emotion_curve: torch.Tensor,
                   target_curve: torch.Tensor, w_match: float = 1.0,
                   w_vqa: float = 1.0) -> torch.Tensor:
    """奖励 = w_vqa·VQA 美学分 + w_match·情绪曲线匹配度（负 MSE）。"""
    if emotion_curve.shape != target_curve.shape:
        raise ValueError(f"情绪曲线形状不一致：{tuple(emotion_curve.shape)} vs "
                         f"{tuple(target_curve.shape)}")
    match = -F.mse_loss(emotion_curve, target_curve, reduction="none").mean(-1)
    return w_vqa * vqa_score + w_match * match


def shot_features(clip: torch.Tensor, emotion_label: int) -> torch.Tensor:
    """从镜头片段提取手工特征：运动幅度、亮度、对比度、16-bin 亮度直方图、情绪 one-hot。

    clip: (T, 3, H, W) ∈ [0,1] -> (STATE_DIM,)
    单帧片段（T<2）没有运动信息，运动幅度取 0（旧实现会对空张量取均值得到 NaN）。
    """
    clip = torch.as_tensor(clip)
    if clip.ndim != 4:
        raise ValueError(f"shot_features 期望 (T,3,H,W)，得到 {tuple(clip.shape)}")
    clip = clip.float()
    if clip.shape[0] >= 2:
        motion = (clip[1:] - clip[:-1]).abs().mean()
    else:
        motion = clip.new_zeros(())
    brightness = clip.mean()
    contrast = clip.std() if clip.numel() > 1 else clip.new_zeros(())
    lum = clip.reshape(-1, clip.shape[1]).mean(-1) if clip.shape[1] == 3 else clip.reshape(-1)
    hist = torch.histc(lum.clamp(0.0, 1.0), bins=16, min=0.0, max=1.0)
    hist = hist / hist.sum().clamp_min(1.0)
    emo = F.one_hot(torch.tensor(int(emotion_label) % N_EMOTIONS, device=clip.device),
                    N_EMOTIONS).float()
    return torch.cat([torch.stack([motion, brightness, contrast]), hist, emo])
