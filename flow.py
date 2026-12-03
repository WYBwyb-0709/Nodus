"""flow.py — Rectified Flow（流匹配）扩散调度，替代 DDPM。

训练：x_t = (1-t)·x0 + t·ε，目标速度 v = ε - x0（线性插值路径，直线路径学习）。
  时间步采样用 logit-normal（SD3 风格），侧重中段噪声区域。
采样：从纯噪声 x_1 出发，Euler 积分 x ← x - Δt·v̂，默认 8 步即可
  （相比 DDPM 50 步提速约 6 倍，且直线路径使少步采样误差远小于 DDIM）。

所有扩散模型（text2shape / motion / SR / Foley / vocoder）统一使用本调度。
"""
from __future__ import annotations

import torch


class RectifiedFlow:
    def __init__(self, device: str | torch.device = "cpu",
                 t_dist: str = "logit_normal", shift: float = 1.0):
        self.device = torch.device(device)
        self.t_dist = t_dist
        self.shift = shift  # 分辨率越高 shift 越大（SD3 经验）

    # ---------------------------------------------------------- 训练侧

    def sample_t(self, batch: int, device: torch.device | None = None) -> torch.Tensor:
        device = device or self.device
        if self.t_dist == "logit_normal":
            u = torch.randn(batch, device=device)
            t = torch.sigmoid(u)
        else:
            t = torch.rand(batch, device=device)
        # timestep shift：t' = s·t / (1 + (s-1)·t)
        s = self.shift
        return s * t / (1 + (s - 1) * t)

    def noisy_and_target(self, x0: torch.Tensor, t: torch.Tensor):
        """返回 (x_t, v_target)。t ∈ (0,1)，1 为纯噪声端。"""
        tb = t.view(-1, *([1] * (x0.ndim - 1)))
        eps = torch.randn_like(x0)
        x_t = (1 - tb) * x0 + tb * eps
        v_target = eps - x0
        return x_t, v_target

    # ---------------------------------------------------------- 采样侧

    @torch.no_grad()
    def sample(self, model_forward, shape: tuple, steps: int = 8,
               device: torch.device | None = None, **cond) -> torch.Tensor:
        """Euler 积分采样。

        model_forward(x_t, t_scalar, **cond) -> v_pred（与 x 同形）。
        """
        device = device or self.device
        x = torch.randn(shape, device=device)
        ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
        for i in range(steps):
            t_cur = ts[i]
            v = model_forward(x, t_cur, **cond)
            x = x + (ts[i + 1] - t_cur) * v   # Δt 为负，向 x0 端积分
        return x


def flow_matching_loss(model_forward, x0: torch.Tensor, flow: RectifiedFlow,
                       **cond) -> torch.Tensor:
    """通用流匹配训练损失：MSE(v̂, v)。"""
    import torch.nn.functional as F
    t = flow.sample_t(x0.shape[0], x0.device)
    x_t, v = flow.noisy_and_target(x0, t)
    v_pred = model_forward(x_t, t, **cond)
    return F.mse_loss(v_pred, v)
