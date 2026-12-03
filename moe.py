"""moe.py — 稀疏专家混合（MoE）与风格系统。

设计目标：让同一套模型生成不同艺术风格——
- StyleRegistry：风格注册表（写实 / 动漫 / 赛博朋克 / 水墨 / 复古胶片…），
  每种风格有可学习嵌入，作为路由器的条件信号。
- MoEFeedForward：top-k 稀疏路由的前馈层。路由输入 = token 特征 ⊕ 风格嵌入，
  不同风格激活不同专家组合；专家本身在训练中自发特化。
- 负载均衡损失（Switch Transformer 式）：防止路由塌缩到少数专家。

接入点：LLM（剧本文风）、text2shape / motion / SR 的 UNet 残差块。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# 风格注册表放在 styles.py（stdlib-only）：cfg / GUI 校验时不必 import torch。
# 这里 re-export，保持 `from moe import STYLE_NAMES, style_id` 的兼容性。
from styles import STYLE_IDS, STYLE_NAMES, style_id  # noqa: F401


class MoEFeedForward(nn.Module):
    """Top-k 稀疏 MoE 前馈层。

    输入 x: (..., d_model)；style: (d_style,) 或 (..., d_style) 风格嵌入（可选）。
    返回 (输出, 负载均衡辅助损失)。
    """

    def __init__(self, d_model: int, d_hidden: int, n_experts: int = 8,
                 top_k: int = 2, d_style: int = 0, n_styles: int = len(STYLE_NAMES),
                 dropout: float = 0.0):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.d_style = d_style
        if d_style > 0:
            self.style_emb = nn.Embedding(n_styles, d_style)
        self.router = nn.Linear(d_model + d_style, n_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(d_hidden, d_model))
            for _ in range(n_experts)])

    def forward(self, x: torch.Tensor, style: torch.Tensor | int | None = None):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])                       # (N, d)
        N = flat.shape[0]

        if self.d_style > 0:
            if style is None:
                style = 0
            if isinstance(style, int):
                idx = torch.tensor([style], device=flat.device)
                s = self.style_emb(idx).expand(N, -1)
            elif style.ndim == 1 and style.dtype != torch.long:
                # 已是嵌入向量 (d_style,)，直接广播
                s = style.to(flat.dtype).reshape(1, -1).expand(N, -1)
            else:
                # 否则视为风格 id 序列（长度 1 或 N）
                st = style.reshape(-1).long().to(flat.device)
                e = self.style_emb(st)
                if e.shape[0] == 1:
                    s = e.expand(N, -1)
                elif e.shape[0] == N:
                    s = e
                else:
                    raise ValueError(
                        f"style 长度 {e.shape[0]} 与 token 数 {N} 不匹配（应为 1 或 N）")
            router_in = torch.cat([flat, s], dim=-1)
        else:
            router_in = flat

        logits = self.router(router_in)                       # (N, E)
        probs = F.softmax(logits, dim=-1)
        top_w, top_i = torch.topk(probs, self.top_k, dim=-1)  # (N, k)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        # 按专家合批：每个专家只前向一次，处理所有路由到它的 token。
        # (旧实现是 top_k × E 次小 batch 的布尔索引，Python/小算子开销占主导；
        #  topk 保证同一行选到的专家互不相同，所以每个专家内 token 不重复。)
        out = torch.zeros_like(flat)
        picks = top_i.reshape(-1)                       # (N*k,)
        weights = top_w.reshape(-1)                     # (N*k,)
        tokens = torch.arange(N, device=flat.device).repeat_interleave(self.top_k)
        for e, expert in enumerate(self.experts):
            sel = (picks == e).nonzero(as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            t_e = tokens[sel]
            out.index_add_(0, t_e, weights[sel].unsqueeze(-1) * expert(flat[t_e]))

        # Switch 式负载均衡损失：importance × fraction（fraction 用 top-1 路由统计）
        importance = probs.mean(0)                            # (E,)
        one_hot = F.one_hot(top_i[:, 0], self.n_experts).float().mean(0)
        aux_loss = self.n_experts * (importance * one_hot).sum()
        return out.reshape(*shape), aux_loss


class MoEBlock(nn.Module):
    """可直接替换 nn.Sequential(Linear, GELU, Linear) 的 MoE MLP 包装。

    B17：默认返回**张量**（与 nn.Sequential 行为一致），需要辅助损失时
    显式 `forward(..., return_aux=True)`。旧实现无条件返回 (out, aux) 元组，
    把它当 MLP 替换进任何 `x = self.mlp(x)` 的地方都会静默变成元组运算。
    """

    def __init__(self, d_model: int, mult: int = 4, **kw):
        super().__init__()
        self.moe = MoEFeedForward(d_model, d_model * mult, **kw)

    def forward(self, x, style=None, return_aux: bool = False):
        out, aux = self.moe(x, style)
        return (out, aux) if return_aux else out
