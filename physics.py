"""physics.py — 神经物理 GNN 与积分器。

- 图构建：节点为角色/物体，边为距离 < 2m 的节点对（含自环）。
- PhysicsGNN：3 层消息传递图卷积。节点特征 = 位置(3) + 速度(3) +
  形状潜码(16) + 类别 one-hot(5)；输出线性+角加速度 (6)。
- 半隐式欧拉积分；基于场景 SDF 的碰撞处理（穿透回退 + 速度反弹）。

对应技术文档 §5.4、§6.3。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NODE_FEAT = 3 + 3 + 16 + 5  # pos, vel, shape latent, class one-hot


def build_radius_graph(pos: torch.Tensor, radius: float = 2.0,
                       max_nodes_dense: int = 256) -> torch.Tensor:
    """pos: (N, 3) -> edge_index (2, E)，含自环。

    D12：节点数多时用网格分桶做邻域搜索（O(N) 期望），只在 N 小时才走
    O(N²) 的 cdist 稠密路径；旧实现无条件构造 N×N 距离矩阵。
    """
    n = pos.shape[0]
    device = pos.device
    if n == 0:
        return torch.zeros(2, 0, dtype=torch.long, device=device)
    r = float(radius)
    if n > max_nodes_dense:
        # 网格分桶（桶边长 = radius）：只比较相邻 3×3×3 桶内的节点
        cells: dict[tuple[int, int, int], list[int]] = {}
        cpos = pos.detach().cpu()
        for i in range(n):
            c = (int(cpos[i, 0] // r), int(cpos[i, 1] // r), int(cpos[i, 2] // r))
            cells.setdefault(c, []).append(i)
        pairs: list[tuple[int, int]] = []
        for c, nodes in cells.items():
            cand: list[int] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        cand.extend(cells.get((c[0] + dx, c[1] + dy, c[2] + dz), ()))
            if len(cand) <= 1:
                continue
            ii = torch.tensor(nodes, dtype=torch.long, device=device)
            jj = torch.tensor(cand, dtype=torch.long, device=device)
            d = (pos[ii].unsqueeze(1) - pos[jj].unsqueeze(0)).norm(dim=-1)
            hit = (d < r).nonzero(as_tuple=False)
            pairs.extend((int(ii[a]), int(jj[b])) for a, b in hit.tolist())
        if pairs:
            p = torch.tensor(pairs, dtype=torch.long, device=device)
            edges = [torch.unique(p, dim=0).t().contiguous()]
        else:
            edges = [torch.zeros(2, 0, dtype=torch.long, device=device)]
    else:
        d = torch.cdist(pos, pos)
        mask = (d < r) | torch.eye(n, dtype=torch.bool, device=device)
        edges = [mask.nonzero(as_tuple=False).t().contiguous()]
    self_loops = torch.arange(n, device=device).unsqueeze(0).repeat(2, 1)
    out = torch.cat([*edges, self_loops], dim=1)
    return torch.unique(out.t(), dim=0).t().contiguous()


class MessagePassingLayer(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(2 * ch + 1, ch), nn.SiLU(), nn.Linear(ch, ch))
        self.node_mlp = nn.Sequential(nn.Linear(2 * ch, ch), nn.SiLU(), nn.Linear(ch, ch))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor,
                pos: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        dist = (pos[src] - pos[dst]).norm(dim=-1, keepdim=True)
        m = self.edge_mlp(torch.cat([h[src], h[dst], dist], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, m)
        # B18：按入度取平均。旧实现是裸 index_add_（求和）：邻居越多聚合消息
        # 模长越大，加速度会随同场角色数漂移，放 10 个角色像放 1 个的 10 倍。
        deg = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype).index_add_(
            0, dst, torch.ones(dist.shape[0], device=h.device, dtype=h.dtype))
        agg = agg / deg.clamp_min(1.0).unsqueeze(-1)   # (n,) -> (n, 1) 广播到 (n, C)
        return h + self.node_mlp(torch.cat([h, agg], dim=-1))


class PhysicsGNN(nn.Module):
    """3 层 GNN：预测每个节点的线性加速度 (3) 与角加速度 (3)。"""

    def __init__(self, hidden: int = 128, n_layers: int = 3, node_feat: int = NODE_FEAT):
        super().__init__()
        self.inp = nn.Linear(node_feat, hidden)
        self.layers = nn.ModuleList(MessagePassingLayer(hidden) for _ in range(n_layers))
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6))

    def forward(self, x: torch.Tensor, pos: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for layer in self.layers:
            h = layer(h, edge_index, pos)
        return self.out(h)


class PhysicsSimulator:
    """世界状态的物理推进：GNN 加速度 -> 半隐式欧拉 -> SDF 碰撞响应。"""

    def __init__(self, gnn: PhysicsGNN, dt: float = 1.0 / 120.0,
                 gravity: float = -9.8, radius: float = 2.0,
                 restitution: float = 0.6):
        self.gnn = gnn
        self.dt = dt
        self.gravity = gravity
        self.radius = radius
        self.restitution = float(restitution)

    @staticmethod
    def make_node_features(pos, vel, shape_latent, cls_idx) -> torch.Tensor:
        cls = F.one_hot(cls_idx.long(), 5).float()
        return torch.cat([pos, vel, shape_latent, cls], dim=-1)

    def step(self, pos: torch.Tensor, vel: torch.Tensor, shape_latent: torch.Tensor,
             cls_idx: torch.Tensor, sdf_fn=None) -> tuple[torch.Tensor, torch.Tensor]:
        """推进一个物理帧。sdf_fn(xyz)->(N,) 场景有符号距离（可选）。"""
        x = self.make_node_features(pos, vel, shape_latent, cls_idx)
        ei = build_radius_graph(pos, self.radius)
        acc = self.gnn(x, pos, ei)[:, :3]
        acc = acc + torch.tensor([0.0, self.gravity, 0.0], device=pos.device)
        vel = vel + acc * self.dt
        pos = pos + vel * self.dt
        if sdf_fn is not None:
            pos, vel = self._collide(pos, vel, sdf_fn, self.restitution)
        return pos, vel

    @staticmethod
    def _collide(pos: torch.Tensor, vel: torch.Tensor, sdf_fn,
                 restitution: float = 0.6) -> tuple:
        """穿透回退 + 法向反弹。

        K6：数值梯度只对**已穿透**的节点计算（旧实现对全部节点各做 6 次
        SDF 采样，节点越多越慢）；反弹改用标准恢复系数形式
        v' = v - (1+e)·v_n（旧实现固定 1.8·v_n，等价于 e=0.8 的能量注入写成
        了 1.8 倍，多物体场景会越撞越飞）。
        """
        d = sdf_fn(pos)
        pen = d < 0.0
        if not pen.any():
            return pos, vel
        eps = 1e-3
        idx = pen.nonzero(as_tuple=False).squeeze(-1)
        p = pos[idx]
        grads = []
        for axis in range(3):
            off = torch.zeros_like(p)
            off[:, axis] = eps
            grads.append((sdf_fn(p + off) - sdf_fn(p - off)) / (2 * eps))
        normal = F.normalize(torch.stack(grads, dim=-1), dim=-1)
        out_pos = pos.index_copy(0, idx, p - normal * d[idx].clamp(max=0)[:, None])
        vn = (vel[idx] * normal).sum(-1, keepdim=True)
        new_v = vel[idx] - (1.0 + float(restitution)) * vn.clamp(max=0) * normal
        return out_pos, vel.index_copy(0, idx, new_v)
