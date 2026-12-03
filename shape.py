"""shape.py — 文本→3D 扩散模型（SDF 潜在扩散，v14：Rectified Flow + MoE 风格化）。

- ShapeVAE：3D 卷积自编码器，64³ SDF <-> 8³×4 潜在码
- UNet3D：条件扩散主干（时间嵌入 + 文本条件 FiLM），瓶颈层为 MoE FFN
  （top-2 路由 + 风格嵌入，不同美术风格走不同专家）
- Text2ShapeLDM：流匹配训练 + 8 步 Euler 采样（替代 DDPM 50 步）
- sdf_to_stl：Marching Cubes 提取网格 → 简化（≤2 万面）→ 二进制 STL

对应技术文档 §5.2、§6.2。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow import RectifiedFlow
from moe import MoEFeedForward


# ---------------------------------------------------------------- 3D VAE

class ConvBlock3D(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, cin), nn.SiLU(),
            nn.Conv3d(cin, cout, 3, padding=1),
            nn.GroupNorm(8, cout), nn.SiLU(),
            nn.Conv3d(cout, cout, 3, padding=1))

    def forward(self, x):
        return self.net(x)


class ShapeVAE(nn.Module):
    """64³ SDF <-> 8³×4 潜在码。KL 正则，标准 VAE 训练。"""

    def __init__(self, latent_ch: int = 4, base_ch: int = 64, kl_weight: float = 1e-6):
        super().__init__()
        c = base_ch
        self.kl_weight = kl_weight
        # 编码：64 -> 32 -> 16 -> 8
        self.enc = nn.Sequential(
            nn.Conv3d(1, c, 3, stride=2, padding=1), ConvBlock3D(c, c),
            nn.Conv3d(c, c * 2, 3, stride=2, padding=1), ConvBlock3D(c * 2, c * 2),
            nn.Conv3d(c * 2, c * 4, 3, stride=2, padding=1), ConvBlock3D(c * 4, c * 4))
        self.to_mu = nn.Conv3d(c * 4, latent_ch, 1)
        self.to_logvar = nn.Conv3d(c * 4, latent_ch, 1)
        self.from_z = nn.Conv3d(latent_ch, c * 4, 1)
        self.dec = nn.Sequential(
            ConvBlock3D(c * 4, c * 4), nn.ConvTranspose3d(c * 4, c * 2, 4, stride=2, padding=1),
            ConvBlock3D(c * 2, c * 2), nn.ConvTranspose3d(c * 2, c, 4, stride=2, padding=1),
            ConvBlock3D(c, c), nn.ConvTranspose3d(c, 1, 4, stride=2, padding=1))

    def encode(self, sdf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(sdf)
        return self.to_mu(h), self.to_logvar(h).clamp(-20, 20)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(self.from_z(z))

    def forward(self, sdf: torch.Tensor):
        mu, logvar = self.encode(sdf)
        recon = self.decode(self.reparameterize(mu, logvar))
        rec_loss = F.l1_loss(recon, sdf)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = rec_loss + self.kl_weight * kl
        return recon, loss, {"rec": rec_loss.item(), "kl": kl.item()}


# ---------------------------------------------------------------- 条件 3D UNet（瓶颈 MoE）

class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        half = dim // 2
        # 频率表与输入无关，构造一次即可；persistent=False 保持 state_dict 兼容
        if half > 0:
            self.register_buffer(
                "freqs",
                torch.exp(-math.log(10000) * torch.arange(half) / half),
                persistent=False)
        else:
            self.register_buffer("freqs", torch.empty(0), persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # 兼容 0 维标量（flow.sample 逐步传入单个时间步）与 (B,) 向量
        t = torch.as_tensor(t, device=t.device if isinstance(t, torch.Tensor) else None)
        t = t.float().reshape(-1)
        freqs = self.freqs
        if freqs.device != t.device:
            freqs = freqs.to(t.device)
        args = t[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock3D(nn.Module):
    """带时间 FiLM 与文本条件的 3D 残差块；use_moe=True 时附加 MoE 通道混合。"""

    def __init__(self, ch: int, time_dim: int, cond_dim: int,
                 use_moe: bool = False, moe_kw: dict | None = None):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv3d(ch, ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, 2 * ch)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv3d(ch, ch, 3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, ch)
        self.use_moe = use_moe
        if use_moe:
            self.moe_norm = nn.GroupNorm(8, ch)
            self.moe = MoEFeedForward(ch, ch * 4, **(moe_kw or {}))

    def forward(self, x, t_emb, cond, style=None):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(t_emb).chunk(2, dim=-1)
        h = h * (1 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        h = h + self.cond_proj(cond)[:, :, None, None, None]
        x = x + self.conv2(F.silu(self.norm2(h)))
        aux = x.new_zeros(())
        if self.use_moe:
            B, C, *sp = x.shape
            m, aux = self.moe(self.moe_norm(x).reshape(B, C, -1).transpose(1, 2),
                              style=style)
            x = x + m.transpose(1, 2).reshape(B, C, *sp)
        return x, aux


class UNet3D(nn.Module):
    """8³ 潜在空间上的小型 3D U-Net（两级下采样）。瓶颈层 MoE 风格化。"""

    def __init__(self, latent_ch: int = 4, base_ch: int = 64, cond_dim: int = 256,
                 use_moe: bool = True, moe_kw: dict | None = None):
        super().__init__()
        c = base_ch
        self.time_emb = nn.Sequential(SinusoidalTimeEmb(c * 4), nn.Linear(c * 4, c * 4),
                                      nn.SiLU(), nn.Linear(c * 4, c * 4))
        self.inp = nn.Conv3d(latent_ch, c, 3, padding=1)
        self.d1 = ResBlock3D(c, c * 4, cond_dim)
        self.down1 = nn.Conv3d(c, c * 2, 3, stride=2, padding=1)
        self.d2 = ResBlock3D(c * 2, c * 4, cond_dim)
        self.down2 = nn.Conv3d(c * 2, c * 4, 3, stride=2, padding=1)
        # 瓶颈：MoE（风格特化主要发生在这里）
        self.mid1 = ResBlock3D(c * 4, c * 4, cond_dim, use_moe=use_moe, moe_kw=moe_kw)
        self.mid2 = ResBlock3D(c * 4, c * 4, cond_dim)
        self.up2 = nn.ConvTranspose3d(c * 4, c * 2, 4, stride=2, padding=1)
        self.fuse2 = nn.Conv3d(c * 4, c * 2, 1)
        self.u2 = ResBlock3D(c * 2, c * 4, cond_dim)
        self.up1 = nn.ConvTranspose3d(c * 2, c, 4, stride=2, padding=1)
        self.fuse1 = nn.Conv3d(c * 2, c, 1)
        self.u1 = ResBlock3D(c, c * 4, cond_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(),
                                 nn.Conv3d(c, latent_ch, 3, padding=1))

    def forward(self, z, t, cond, style=None, return_aux: bool = False):
        t = torch.as_tensor(t, device=z.device).float().reshape(-1)
        if t.numel() == 1 and z.shape[0] > 1:      # 标量时间步在整批上共享
            t = t.expand(z.shape[0])
        if t.numel() != z.shape[0]:
            raise ValueError(f"时间步数量 {t.numel()} 与 batch {z.shape[0]} 不一致")
        t_emb = self.time_emb(t)
        aux = z.new_zeros(())
        h0, _ = self.d1(self.inp(z), t_emb, cond)
        h1, _ = self.d2(self.down1(h0), t_emb, cond)
        m, a1 = self.mid1(self.down2(h1), t_emb, cond, style=style)
        m, _ = self.mid2(m, t_emb, cond)
        aux = aux + a1
        u = self.up2(m)
        u, _ = self.u2(self.fuse2(torch.cat([u, h1], dim=1)), t_emb, cond)
        u = self.up1(u)
        u, _ = self.u1(self.fuse1(torch.cat([u, h0], dim=1)), t_emb, cond)
        out = self.out(u)
        return (out, aux) if return_aux else out


# ---------------------------------------------------------------- 文本→形状 LDM

class Text2ShapeLDM(nn.Module):
    """潜在流匹配：文本条件 + 风格 -> 8³×4 潜在码 -> VAE 解码为 64³ SDF。"""

    def __init__(self, latent_ch: int = 4, base_ch: int = 64, cond_dim: int = 256,
                 vae: ShapeVAE | None = None, moe_kw: dict | None = None):
        super().__init__()
        self.vae = vae or ShapeVAE(latent_ch, base_ch)
        self.unet = UNet3D(latent_ch, base_ch, cond_dim, use_moe=True, moe_kw=moe_kw)
        self.latent_ch = latent_ch
        self.aux_weight = 0.01  # MoE 负载均衡损失权重

    def training_loss(self, sdf: torch.Tensor, cond: torch.Tensor,
                      flow: RectifiedFlow, style: torch.Tensor | None = None) -> torch.Tensor:
        with torch.no_grad():
            z0, _ = self.vae.encode(sdf)
        t = flow.sample_t(sdf.shape[0], sdf.device)
        z_t, v = flow.noisy_and_target(z0, t)
        v_pred, aux = self.unet(z_t, t, cond, style=style, return_aux=True)
        return F.mse_loss(v_pred, v) + self.aux_weight * aux

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, flow: RectifiedFlow, latent_res: int = 8,
               steps: int = 8, style: torch.Tensor | None = None) -> torch.Tensor:
        """8 步 Euler 采样，返回 64³ SDF（B, 1, R, R, R）。"""
        B = cond.shape[0]
        shape = (B, self.latent_ch, latent_res, latent_res, latent_res)

        def fwd(x_t, t_scalar, **_):
            tt = torch.full((B,), float(t_scalar), device=x_t.device)
            return self.unet(x_t, tt, cond, style=style)

        z = flow.sample(fwd, shape, steps=steps, device=cond.device)
        return self.vae.decode(z)


# ---------------------------------------------------------------- SDF -> STL

def sdf_to_mesh(sdf: np.ndarray, level: float = 0.0, spacing: float = 2.0):
    """Marching Cubes：SDF 体数据 -> (vertices, faces)。

    优先 skimage；缺失时退回 trimesh 体素转网格；都没有则用朴素体素表面法。
    """
    sdf = np.asarray(sdf, dtype=np.float32)
    if sdf.ndim == 4 and sdf.shape[0] == 1:      # 允许 (1, R, R, R)
        sdf = sdf[0]
    if sdf.ndim == 4 and sdf.shape[1] == 1:
        sdf = sdf[:, 0]
    if sdf.ndim != 3:
        raise ValueError(f"sdf_to_mesh 期望 3D 体数据，得到 {sdf.shape}")
    if not np.isfinite(sdf).all():
        raise ValueError("SDF 体数据包含 NaN/Inf，无法提取等值面")
    lo, hi = float(sdf.min()), float(sdf.max())
    if not (lo <= level <= hi):
        raise ValueError(f"等值面 level={level} 不在 SDF 值域 [{lo:.3f}, {hi:.3f}] 内")
    try:
        from skimage.measure import marching_cubes  # type: ignore
        verts, faces, _, _ = marching_cubes(sdf, level=level)
        if len(faces) == 0:
            raise ValueError("Marching Cubes 未生成任何面片")
        return verts * spacing, faces
    except ImportError:
        pass
    try:
        trimesh = __import__("trimesh")
        # 旧实现调用了不存在的 trimesh.voxel.ops.multibox.apply_voxel_arrays，
        # 那条分支实际从未生效（总是抛 AttributeError 后落到朴素回退）。
        multibox = trimesh.voxel.ops.multibox
        mesh = multibox(sdf < level, pitch=spacing)
        verts = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        if len(faces) > 0:
            return verts, faces
    except Exception:
        pass
    # 朴素回退：表面体素各面片（质量差但保证可用）
    occ = sdf < level
    verts, faces = [], []
    idx = {}
    faces_of_cube = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
                     (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    corners = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
               (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]

    def vid(x, y, z):
        key = (x, y, z)
        if key not in idx:
            idx[key] = len(verts)
            verts.append((x * spacing, y * spacing, z * spacing))
        return idx[key]

    D, H, W = occ.shape
    for x in range(D - 1):
        for y in range(H - 1):
            for z in range(W - 1):
                if not occ[x, y, z]:
                    continue
                exposed = (x == 0 or not occ[x - 1, y, z]) or (x + 1 >= D or not occ[x + 1, y, z]) or \
                          (y == 0 or not occ[x, y - 1, z]) or (y + 1 >= H or not occ[x, y + 1, z]) or \
                          (z == 0 or not occ[x, y, z - 1]) or (z + 1 >= W or not occ[x, y, z + 1])
                if not exposed:
                    continue
                ids = [vid(x + dx, y + dy, z + dz) for dx, dy, dz in corners]
                for a, b, c, d in faces_of_cube:
                    faces.append((ids[a], ids[b], ids[c]))
                    faces.append((ids[a], ids[c], ids[d]))
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64)


def simplify_mesh(vertices: np.ndarray, faces: np.ndarray,
                  max_faces: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """二次误差简化到 max_faces 以下（trimesh 可用时）。

    没有 trimesh 时退回**顶点聚类**简化：按体素尺寸量化顶点、合并重复顶点、
    丢弃退化三角形。旧实现直接 `faces[linspace(...)]` 随机抽面，会把网格
    打成筛子（保留的面互相不连通），聚类法虽然粗糙但仍是闭合面片集合。
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) <= max_faces:
        return vertices, faces
    try:
        trimesh = __import__("trimesh")
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
        return np.asarray(mesh.vertices), np.asarray(mesh.faces)
    except Exception:
        pass
    scale = float(np.abs(vertices).max()) or 1.0

    def _cluster(step: float):
        keys = np.round(vertices / step).astype(np.int64)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        nf = inv[faces]
        ok = ((nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) &
              (nf[:, 0] != nf[:, 2]))
        return inv, np.unique(np.sort(nf[ok], axis=1), axis=0)

    # 目标面数 -> 体素边长（面数大致随边长平方衰减），再用几次放大逼近
    step = max(scale * 2.0 * math.sqrt(max_faces / max(len(faces), 1)), 1e-6)
    inv, new_faces = _cluster(step)
    for _ in range(12):
        if len(new_faces) <= max_faces:
            break
        step *= 1.25
        inv, new_faces = _cluster(step)

    used = np.unique(new_faces) if len(new_faces) else np.zeros(0, dtype=np.int64)
    remap = np.full(int(inv.max()) + 1 if inv.size else 1, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    new_verts = np.zeros((len(used), 3), dtype=np.float32)
    counts = np.zeros(len(used), dtype=np.float32)
    if len(used):
        sel = remap[inv] >= 0                       # 未被任何面引用的聚类直接丢弃
        np.add.at(new_verts, remap[inv][sel], vertices[sel])
        np.add.at(counts, remap[inv][sel], 1.0)
        new_verts /= np.maximum(counts[:, None], 1.0)
        out_faces = remap[new_faces].astype(np.int64)
    else:
        out_faces = np.zeros((0, 3), dtype=np.int64)
    return new_verts, out_faces


def write_stl(vertices: np.ndarray, faces: np.ndarray, path: str | Path) -> None:
    """二进制 STL 写出（含面法线，向量化写入）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"顶点应为 (N,3)，得到 {v.shape}")
    if f.size == 0:
        f = np.zeros((0, 3), dtype=np.int64)
    f = f.reshape(-1, 3).astype(np.int64)
    if len(f) and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("面片索引越界")
    tri = v[f]                                    # (F, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(f), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", 9),
                                           ("attr", "<u2")]))
    rec["n"] = n.astype(np.float32)
    rec["v"] = tri.reshape(len(f), 9).astype(np.float32)
    header = np.zeros(1, dtype=np.dtype([("head", "u1", 80), ("count", "<u4"),
                                         ("data", rec.dtype, (len(f),))]))
    header["count"] = len(f)
    header["data"] = rec
    with open(path, "wb") as fp:
        header.tofile(fp)

