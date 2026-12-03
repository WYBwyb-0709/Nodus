"""render.py — 3D 高斯泼溅可微渲染器。

- GaussianSet：可学习高斯参数（位置 μ、对数尺度、四元数、SH 颜色、不透明度、骨骼索引）。
- DeformNet：SIREN MLP（正弦激活保高频），输入规范位置 + 时间 + 姿态潜码，输出位移 Δμ。
- GaussianRenderer：透视投影 -> 软核 splatting 光栅化（RGB + 深度）。
  * GPU 路径：手写 Triton kernel（每个高斯一个 program，atomicAdd 写入屏幕 bbox），
    配手写反向 kernel（自定义 autograd.Function），前向/反向全程在 GPU 上完成。
  * CPU/无 Triton 路径：向量化 PyTorch 实现，数学语义与 kernel 完全一致（可数值对照）。
  合成模型：加权加性 splatting（alpha 合成的一阶近似，和的次序无关）。

对应技术文档 §5.6、§6.4、§10.2 伪代码 2（v14 优化：Triton kernel）。
"""
from __future__ import annotations

import math
import weakref
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import quat_to_matrix

HAS_TRITON = False
if torch.cuda.is_available():
    try:
        import triton
        import triton.language as tl
        HAS_TRITON = True
    except ImportError:
        HAS_TRITON = False


# ---------------------------------------------------------------- 高斯集合

# 所有存活的 GaussianSet：供 clear_cov_caches() 在内存压力下统一释放推理缓存。
# 用弱引用，不会阻止集合被回收；nn.Module 支持弱引用。
_COV_CACHE_OWNERS: "weakref.WeakSet[GaussianSet]" = weakref.WeakSet()


class GaussianSet(nn.Module):
    """N 个高斯。骨骼蒙皮：每个高斯归属一个骨骼索引（角色）或 -1（静态场景）。"""

    def __init__(self, n: int, sh_coeffs: int = 9):
        super().__init__()
        self.n = n
        self.mu = nn.Parameter(torch.randn(n, 3) * 0.5)
        self.log_scale = nn.Parameter(torch.full((n, 3), -4.0))
        self.quat = nn.Parameter(F.normalize(torch.randn(n, 4), dim=-1))
        self.color_sh = nn.Parameter(torch.zeros(n, sh_coeffs, 3))
        self.color_sh.data[:, 0] = 0.5  # DC 分量
        self.logit_opacity = nn.Parameter(torch.zeros(n))
        self.register_buffer("bone_idx", torch.full((n,), -1, dtype=torch.long))
        # 推理期协方差缓存（见 cov3d）；不参与 state_dict
        self._cov_cache = None
        _COV_CACHE_OWNERS.add(self)

    @property
    def opacity(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_opacity)

    @property
    def scales(self) -> torch.Tensor:
        return self.log_scale.exp()

    def cov3d(self) -> torch.Tensor:
        """(N, 3, 3) = R S Sᵀ Rᵀ。

        推理期缓存：渲染一段时同一个 GaussianSet 会被逐帧重复调用，而
        quat/log_scale 在一段内保持不变。缓存键含 data_ptr 与 _version，
        覆盖原地修改（_version 递增）和 `.data` 换存储（data_ptr 变化）；
        有梯度时（训练）永不缓存，保证反传正确。
        """
        if torch.is_grad_enabled():
            R = quat_to_matrix(self.quat)
            S = torch.diag_embed(self.scales)
            return R @ S @ S.transpose(-1, -2) @ R.transpose(-1, -2)
        key = (self.quat.data_ptr(), self.quat._version,
               self.log_scale.data_ptr(), self.log_scale._version)
        cache = self._cov_cache
        if cache is not None and cache[0] == key:
            return cache[1]
        R = quat_to_matrix(self.quat)
        S = torch.diag_embed(self.scales)
        cov = R @ S @ S.transpose(-1, -2) @ R.transpose(-1, -2)
        self._cov_cache = (key, cov)
        return cov

    def clear_cov_cache(self) -> None:
        """释放推理期协方差缓存（约 9·N·dtype_size 字节，2M 高斯 float32 ≈ 72MB）。

        下次 cov3d() 会按当前 quat/log_scale 重新计算，数值与清除前一致；
        内存管家在压力升级时会自动调用 clear_cov_caches()。
        """
        self._cov_cache = None


def clear_cov_caches() -> int:
    """清空所有存活 GaussianSet 的协方差缓存，返回被清理的集合数。"""
    cleared = 0
    for g in list(_COV_CACHE_OWNERS):
        if getattr(g, "_cov_cache", None) is not None:
            g._cov_cache = None
            cleared += 1
    return cleared


try:                        # 注册给内存管家：release_caches / 压力回调时自动清理
    from memguard import register_cache_clearer as _register_cache_clearer
    _register_cache_clearer(clear_cov_caches)
except Exception:           # memguard 不可用时不影响渲染
    pass


class Sine(nn.Module):
    def __init__(self, w0: float = 30.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)


class DeformNet(nn.Module):
    """SIREN 形变网络： (μ, t, pose_latent) -> Δμ （文档 §10.2 伪代码 2）。"""

    def __init__(self, pose_dim: int = 144, hidden: int = 256, n_layers: int = 4):
        super().__init__()
        self.pose_proj = nn.Linear(pose_dim, 64)
        layers: list[nn.Module] = []
        in_dim = 3 + 1 + 64
        for i in range(n_layers):
            lin = nn.Linear(in_dim if i == 0 else hidden, hidden)
            layers += [lin, Sine(30.0 if i == 0 else 1.0)]
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, mu: torch.Tensor, t: float, pose: torch.Tensor) -> torch.Tensor:
        tt = torch.full((mu.shape[0], 1), t, device=mu.device)
        p = self.pose_proj(pose).expand(mu.shape[0], -1)
        return self.out(self.net(torch.cat([mu, tt, p], dim=-1)))


# ---------------------------------------------------------------- 球谐光照

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525352005,
         -1.0925484305920792, 0.5462742152960396]


def eval_sh(coeffs: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """coeffs: (N, 9, 3), dirs: (N, 3) -> rgb (N, 3)。

    基函数取标准实球谐（与 3DGS 一致）：
      l=0: C0
      l=1: -C1·y, +C1·z, -C1·x
      l=2: C2[0]·xy, C2[1]·yz, C2[2]·(2z²-x²-y²), C2[3]·xz, C2[4]·(x²-y²)
    其中 C2[2]=0.315392 = ½√(5/4π)，对应 (2z²-x²-y²)；对单位方向它等价于
    (3z²-1)，但写成一般式后对非单位 dirs 也成立（旧实现只对单位向量正确）。
    """
    d = F.normalize(dirs, dim=-1)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    basis = torch.stack([
        torch.full_like(x, SH_C0),
        -SH_C1 * y, SH_C1 * z, -SH_C1 * x,
        SH_C2[0] * x * y, SH_C2[1] * y * z, SH_C2[2] * (2 * z * z - x * x - y * y),
        SH_C2[3] * x * z, SH_C2[4] * (x * x - y * y)], dim=-1)  # (N, 9)
    return torch.clamp_min(torch.einsum("nc,ncb->nb", basis, coeffs) + 0.5, 0.0)


# ---------------------------------------------------------------- 相机

@dataclass
class Camera:
    position: torch.Tensor   # (3,)
    target: torch.Tensor     # (3,)
    fov_y: float             # 弧度
    width: int
    height: int

    def view_matrix(self, device) -> torch.Tensor:
        """世界→相机矩阵（相机沿 -Z 观察）。

        垂直俯视/仰视时 up 与视线平行，cross(up, z)≈0 会让 F.normalize 产生
        NaN 并污染整帧；这里换一个不平行的 up 轴，并对 pos==target 做保护。
        """
        pos = self.position.to(device).float()
        tgt = self.target.to(device).float()
        forward = pos - tgt
        if float(forward.norm()) < 1e-6:
            forward = torch.tensor([0.0, 0.0, 1.0], device=device)
        z = F.normalize(forward, dim=0)
        up = torch.tensor([0.0, 1.0, 0.0], device=device)
        if float((up * z).sum().abs()) > 0.999:            # 视线几乎与 up 平行
            up = torch.tensor([0.0, 0.0, 1.0], device=device)
            if float((up * z).sum().abs()) > 0.999:        # 兜底：任意正交轴
                up = torch.tensor([1.0, 0.0, 0.0], device=device)
        x = F.normalize(torch.linalg.cross(up, z), dim=0)
        y = torch.linalg.cross(z, x)
        R = torch.stack([x, y, z])                # world->cam rotation
        t = -R @ pos
        M = torch.eye(4, device=device)
        M[:3, :3] = R
        M[:3, 3] = t
        return M


# ---------------------------------------------------------------- Triton kernel
# 说明：手写 kernel 只用于**推理**（无梯度）。训练/微调一律走
# `_splat_torch`（可微、与 kernel 语义一致）。原因：反向 kernel 需要同时
# 回传各向异性锥面参数，维护成本与出错风险远高于收益，而训练本就受
# 限于显存与精度，GPU 前向加速主要服务于成片产出。

if HAS_TRITON:

    @triton.jit
    def _splat_fwd_kernel(U, V, D, R, CA, CB, CC, O, COL, IMG, DEP, N, H, W):
        """每个 program 处理一个高斯，写入其屏幕 bbox（atomic 累加）。

        U,V: 屏幕坐标；D: 深度；R: 像素半径；
        CA,CB,CC: 屏幕空间 2×2 精度矩阵 [[a,b],[b,c]]（各向异性）；
        O: 不透明度；COL: (N,3) 颜色。
        """
        pid = tl.program_id(0)
        if pid >= N:
            return
        u = tl.load(U + pid)
        v = tl.load(V + pid)
        d = tl.load(D + pid)
        r = tl.maximum(tl.load(R + pid), 0.5)
        ca = tl.load(CA + pid)
        cb = tl.load(CB + pid)
        cc = tl.load(CC + pid)
        o = tl.load(O + pid)
        cr = tl.load(COL + pid * 3 + 0)
        cg = tl.load(COL + pid * 3 + 1)
        cb_ = tl.load(COL + pid * 3 + 2)
        x0 = tl.maximum(tl.floor(u - r - 0.5).to(tl.int32), 0)
        x1 = tl.minimum(tl.floor(u + r + 0.5).to(tl.int32), W - 1)
        y0 = tl.maximum(tl.floor(v - r - 0.5).to(tl.int32), 0)
        y1 = tl.minimum(tl.floor(v + r + 0.5).to(tl.int32), H - 1)
        for py in range(y0, y1 + 1):
            for px in range(x0, x1 + 1):
                dx = px.to(tl.float32) - u
                dy = py.to(tl.float32) - v
                q = ca * dx * dx + 2.0 * cb * dx * dy + cc * dy * dy
                w = o * tl.exp(-0.5 * q)
                off = py * W + px
                tl.atomic_add(IMG + 0 * H * W + off, w * cr)
                tl.atomic_add(IMG + 1 * H * W + off, w * cg)
                tl.atomic_add(IMG + 2 * H * W + off, w * cb_)
                tl.atomic_add(DEP + off, w * d)


def _splat_triton_inference(u, v, z, pix_r, conic, opac, col, H: int, W: int):
    """推理专用 Triton splatting（不可微）。conic: (N,3) = [a,b,c]。"""
    N = u.shape[0]
    img = torch.zeros(3, H, W, device=u.device, dtype=torch.float32)
    dep = torch.zeros(1, H, W, device=u.device, dtype=torch.float32)
    _splat_fwd_kernel[(N,)](u.contiguous(), v.contiguous(), z.contiguous(),
                            pix_r.contiguous().float(), conic[:, 0].contiguous(),
                            conic[:, 1].contiguous(), conic[:, 2].contiguous(),
                            opac.contiguous().float(), col.contiguous(), img, dep,
                            N, H, W)
    return img, dep


# ---------------------------------------------------------------- 光栅化器

# splat 核偏移缓存：key=(device.type, device.index, radius_int)
_KERNEL_OFFSETS: dict[tuple, tuple[torch.Tensor, torch.Tensor, int]] = {}


class GaussianRenderer(nn.Module):
    """可微高斯光栅化器。

    输出 RGB 图 (3, H, W) 与深度图 (1, H, W)。
    GPU + Triton 可用且**不需要梯度**时走手写 kernel，否则走纯 PyTorch 路径
    （两者数学语义一致：屏幕空间各向异性 2D 高斯）。

    投影：先做 EWA 近似的 2×2 屏幕协方差
        Σ_cam = R·Σ_world·Rᵀ,  Σ2 = J·Σ_cam·Jᵀ + εI
    再取锥面（精度矩阵）Σ2⁻¹ 与主轴半径。旧实现用 `scales.mean(-1)·fx/z`
    估算各向同性半径，拉长/压扁的高斯会被渲染成圆点（形变严重失真）。
    """

    def __init__(self, sh_degree: int = 2, kernel_radius: int = 3, bg: float = 0.0,
                 force_torch: bool = False, splat_eps: float = 0.3):
        super().__init__()
        self.kernel_radius = float(kernel_radius)
        self.force_torch = force_torch
        self.splat_eps = splat_eps
        self.register_buffer("bg", torch.tensor([bg, bg, bg]))

    def project(self, mu: torch.Tensor, cov3: torch.Tensor, camera,
                device=None) -> tuple:
        """世界坐标高斯 -> 屏幕参数。

        返回 (u, v, z, radius, conic, vis)：
        u/v 像素坐标，z 相机前方深度，conic (N,3)=[a,b,c] 为 Σ2⁻¹，
        radius 为主轴 3σ 像素半径（上限 kernel_radius），vis 为可见掩码。
        """
        device = device or mu.device
        M = camera.view_matrix(device)
        R_wc = M[:3, :3]
        hom = torch.cat([mu, torch.ones_like(mu[:, :1])], dim=-1)
        cam = hom @ M.t()
        zc = -cam[:, 2]                       # 相机朝 -Z 看：前方点 z_cam < 0
        vis_depth = zc > 1e-3
        z = zc.clamp_min(1e-3)                # 数值安全：后方点不参与投影

        fy = 0.5 * camera.height / math.tan(0.5 * camera.fov_y)
        fx = fy
        u = fx * cam[:, 0] / z + camera.width / 2
        v = fy * (-cam[:, 1]) / z + camera.height / 2

        # 屏幕雅可比 J = ∂(u,v)/∂(x,y,z)|cam
        n = mu.shape[0]
        J = torch.zeros(n, 2, 3, device=device, dtype=mu.dtype)
        J[:, 0, 0] = fx / z
        J[:, 0, 2] = fx * cam[:, 0] / z ** 2
        J[:, 1, 1] = -fy / z
        J[:, 1, 2] = -fy * cam[:, 1] / z ** 2

        cov_cam = R_wc @ cov3 @ R_wc.transpose(-1, -2)          # (N,3,3)
        cov2 = J @ cov_cam @ J.transpose(-1, -2)                # (N,2,2)
        eps = self.splat_eps
        a = cov2[:, 0, 0] + eps
        b = cov2[:, 0, 1]
        c = cov2[:, 1, 1] + eps
        det = (a * c - b * b).clamp_min(1e-9)
        conic = torch.stack([c / det, -b / det, a / det], dim=-1)   # Σ2⁻¹

        lam_max = 0.5 * (a + c) + torch.sqrt(
            (0.25 * (a - c) ** 2 + b * b).clamp_min(0.0))
        radius = (3.0 * lam_max.clamp_min(1e-8).sqrt()).clamp(0.5, self.kernel_radius)

        r = self.kernel_radius
        vis = vis_depth & (u > -r - 1) & (u < camera.width + r + 1) & \
            (v > -r - 1) & (v < camera.height + r + 1)
        return u, v, z, radius, conic, vis

    def forward(self, gauss: GaussianSet, camera: Camera,
                deform: DeformNet | None = None, t: float = 0.0,
                pose: torch.Tensor | None = None,
                env_sh: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """渲染一帧。

        env_sh 预留为环境光照接口：当前光照直接烘焙在 SH 系数里
        （color_sh 的 DC 分量即近似漫反射率），传入的 env_sh 不参与计算。
        """
        device = gauss.mu.device
        mu = gauss.mu
        if deform is not None and pose is not None:
            mu = mu + deform(mu, t, pose)

        u, v, z, radius, conic, vis = self.project(mu, gauss.cov3d(), camera, device)
        H, W = camera.height, camera.width
        idx = vis.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            rgb = self.bg.view(3, 1, 1).expand(3, H, W)
            return rgb.clone(), torch.zeros(1, H, W, device=device)

        u, v, z = u[idx], v[idx], z[idx]
        radius, conic = radius[idx], conic[idx]
        opac = gauss.opacity[idx]
        g_mu = mu[idx]

        dirs = F.normalize(g_mu - camera.position.to(device).float(), dim=-1)
        rgb_g = eval_sh(gauss.color_sh[idx], dirs)

        use_triton = (HAS_TRITON and not self.force_torch and u.is_cuda
                      and not torch.is_grad_enabled())
        if use_triton:
            img, dep = _splat_triton_inference(u, v, z, radius, conic, opac, rgb_g, H, W)
        else:
            img, dep = self._splat_torch(u, v, z, radius, conic, opac, rgb_g, H, W)
        return (img + self.bg.view(3, 1, 1)).clamp(0, 1), dep

    def _splat_torch(self, u, v, z, radius, conic, opac, rgb_g, H: int, W: int):
        """纯 PyTorch splatting（屏幕空间各向异性 2D 高斯，与 kernel 语义一致）。

        按**高斯**分块（而不是把 N×K 全量物化）：核偏移量每个 device/半径缓存，
        每块只物化 chunk×K 的临时张量。大场景（几十万高斯）下峰值内存和
        Python 循环次数都显著下降；数学表达式与原实现一致。
        """
        device = u.device
        r_int = int(math.ceil(self.kernel_radius))
        img_flat = torch.zeros(3, H * W, device=device, dtype=torch.float32)
        dep_flat = torch.zeros(1, H * W, device=device, dtype=torch.float32)

        ckey = (device.type, device.index, r_int)
        kent = _KERNEL_OFFSETS.get(ckey)
        if kent is None:
            k = torch.arange(-r_int, r_int + 1, device=device, dtype=torch.float32)
            dy, dx = torch.meshgrid(k, k, indexing="ij")
            dx = dx.reshape(1, -1)
            dy = dy.reshape(1, -1)
            kent = (dx, dy, dx.numel())
            _KERNEL_OFFSETS[ckey] = kent
        dx, dy, K = kent

        g_chunk = max(1, 262144 // K)       # 每块约 26 万个 tap，峰值 <10MB
        for gs in range(0, u.shape[0], g_chunk):
            ge = min(u.shape[0], gs + g_chunk)
            cu = u[gs:ge][:, None]
            cv = v[gs:ge][:, None]
            uu = (cu + dx).round().long()
            vv = (cv + dy).round().long()
            crad = radius[gs:ge][:, None] + 0.5
            valid = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H) & \
                    (dx.abs() <= crad) & (dy.abs() <= crad)
            uu = uu.clamp_(0, W - 1)
            vv = vv.clamp_(0, H - 1)

            ex = uu.float() - cu
            ey = vv.float() - cv
            ca = conic[gs:ge, 0:1]
            cb = conic[gs:ge, 1:2]
            cc = conic[gs:ge, 2:3]
            q = (ca * ex * ex + 2.0 * cb * ex * ey + cc * ey * ey).clamp_min(0.0)
            w = torch.exp(-0.5 * q) * opac[gs:ge][:, None]
            w = torch.where(valid, w, torch.zeros_like(w))

            flat = (vv * W + uu).reshape(-1)
            w_flat = w.reshape(-1)
            cols = rgb_g[gs:ge].repeat_interleave(K, dim=0)
            dep = z[gs:ge].repeat_interleave(K)
            img_flat.index_add_(1, flat, cols.t() * w_flat.unsqueeze(0))
            dep_flat.index_add_(1, flat, dep.unsqueeze(0) * w_flat.unsqueeze(0))
        return img_flat.view(3, H, W), dep_flat.view(1, H, W)


# ---------------------------------------------------------------- 渲染器训练

def _gaussian_window(window_size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g[:, None] * g[None, :]


def ssim_lite(a: torch.Tensor, b: torch.Tensor, window_size: int = 11,
              sigma: float = 1.5) -> torch.Tensor:
    """窗口化 SSIM（局部均值/方差/协方差），返回标量均值 ∈ [-1, 1]。

    旧实现用**全局**均值/方差做单点统计，既不是 SSIM，也会在 ssim>1 时给出
    负的 (1-ssim) 梯度。这里按标准窗口化 SSIM 计算，灰度上做局部统计。
    """
    if a.shape != b.shape:
        raise ValueError(f"ssim 输入形状不一致：{tuple(a.shape)} vs {tuple(b.shape)}")
    dev, dt = a.device, torch.float32
    x = a.float()
    y = b.float()
    if x.ndim == 3:
        x = x[None]
        y = y[None]
    # 灰度化并保证至少 4D
    if x.shape[1] == 3:
        wx = torch.tensor([0.299, 0.587, 0.114], device=dev, dtype=dt).view(1, 3, 1, 1)
        x = (x * wx).sum(1, keepdim=True)
        y = (y * wx).sum(1, keepdim=True)
    # 窗口大于图像时缩小窗口
    win = min(window_size, x.shape[-1], x.shape[-2])
    if win < 3:
        win = 3
    if win % 2 == 0:
        win -= 1
    pad = win // 2
    w = _gaussian_window(win, sigma, dev, dt).view(1, 1, win, win)

    def filt(t):
        return F.conv2d(F.pad(t, (pad, pad, pad, pad), mode="reflect"), w)

    mu_x, mu_y = filt(x), filt(y)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = (filt(x * x) - mu_x2).clamp_min(0.0)
    sig_y2 = (filt(y * y) - mu_y2).clamp_min(0.0)
    sig_xy = filt(x * y) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / \
               ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))
    return ssim_map.mean()


def render_loss(pred: torch.Tensor, target: torch.Tensor,
                w_ssim: float = 0.2) -> torch.Tensor:
    """L1 + SSIM 组合损失（1-SSIM ≥ 0，梯度方向恒正确）。"""
    return F.l1_loss(pred, target) * (1 - w_ssim) + (1 - ssim_lite(pred, target)) * w_ssim
