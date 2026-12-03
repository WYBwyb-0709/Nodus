"""simplify.py — 高斯泼溅减面：相邻同色高斯合并为几何面元。

动机：Text2Shape / 图元组合生成的资产常含大量冗余高斯——成片区域里
相邻、颜色几乎一致的粒子在渲染结果上与"一个更大的扁平面元"等价，
却每个都要走完整的光栅化流程。本模块在**资产加载后、渲染前**做一次
无损感知的合并：

1. 体素哈希聚类：按 mu / voxel_size 把高斯分桶，只在同桶内合并
   （避免 O(N²) 全配对）；
2. 同色筛选：桶内按 SH DC 颜色距离再细分（颜色突变处是纹理边界，
   不能合并）；
3. 矩保持合并：一簇高斯合并为一个，位置/颜色按不透明度加权平均，
   协方差 = 加权协方差均值 + 簇内散布（保证合并后覆盖同样的空间，
   渲染结果近似不变）；
4. PCA 压扁成面：对簇内点做 PCA，最小特征向量即局部法向，把合并
   后高斯沿法向压扁 → 得到贴合几何面的 surfel，面内方向扩展。
   这正是"相邻同色点直接形成几何面"。

参考思路：Mini-Splatting / Compact3D 的合并压缩 + surfel 化（见
3DGS 压缩综述 arXiv:2407.09510 的 Compaction 章节）。
"""
from __future__ import annotations

import torch

from render import GaussianSet


@torch.no_grad()
def _matrix_to_quat_batched(R: torch.Tensor) -> torch.Tensor:
    """(K,3,3) -> (K,4) wxyz 四元数，向量化 Shepperd 法（K4）。

    逐矩阵调用 matrix_to_quat 会在每个簇上触发一次 GPU 同步；这里按
    "最大对角元分支"一次性处理所有矩阵。
    """
    K = R.shape[0]
    q = R.new_zeros(K, 4)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    case0 = tr > 0
    case1 = (~case0) & (m00 >= m11) & (m00 >= m22)
    case2 = (~case0) & (~case1) & (m11 >= m22)
    case3 = (~case0) & (~case1) & (~case2)

    if case0.any():
        s = (tr[case0] + 1.0).sqrt() * 2
        q[case0, 0] = 0.25 * s
        q[case0, 1] = (R[case0, 2, 1] - R[case0, 1, 2]) / s
        q[case0, 2] = (R[case0, 0, 2] - R[case0, 2, 0]) / s
        q[case0, 3] = (R[case0, 1, 0] - R[case0, 0, 1]) / s
    if case1.any():
        r = R[case1]
        s = (1.0 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]).sqrt().clamp_min(1e-12) * 2
        q[case1, 0] = (r[:, 2, 1] - r[:, 1, 2]) / s
        q[case1, 1] = 0.25 * s
        q[case1, 2] = (r[:, 0, 1] + r[:, 1, 0]) / s
        q[case1, 3] = (r[:, 0, 2] + r[:, 2, 0]) / s
    if case2.any():
        r = R[case2]
        s = (1.0 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2]).sqrt().clamp_min(1e-12) * 2
        q[case2, 0] = (r[:, 0, 2] - r[:, 2, 0]) / s
        q[case2, 1] = (r[:, 0, 1] + r[:, 1, 0]) / s
        q[case2, 2] = 0.25 * s
        q[case2, 3] = (r[:, 1, 2] + r[:, 2, 1]) / s
    if case3.any():
        r = R[case3]
        s = (1.0 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1]).sqrt().clamp_min(1e-12) * 2
        q[case3, 0] = (r[:, 1, 0] - r[:, 0, 1]) / s
        q[case3, 1] = (r[:, 0, 2] + r[:, 2, 0]) / s
        q[case3, 2] = (r[:, 1, 2] + r[:, 2, 1]) / s
        q[case3, 3] = 0.25 * s
    return torch.nn.functional.normalize(q, dim=-1)


@torch.no_grad()
def merge_gaussians(gauss: GaussianSet, voxel: float = 0.05,
                    color_thresh: float = 0.08,
                    planarize: bool = True,
                    min_cluster: int = 2) -> GaussianSet:
    """合并相邻同色高斯，返回新的（更小的）GaussianSet。

    voxel        : 体素边长（空间邻近阈值）
    color_thresh : SH DC 颜色欧氏距离阈值（小于才认为"同色"）
    planarize    : 是否把合并簇沿 PCA 法向压扁成几何面元
    min_cluster  : 少于此数量的簇不合并（原样保留）
    """
    device = gauss.mu.device
    mu = gauss.mu.detach()
    opac = gauss.opacity.detach()
    dc = gauss.color_sh.detach()[:, 0, :]              # (N,3) DC 颜色
    cov = gauss.cov3d().detach()                        # (N,3,3)

    # ---- 1. 体素分桶
    keys = (mu / voxel).floor().long()
    # 把 (x,y,z) 压成单个整数键（int64，不会溢出到另一个体素）
    kmin = keys.min(dim=0).values
    keys = keys - kmin
    span = (keys.max(dim=0).values + 1).clamp_min(1)
    flat_key = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]

    order = torch.argsort(flat_key)
    flat_sorted = flat_key[order]
    # 每个体素的段边界
    change = torch.ones_like(flat_sorted, dtype=torch.bool)
    change[1:] = flat_sorted[1:] != flat_sorted[:-1]
    starts = torch.nonzero(change).squeeze(-1)
    ends = torch.cat([starts[1:], torch.tensor([len(order)], device=device)])

    keep_idx: list[torch.Tensor] = []      # 原样保留的高斯
    clusters: list[torch.Tensor] = []      # 待合并簇（成员索引）

    # 只对 >= min_cluster 的桶做 Python 循环；连续的小桶按整段切片保留，
    # 输出顺序与逐桶遍历完全一致（小桶成员在 order 中本就是连续区间）。
    starts_l, ends_l = starts.tolist(), ends.tolist()
    big = [i for i, (s, e) in enumerate(zip(starts_l, ends_l)) if e - s >= min_cluster]
    flush = 0
    for bi in big:
        if bi > flush:
            keep_idx.append(order[starts_l[flush]:ends_l[bi - 1]])
            flush = bi
        members = order[starts_l[bi]:ends_l[bi]]
        # ---- 2. 桶内按颜色贪心细分为同色子簇（D3：种子改为按不透明度降序，
        # 让最"实在"的高斯当种子，簇中心更稳定、不受输入顺序影响）
        order_c = torch.argsort(opac[members], descending=True)
        members = members[order_c]
        cols = dc[members]
        assigned = torch.zeros(len(members), dtype=torch.bool, device=device)
        for i in range(len(members)):
            if assigned[i]:
                continue
            dist = (cols - cols[i]).norm(dim=-1)
            same = (dist < color_thresh) & (~assigned)
            if int(same.sum()) < min_cluster:
                assigned[i] = True
                keep_idx.append(members[i:i + 1])
                continue
            sub = members[same]
            assigned |= same
            clusters.append(sub)
        flush = bi + 1
    if flush < len(starts_l):
        keep_idx.append(order[starts_l[flush]:len(order)])

    n_merged = len(clusters)
    if n_merged == 0:
        return gauss

    keep = torch.cat(keep_idx) if keep_idx else torch.empty(
        0, dtype=torch.long, device=device)
    n_keep = len(keep)
    out = GaussianSet(n_keep + n_merged).to(device)

    # ---- 原样保留部分直接拷贝
    if n_keep:
        out.mu.data[:n_keep] = mu[keep]
        out.log_scale.data[:n_keep] = gauss.log_scale.detach()[keep]
        out.quat.data[:n_keep] = gauss.quat.detach()[keep]
        out.color_sh.data[:n_keep] = gauss.color_sh.detach()[keep]
        out.logit_opacity.data[:n_keep] = gauss.logit_opacity.detach()[keep]
        out.bone_idx[:n_keep] = gauss.bone_idx[keep]

    # ---- 3&4. 簇级矩保持合并 + PCA 面元化（K4：整批向量化，避免每簇同步）
    all_idx = torch.cat(clusters)                                  # (M,)
    counts = torch.tensor([len(c) for c in clusters], device=device)
    cluster_of = torch.repeat_interleave(
        torch.arange(n_merged, device=device), counts)              # (M,) 成员 -> 簇

    w = opac[all_idx].clamp_min(1e-6)
    w_sum = torch.zeros(n_merged, device=device).index_add_(0, cluster_of, w)
    w = w / w_sum[cluster_of].clamp_min(1e-12)
    pts = mu[all_idx]
    mean = torch.zeros(n_merged, 3, device=device).index_add_(
        0, cluster_of, pts * w[:, None])
    dc_mean = torch.zeros(n_merged, 3, device=device).index_add_(
        0, cluster_of, dc[all_idx] * w[:, None])
    d = pts - mean[cluster_of]
    scatter = torch.zeros(n_merged, 3, 3, device=device).index_add_(
        0, cluster_of, (d[:, :, None] * d[:, None, :]) * w[:, None, None])
    cov_m = torch.zeros(n_merged, 3, 3, device=device).index_add_(
        0, cluster_of, cov[all_idx] * w[:, None, None]) + scatter
    # 合并不透明度：1 - Π(1-o)（任一命中即命中）
    log1m = torch.log1p(-opac[all_idx].clamp(0, 1 - 1e-6))
    log_prod = torch.zeros(n_merged, device=device).index_add_(0, cluster_of, log1m)
    op_m = (-log_prod.expm1()).clamp(1e-4, 1 - 1e-4)
    # 高阶 SH 取加权平均（保持视角相关颜色的大致方向性）
    if gauss.color_sh.shape[1] > 1:
        sh_hi = torch.zeros(n_merged, gauss.color_sh.shape[1] - 1, 3, device=device)
        sh_hi = sh_hi.index_add_(
            0, cluster_of,
            gauss.color_sh.detach()[all_idx, 1:] * w[:, None, None])
    # 合并簇的骨骼归属：众数（角色资产合并时保持蒙皮一致）
    bones = gauss.bone_idx[all_idx]
    if bool((bones == bones[0]).all()):
        # 静态场景（bone=-1）与单骨骼资产：众数就是该值，跳过逐成员 Python 循环
        bone_mode = bones[:1].expand(n_merged)
    else:
        b_list = bones.tolist()
        c_list = cluster_of.tolist()
        counts_by_cluster: dict[int, dict[int, int]] = {}
        for b, ci in zip(b_list, c_list):
            d_ = counts_by_cluster.setdefault(ci, {})
            d_[b] = d_.get(b, 0) + 1
        bone_mode = torch.tensor(
            [max(counts_by_cluster[j].items(), key=lambda kv: kv[1])[0]
             for j in range(n_merged)],
            dtype=bones.dtype, device=device)

    # ---- PCA：最小特征向量 = 面法向；特征值 = 三轴方差
    eye = 1e-9 * torch.eye(3, device=device)
    eigvals, eigvecs = torch.linalg.eigh(cov_m + eye)     # 升序特征值，批量一次
    scales = eigvals.clamp_min(1e-12).sqrt()
    if planarize:
        # 相对压扁：最小轴 ≤ 中间轴的 30% → 贴合几何面的 surfel 面元
        scales[:, 0] = torch.minimum(scales[:, 0], 0.3 * scales[:, 1])
    # eigvecs 的各**列**是特征向量，直接作旋转矩阵（保证行列式 +1）
    R = eigvecs.clone()
    flip = torch.det(R) < 0
    if flip.any():
        R[flip, :, 0] = -R[flip, :, 0]
    quats = _matrix_to_quat_batched(R)

    out.mu.data[n_keep:] = mean
    out.log_scale.data[n_keep:] = scales.log()
    out.quat.data[n_keep:] = quats
    out.color_sh.data[n_keep:, 0] = dc_mean
    if gauss.color_sh.shape[1] > 1:
        out.color_sh.data[n_keep:, 1:] = sh_hi
    out.logit_opacity.data[n_keep:] = torch.log(op_m / (1 - op_m))
    out.bone_idx[n_keep:] = bone_mode

    return out


@torch.no_grad()
def prune_gaussians(gauss: GaussianSet, opacity_min: float = 0.01,
                    scale_max: float = 10.0) -> GaussianSet:
    """剪枝：去掉近透明或巨大无界的高斯（合并前先剪可减少噪声簇）。"""
    keep = (gauss.opacity.detach() > opacity_min) & \
           (gauss.scales.detach().max(dim=-1).values < scale_max)
    idx = torch.nonzero(keep).squeeze(-1)
    if len(idx) == gauss.n:
        return gauss
    out = GaussianSet(len(idx)).to(gauss.mu.device)
    out.mu.data.copy_(gauss.mu.detach()[idx])
    out.log_scale.data.copy_(gauss.log_scale.detach()[idx])
    out.quat.data.copy_(gauss.quat.detach()[idx])
    out.color_sh.data.copy_(gauss.color_sh.detach()[idx])
    out.logit_opacity.data.copy_(gauss.logit_opacity.detach()[idx])
    out.bone_idx.copy_(gauss.bone_idx[idx])
    return out


def compact(gauss: GaussianSet, voxel: float = 0.05,
            color_thresh: float = 0.08, planarize: bool = True) -> GaussianSet:
    """资产压缩入口：先剪枝再合并。返回 (新高斯集, 压缩报告)。"""
    n0 = gauss.n
    g = prune_gaussians(gauss)
    n1 = g.n
    g = merge_gaussians(g, voxel=voxel, color_thresh=color_thresh,
                        planarize=planarize)
    report = {
        "before": n0, "pruned": n0 - n1, "merged_out": n1 - g.n,
        "after": g.n,
        "ratio": g.n / max(n0, 1),
    }
    return g, report
