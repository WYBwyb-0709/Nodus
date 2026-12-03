"""tools/microbench.py — 优化项的进程内微基准 + 数值等价基线。

用法（必须在改动代码**之前**先跑 --save，生成参考输出）::

    .venv\\Scripts\\python.exe tools\\microbench.py --save %TEMP%\\nodus_ref.npz
    # 改完代码后
    .venv\\Scripts\\python.exe tools\\microbench.py --ref %TEMP%\\nodus_ref.npz

约定：所有输入由固定种子构造；每项 warmup 后重复 N 次取中位数，
报告的是**单次调用**耗时（非整片/整阶段墙钟）。--ref 模式下逐项做
allclose（rtol=1e-5, atol=1e-6，整数/索引要求完全一致），并打印
与参考实现的耗时对比。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np                                     # noqa: E402
import torch                                           # noqa: E402

torch.set_num_threads(2)


def median_ms(fn, n: int, warm: int = 1) -> float:
    for _ in range(warm):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000.0


def pair_ms(fa, fb, n: int, warm: int = 1) -> tuple[float, float]:
    """新旧实现交替计时：本机负载随时间漂移可达数倍，交替可抵消漂移。"""
    for _ in range(warm):
        fa()
        fb()
    ta: list[float] = []
    tb: list[float] = []
    for _ in range(n):
        t0 = time.perf_counter()
        fa()
        ta.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        fb()
        tb.append(time.perf_counter() - t0)
    return statistics.median(ta) * 1000.0, statistics.median(tb) * 1000.0


def _arr(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def compare(ref: dict, out: dict) -> list[str]:
    bad = []
    for k, v in ref.items():
        if k not in out:
            bad.append(f"{k}: 缺失")
            continue
        a, b = np.asarray(v), np.asarray(out[k])
        if a.shape != b.shape:
            bad.append(f"{k}: shape {a.shape} != {b.shape}")
            continue
        if np.issubdtype(a.dtype, np.integer):
            if not np.array_equal(a, b):
                n = int((a != b).sum())
                bad.append(f"{k}: 整数不一致 {n} 项")
        else:
            if not np.allclose(a, b, rtol=1e-5, atol=1e-6):
                d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                bad.append(f"{k}: max|Δ|={d:.3g}")
    return bad


# ---------------------------------------------------------------- 各阶段

def bench_cov(ref: dict | None) -> dict:
    from render import GaussianSet
    torch.manual_seed(11)
    g = GaussianSet(4096)
    out = {}
    with torch.no_grad():
        cov = g.cov3d()
        out["cov"] = _arr(cov)
    # 等价参考：R S Sᵀ Rᵀ 独立重算
    from render import quat_to_matrix
    with torch.no_grad():
        R = quat_to_matrix(g.quat)
        S = torch.diag_embed(g.scales)
        ref_cov = R @ S @ S.transpose(-1, -2) @ R.transpose(-1, -2)
        out["cov_ref"] = _arr(ref_cov)
        # 原地改 quat：缓存必须失效
        g.quat.data.normal_()
        cash = g.cov3d()
        R = quat_to_matrix(g.quat)
        S = torch.diag_embed(g.scales)
        out["cov_after_mutate"] = _arr(cash)
        out["cov_after_mutate_ref"] = _arr(R @ S @ S.transpose(-1, -2) @ R.transpose(-1, -2))
        # 重新赋 .data（换存储）也必须失效
        g.quat.data = torch.randn(4096, 4)
        cash = g.cov3d()
        R = quat_to_matrix(g.quat)
        S = torch.diag_embed(g.scales)
        out["cov_after_reassign"] = _arr(cash)
        out["cov_after_reassign_ref"] = _arr(R @ S @ S.transpose(-1, -2) @ R.transpose(-1, -2))
        # 训练路径（有梯度）不能被缓存冻结
        g2 = GaussianSet(64)
        with torch.enable_grad():
            c = g2.cov3d().sum()
            c.backward()
        out["cov_grad_ok"] = np.array([float(g2.quat.grad is not None)])
        # 计时：同一集合重复 cov3d（渲染多帧的真实形态）
        if ref:
            t_cov, t_cov_old = pair_ms(lambda: g.cov3d(), lambda: _legacy_cov(g), 300)
        else:
            t_cov, t_cov_old = median_ms(lambda: g.cov3d(), 300), None
        # 单帧渲染（4096 高斯 @160×96）作为次要参考
        from camera import Camera
        from render import GaussianRenderer
        cam = Camera(torch.tensor([0.0, 0.3, 5.0]), torch.tensor([0.0, 0.0, 0.0]), 1.0, 160, 96)
        rend = GaussianRenderer(kernel_radius=2)

        def _frame():
            with torch.no_grad():
                rend(g, cam)
        t_frame = median_ms(_frame, 20)
    tim = {"cov3d_ms": round(t_cov, 4), "frame4096_ms": round(t_frame, 3)}
    if t_cov_old is not None:
        tim["cov3d_legacy_ms"] = round(t_cov_old, 4)
    out["_timing"] = tim
    return out


def bench_attention(ref: dict | None) -> dict:
    """时间注意力：显式 matmul（候选）vs nn.MultiheadAttention(SDPA，现状）。

    等价性在**多种 head_dim 与序列长度**下检查（不只单点特化）；计时用
    生产形状（每块 4096 个空间位置、T=window=8、C=64/128）交替 A/B。
    结论：本机 torch 2.14.1+cpu 上显式 matmul 全面慢于 SDPA，**未替换**。
    """
    import torch.nn as nn

    torch.manual_seed(71)
    cases = [
        # tag, ch, n_head, seq(T), n_pos(N)
        ("d1", 64, 64, 8, 1024),
        ("d2", 64, 32, 8, 1024),
        ("d4", 64, 16, 8, 1024),
        ("d8", 64, 8, 8, 1024),
        ("d16", 64, 4, 8, 1024),
        ("prod64", 64, 4, 8, 4096),
        ("prod128", 128, 4, 8, 4096),
        ("seq64", 64, 4, 64, 512),
        ("seq256", 64, 4, 256, 32),
        ("seq512", 64, 4, 512, 8),
    ]
    tim: dict = {}
    worst = 0.0
    for tag, ch, nh, seq, npos in cases:
        mha = nn.MultiheadAttention(ch, nh, batch_first=True).eval()
        x = torch.randn(npos, seq, ch)
        with torch.no_grad():
            y_ref = mha(x, x, x, need_weights=False)[0]
            y_new = _mha_explicit(mha, x)
        dmax = float((y_ref - y_new).abs().max())
        worst = max(worst, dmax)
        if not torch.allclose(y_new, y_ref, rtol=1e-4, atol=1e-5):
            raise RuntimeError(f"时间注意力数值不等价（{tag}）：max|Δ|={dmax:.3g}")
        tim[f"attn_{tag}_maxdiff"] = dmax

        def one(mha=mha, x=x):
            with torch.no_grad():
                _mha_explicit(mha, x)

        def old(mha=mha, x=x):
            with torch.no_grad():
                mha(x, x, x, need_weights=False)
        n = 30 if npos >= 4096 else 60
        t_new, t_old = pair_ms(one, old, n)
        tim[f"attn_{tag}_ms"] = round(t_new, 3)
        tim[f"attn_{tag}_sdpa_ms"] = round(t_old, 3)

    # 整条时间注意力（含分块 + 残差 + LayerNorm）：生产形状下逐元素对比
    from enhance import SpaceTimeBlock
    torch.manual_seed(72)
    blk = SpaceTimeBlock(64, 256).eval()
    h = torch.randn(1, 8, 64, 64, 64)
    with torch.no_grad():
        y_cur = blk._time_attention(h)
        y_alt = _time_attention_explicit(blk, h)
    tim["attn_block_maxdiff"] = float((y_cur - y_alt).abs().max())
    if not torch.allclose(y_cur, y_alt, rtol=1e-4, atol=1e-5):
        raise RuntimeError(f"时间注意力整块不等价：{tim['attn_block_maxdiff']:.3g}")
    t_cur, t_alt = pair_ms(lambda: blk._time_attention(h),
                            lambda: _time_attention_explicit(blk, h), 20)
    tim["attn_block_current_ms"] = round(t_cur, 3)
    tim["attn_block_explicit_ms"] = round(t_alt, 3)
    tim["attn_worst_maxdiff"] = worst
    return {"_timing": tim}


def _mha_explicit(mha, x):
    """候选实现：绕开 MHA 封装/SDPA 的显式自注意力（仅用于 A/B 对照）。"""
    import torch.nn.functional as F
    qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    n, t, c = q.shape
    h = mha.num_heads
    d = c // h
    q = q.reshape(n, t, h, d).transpose(1, 2)
    k = k.reshape(n, t, h, d).transpose(1, 2)
    v = v.reshape(n, t, h, d).transpose(1, 2)
    attn = torch.softmax((q @ k.transpose(-1, -2)) * (d ** -0.5), dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(n, t, c)
    return F.linear(out, mha.out_proj.weight, mha.out_proj.bias)


def _time_attention_explicit(block, h):
    """候选实现副本：逐块走显式 matmul（仅用于 A/B 对照）。"""
    B, T, C, H, W = h.shape
    S = H * W
    ht = h.permute(0, 3, 4, 1, 2).reshape(B * S, T, C)
    out = torch.empty_like(ht)
    step = max(1, block.attn_max_positions // max(B, 1))
    for s0 in range(0, B * S, step):
        blk = ht[s0:s0 + step]
        out[s0:s0 + step] = blk + _mha_explicit(block.t_attn, blk)
    return block.t_norm(out).reshape(B, H, W, T, C)


def bench_lut(ref: dict | None) -> dict:
    """LUTNet 空间降采样：sample_size=0 与旧实现等价；>0 与“先降采样再旧 forward”等价。"""
    from enhance import LUTNet

    def legacy(m, x):
        h = m.net(x.transpose(1, 2)).flatten(1)
        return m.head(h).reshape(-1, m.lut_size ** 3, 3)

    torch.manual_seed(73)
    tim: dict = {}
    m0 = LUTNet(9).eval()
    x0 = torch.rand(1, 5, 3, 48, 64)
    with torch.no_grad():
        y0, ref0 = m0(x0), legacy(m0, x0)
    d0 = float((y0 - ref0).abs().max())
    if not torch.allclose(y0, ref0, rtol=1e-6, atol=1e-7):
        raise RuntimeError(f"LUT sample_size=0 不等价：max|Δ|={d0:.3g}")
    tim["lut_s0_maxdiff"] = d0
    tim["lut_s0_ms"] = round(median_ms(lambda: m0(x0), 30), 3)

    m1 = LUTNet(9, in_max=0.5, sample_size=64).eval()
    x1 = torch.rand(1, 5, 3, 96, 128) * 1.4
    with torch.no_grad():
        y1 = m1(x1)
        resized = m1._resize_input(x1)
        ref1 = legacy(m1, resized.clamp(max=0.5))
    d1 = float((y1 - ref1).abs().max())
    if not torch.allclose(y1, ref1, rtol=1e-6, atol=1e-7):
        raise RuntimeError(f"LUT sample_size>0 不等价：max|Δ|={d1:.3g}")
    tim["lut_downsample_maxdiff"] = d1
    tim["lut_downsample_shape"] = list(resized.shape[-2:])

    # 同一空间内容：不降采样（192x256）vs 降采样到长边 128
    x_full = torch.rand(1, 5, 3, 192, 256)
    m_full = LUTNet(9).eval()
    m_samp = LUTNet(9, sample_size=128).eval()
    t_full = median_ms(lambda: m_full(x_full), 20)
    t_samp = median_ms(lambda: m_samp(x_full), 20)
    tim["lut_full_ms"] = round(t_full, 3)
    tim["lut_sample128_ms"] = round(t_samp, 3)
    return {"_timing": tim}


def bench_time_emb(ref: dict | None) -> dict:
    from shape import SinusoidalTimeEmb
    m = SinusoidalTimeEmb(128)
    ts = torch.tensor([0.0, 0.13, 0.5, 0.87, 1.0])
    scalar = torch.tensor(0.25)
    out = {"emb": _arr(m(ts)), "emb_scalar": _arr(m(scalar))}
    if ref:
        t_new, t_old = pair_ms(lambda: m(ts), lambda: _legacy_time(m, ts), 500)
        tim = {"emb_ms": round(t_new, 5), "emb_legacy_ms": round(t_old, 5)}
    else:
        tim = {"emb_ms": round(median_ms(lambda: m(ts), 500), 5)}
    out["_timing"] = tim
    return out


def bench_camera(ref: dict | None) -> dict:
    from camera import KEYFRAME_DIM, interpolate_camera
    torch.manual_seed(21)
    kf = torch.randn(8, KEYFRAME_DIM)
    kf[:, 0] = kf[:, 0].abs() + 0.05
    kf2 = kf.clone()
    kf2[0, 0] += 0.2                       # 换输入：缓存不能串味
    kf3 = kf.clone()
    kf3[3, 1] += 0.5                       # 原地改（_version 递增）
    out = {}
    for name, k, tt in [("a", kf, 0.37), ("b", kf2, 0.37), ("c", kf3, 0.37),
                        ("end", kf, 1.0), ("start", kf, 0.0)]:
        with torch.no_grad():
            cam = interpolate_camera(k, tt, 96, 64, torch.device("cpu"))
        out[f"cam_{name}_pos"] = _arr(cam.position)
        out[f"cam_{name}_tgt"] = _arr(cam.target)
        out[f"cam_{name}_fov"] = np.array([cam.fov_y], dtype=np.float64)

    def one():
        interpolate_camera(kf, 0.37, 96, 64, torch.device("cpu"))
    if ref:
        t_new, t_old = pair_ms(one, lambda: _legacy_camera(kf, 0.37, 96, 64), 200)
        tim = {"cam_ms": round(t_new, 4), "cam_legacy_ms": round(t_old, 4)}
    else:
        tim = {"cam_ms": round(median_ms(one, 200), 4)}
    out["_timing"] = tim
    return out


def _splat_inputs():
    from camera import Camera
    from render import GaussianSet, GaussianRenderer, eval_sh
    torch.manual_seed(31)
    g = GaussianSet(4096)
    with torch.no_grad():
        g.mu.mul_(0.6)
    cam = Camera(torch.tensor([0.0, 0.3, 5.0]), torch.tensor([0.0, 0.0, 0.0]), 1.0, 160, 96)
    rend = GaussianRenderer(kernel_radius=2)
    with torch.no_grad():
        cov = g.cov3d()
        u, v, z, radius, conic, vis = rend.project(g.mu, cov, cam)
        idx = vis.nonzero(as_tuple=False).squeeze(-1)
        u, v, z, radius, conic = u[idx], v[idx], z[idx], radius[idx], conic[idx]
        opac = g.opacity[idx]
        dirs = torch.nn.functional.normalize(g.mu[idx] - cam.position, dim=-1)
        rgb = eval_sh(g.color_sh[idx], dirs)
    return rend, u, v, z, radius, conic, opac, rgb


def bench_splat(ref: dict | None) -> dict:
    rend, u, v, z, radius, conic, opac, rgb = _splat_inputs()
    with torch.no_grad():
        img, dep = rend._splat_torch(u, v, z, radius, conic, opac, rgb, 96, 160)
    out = {"splat_img": _arr(img), "splat_dep": _arr(dep),
           "splat_n": np.array([u.numel()])}

    def one():
        rend._splat_torch(u, v, z, radius, conic, opac, rgb, 96, 160)
    old = lambda: _legacy_splat(rend, u, v, z, radius, conic, opac, rgb, 96, 160)  # noqa: E731
    if ref:
        t_new, t_old = pair_ms(one, old, 30)
        tim = {"splat_ms": round(t_new, 3), "splat_legacy_ms": round(t_old, 3)}
        # 多分块路径：把输入复制 8 份，确保超过单块上限（262144/K，K=25→10485）
        u8, v8 = u.repeat(8), v.repeat(8)
        z8, r8 = z.repeat(8), radius.repeat(8)
        c8, o8, g8 = conic.repeat(8, 1), opac.repeat(8), rgb.repeat(8, 1)
        with torch.no_grad():
            a_img, a_dep = rend._splat_torch(u8, v8, z8, r8, c8, o8, g8, 96, 160)
            b_img, b_dep = _legacy_splat(rend, u8, v8, z8, r8, c8, o8, g8, 96, 160)
        tim["splat_multichunk_n"] = int(u8.numel())
        tim["splat_multichunk_maxdiff"] = float(
            max((a_img - b_img).abs().max(), (a_dep - b_dep).abs().max()))
    else:
        tim = {"splat_ms": round(median_ms(one, 30), 3)}
    out["_timing"] = tim
    return out


def bench_moe(ref: dict | None) -> dict:
    from moe import MoEFeedForward
    torch.manual_seed(41)
    out = {}
    for tag, d, n in [("sr", 16, 384), ("llm", 64, 128), ("wide", 128, 256)]:
        m = MoEFeedForward(d, 64, n_experts=8, top_k=2, d_style=64)
        x = torch.randn(n, d)
        with torch.no_grad():
            y, aux = m(x, style=torch.tensor([1]))
            out[f"moe_{tag}_y"] = _arr(y)
            out[f"moe_{tag}_aux"] = _arr(aux)
            y0, aux0 = m(x, style=None)
            out[f"moe_{tag}_none_y"] = _arr(y0)
            out[f"moe_{tag}_none_aux"] = _arr(aux0)

        def one(m=m, x=x):
            with torch.no_grad():
                m(x, style=torch.tensor([1]))

        def old(m=m, x=x):
            _legacy_moe(m, x, torch.tensor([1]))
        tim = out.setdefault("_timing", {})
        if ref:
            t_new, t_old = pair_ms(one, old, 50)
            tim[f"moe_{tag}_ms"] = round(t_new, 3)
            tim[f"moe_{tag}_legacy_ms"] = round(t_old, 3)
        else:
            tim[f"moe_{tag}_ms"] = round(median_ms(one, 50), 3)
    # 梯度：训练时专家合批不能断梯度
    m = MoEFeedForward(16, 64, n_experts=8, top_k=2, d_style=64)
    x = torch.randn(64, 16, requires_grad=True)
    y, aux = m(x, style=torch.tensor([1]))
    (y.sum() + aux).backward()
    out["moe_grad_ok"] = np.array([float(x.grad is not None)])
    return out


def bench_stl(ref: dict | None) -> dict:
    from gen import GenerationPipeline
    from shape import write_stl
    tmp = tempfile.mkdtemp(prefix="nodus_mb_")
    rng = np.random.default_rng(5)
    n_tri = 1248
    v = rng.random((n_tri * 3, 3)).astype(np.float32)
    f = np.arange(n_tri * 3, dtype=np.int64).reshape(-1, 3)
    p = Path(tmp) / "s.stl"
    write_stl(v, f, p)
    np.random.seed(7)
    pts = GenerationPipeline._sample_stl_points(p, 5000)

    def one():
        np.random.seed(7)
        GenerationPipeline._sample_stl_points(p, 5000)

    def old():
        np.random.seed(7)
        return _legacy_stl(p, 5000)
    if ref:
        t_new, t_old = pair_ms(one, old, 20)
        np.random.seed(7)
        legacy_pts = _legacy_stl(p, 5000)
        tim = {"stl_ms": round(t_new, 3), "stl_legacy_ms": round(t_old, 3),
               "stl_legacy_maxdiff": float(
                   (pts.double() - legacy_pts.double()).abs().max())}
    else:
        tim = {"stl_ms": round(median_ms(one, 20), 3)}
    return {"stl_pts": _arr(pts), "_timing": tim}


def bench_compact(ref: dict | None) -> dict:
    from render import GaussianSet
    from simplify import compact
    torch.manual_seed(51)
    g = GaussianSet(5000)
    with torch.no_grad():
        g.mu.mul_(0.6)
    out_g, report = compact(g, voxel=0.05, color_thresh=0.08, planarize=True)
    keys = ["mu", "log_scale", "quat", "color_sh", "logit_opacity", "bone_idx"]
    out = {f"cmp_{k}": _arr(getattr(out_g, k)) for k in keys}
    out["cmp_n"] = np.array([out_g.n])
    out["cmp_report"] = np.array([report["before"], report["pruned"],
                                  report["merged_out"], report["after"]])

    def one():
        return compact(g, voxel=0.05, color_thresh=0.08, planarize=True)
    if not ref:
        out["_timing"] = {"compact_ms": round(median_ms(one, 3), 3)}
        return out

    # 新旧交替执行，抵消机器负载随时间的漂移（本机负载波动可达数倍）
    legacy = _legacy_compact(g)
    dmax = 0.0
    for k in keys:
        a = getattr(out_g, k).detach().double()
        b = getattr(legacy, k).detach().double()
        if a.shape != b.shape:
            dmax = float("inf")
            break
        dmax = max(dmax, float((a - b).abs().max()))
    t_new, t_old = [], []
    for _ in range(4):
        t0 = time.perf_counter()
        one()
        t_new.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        _legacy_compact(g)
        t_old.append(time.perf_counter() - t0)
    from simplify import merge_gaussians, prune_gaussians
    gp = prune_gaussians(g)
    nb, nbig = _bucket_stats(gp)
    # 参数变化路径：min_cluster=4 时“小桶整段保留”的 flush 逻辑也必须与旧版一致
    a4 = merge_gaussians(gp, voxel=0.05, color_thresh=0.08, min_cluster=4)
    b4 = _legacy_merge(gp, voxel=0.05, color_thresh=0.08, min_cluster=4)
    d4 = 0.0
    for k in keys:
        x = getattr(a4, k).detach().double()
        y = getattr(b4, k).detach().double()
        if x.shape != y.shape:
            d4 = float("inf")
            break
        d4 = max(d4, float((x - y).abs().max()))
    out["_timing"] = {
        "compact_mc4_maxdiff": d4,
        "compact_mc4_n": a4.n,
        "compact_ms": round(statistics.median(t_new[1:]) * 1000, 3),
        "compact_legacy_ms": round(statistics.median(t_old[1:]) * 1000, 3),
        "compact_buckets": nb,
        "compact_big_buckets": nbig,
        "compact_legacy_maxdiff": dmax,
        "compact_n_new": out_g.n,
        "compact_n_legacy": legacy.n,
    }
    return out


# ---------------------------------------------------- 进程内 A/B：旧实现副本
# 只用于计时对照（不参与生产逻辑）；--ref 模式会在同一进程里同时测新旧。

def _legacy_cov(g):
    from render import quat_to_matrix
    R = quat_to_matrix(g.quat)
    S = torch.diag_embed(g.scales)
    return R @ S @ S.transpose(-1, -2) @ R.transpose(-1, -2)


def _legacy_time(m, ts):
    import math
    t = ts.float().reshape(-1)
    half = m.dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
    args = t[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


def _legacy_camera(kf, t, W, H):
    from camera import _hermite, _keyframe_times
    from render import Camera
    with torch.no_grad():
        times = _keyframe_times(kf)
        seg = int(torch.searchsorted(
            times, torch.tensor(t, dtype=times.dtype)).clamp(0, kf.shape[0] - 2))
        t0, t1 = float(times[seg]), float(times[seg + 1])
        d_cur = max(t1 - t0, 1e-6)
        t_prev = float(times[seg - 1]) if seg > 0 else t0 - d_cur
        i0, i3 = max(0, seg - 1), min(kf.shape[0] - 1, seg + 2)
        d_prev = max(t0 - t_prev, 1e-6)
        d_next = max(float(times[i3]) - t1, 1e-6) if i3 > seg + 1 else d_cur
        s = torch.tensor(min(max((t - t0) / d_cur, 0.0), 1.0), dtype=kf.dtype)
    pos = _hermite(kf[i0, 1:4], kf[seg, 1:4], kf[seg + 1, 1:4], kf[i3, 1:4],
                   s, d_prev, d_cur, d_next)
    tgt = _hermite(kf[i0, 4:7], kf[seg, 4:7], kf[seg + 1, 4:7], kf[i3, 4:7],
                   s, d_prev, d_cur, d_next)
    fov = _hermite(kf[i0, 7:8], kf[seg, 7:8], kf[seg + 1, 7:8], kf[i3, 7:8],
                   s, d_prev, d_cur, d_next)
    return Camera(pos, tgt, float(fov.detach().clamp(0.2, 2.2)), W, H)


def _legacy_splat(rend, u, v, z, radius, conic, opac, rgb_g, H, W):
    import math
    device = u.device
    r_int = int(math.ceil(rend.kernel_radius))
    img_flat = torch.zeros(3, H * W, device=device, dtype=torch.float32)
    dep_flat = torch.zeros(1, H * W, device=device, dtype=torch.float32)
    k = torch.arange(-r_int, r_int + 1, device=device, dtype=torch.float32)
    dy, dx = torch.meshgrid(k, k, indexing="ij")
    K = dy.numel()
    dx, dy = dx.reshape(1, K), dy.reshape(1, K)
    uu = (u[:, None] + dx).round().long()
    vv = (v[:, None] + dy).round().long()
    valid = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H) & \
            (dx.abs() <= radius[:, None] + 0.5) & (dy.abs() <= radius[:, None] + 0.5)
    uu, vv = uu.clamp(0, W - 1), vv.clamp(0, H - 1)
    ex, ey = uu.float() - u[:, None], vv.float() - v[:, None]
    ca, cb, cc = conic[:, 0:1], conic[:, 1:2], conic[:, 2:3]
    q = (ca * ex * ex + 2.0 * cb * ex * ey + cc * ey * ey).clamp_min(0.0)
    w = torch.where(valid, torch.exp(-0.5 * q) * opac[:, None], torch.zeros_like(q))
    flat = (vv * W + uu).reshape(-1)
    w_flat = w.reshape(-1)
    cols = rgb_g.repeat_interleave(K, dim=0)
    dep = z.repeat_interleave(K)
    for s in range(0, flat.numel(), 4096):
        fl = flat[s:s + 4096]
        wl = w_flat[s:s + 4096].unsqueeze(0)
        img_flat = img_flat.index_add(1, fl, cols[s:s + 4096].t() * wl)
        dep_flat = dep_flat.index_add(1, fl, dep[s:s + 4096].unsqueeze(0) * wl)
    return img_flat.view(3, H, W), dep_flat.view(1, H, W)


def _legacy_moe(m, x, style):
    from torch.nn import functional as F
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    N = flat.shape[0]
    if m.d_style > 0:
        st = style.reshape(-1).long()
        e = m.style_emb(st)
        s = e.expand(N, -1) if e.shape[0] == 1 else e
        router_in = torch.cat([flat, s], dim=-1)
    else:
        router_in = flat
    logits = m.router(router_in)
    probs = F.softmax(logits, dim=-1)
    top_w, top_i = torch.topk(probs, m.top_k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    out = torch.zeros_like(flat)
    for k in range(m.top_k):
        idx = top_i[:, k]
        w = top_w[:, k:k + 1]
        for e, expert in enumerate(m.experts):
            mask = idx == e
            if mask.any():
                out[mask] += w[mask] * expert(flat[mask])
    return out.reshape(*shape)


def _legacy_stl(path, n):
    import struct
    with open(path, "rb") as fp:
        fp.seek(80)
        (count,) = struct.unpack("<I", fp.read(4))
        if count <= 0 or n <= 0:
            return torch.zeros((max(0, int(n)), 3), dtype=torch.float32)
        tris = np.zeros((count, 3, 3), dtype=np.float32)
        for i in range(count):
            fp.read(12)
            tris[i] = np.frombuffer(fp.read(36), dtype=np.float32).reshape(3, 3)
            fp.read(2)
    areas = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0],
                                    tris[:, 2] - tris[:, 0]), axis=1) / 2
    probs = areas / max(areas.sum(), 1e-12)
    idx = np.random.choice(count, size=min(n, count * 4), p=probs, replace=True)[:n]
    r = np.random.rand(len(idx), 2).astype(np.float32)
    u = np.sqrt(r[:, 0])
    w0 = (1.0 - u)[:, None]
    w1 = (u * (1.0 - r[:, 1]))[:, None]
    w2 = (u * r[:, 1])[:, None]
    pts = w0 * tris[idx, 0] + w1 * tris[idx, 1] + w2 * tris[idx, 2]
    if len(pts) < n:
        pts = np.concatenate([pts, np.tile(pts, (n // len(pts) + 1, 1))[:n - len(pts)]])
    return torch.from_numpy(pts[:n].astype(np.float32))


@torch.no_grad()
def _legacy_merge(gauss, voxel=0.05, color_thresh=0.08, planarize=True,
                  min_cluster=2):
    """旧版 merge_gaussians：逐桶 Python 循环 + 骨骼众数逐成员循环。

    仅用于同进程 A/B 计时；数学语义必须与 simplify.merge_gaussians 一致。
    """
    from render import GaussianSet
    from simplify import _matrix_to_quat_batched

    device = gauss.mu.device
    mu = gauss.mu.detach()
    opac = gauss.opacity.detach()
    dc = gauss.color_sh.detach()[:, 0, :]
    cov = gauss.cov3d().detach()

    keys = (mu / voxel).floor().long()
    kmin = keys.min(dim=0).values
    keys = keys - kmin
    span = (keys.max(dim=0).values + 1).clamp_min(1)
    flat_key = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
    order = torch.argsort(flat_key)
    flat_sorted = flat_key[order]
    change = torch.ones_like(flat_sorted, dtype=torch.bool)
    change[1:] = flat_sorted[1:] != flat_sorted[:-1]
    starts = torch.nonzero(change).squeeze(-1)
    ends = torch.cat([starts[1:], torch.tensor([len(order)], device=device)])

    keep_idx: list[torch.Tensor] = []
    clusters: list[torch.Tensor] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        if e - s < min_cluster:
            keep_idx.append(order[s:e])
            continue
        members = order[s:e]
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

    n_merged = len(clusters)
    if n_merged == 0:
        return gauss
    keep = torch.cat(keep_idx) if keep_idx else torch.empty(
        0, dtype=torch.long, device=device)
    n_keep = len(keep)
    out = GaussianSet(n_keep + n_merged).to(device)
    if n_keep:
        out.mu.data[:n_keep] = mu[keep]
        out.log_scale.data[:n_keep] = gauss.log_scale.detach()[keep]
        out.quat.data[:n_keep] = gauss.quat.detach()[keep]
        out.color_sh.data[:n_keep] = gauss.color_sh.detach()[keep]
        out.logit_opacity.data[:n_keep] = gauss.logit_opacity.detach()[keep]
        out.bone_idx[:n_keep] = gauss.bone_idx[keep]

    all_idx = torch.cat(clusters)
    counts = torch.tensor([len(c) for c in clusters], device=device)
    cluster_of = torch.repeat_interleave(
        torch.arange(n_merged, device=device), counts)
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
    log1m = torch.log1p(-opac[all_idx].clamp(0, 1 - 1e-6))
    log_prod = torch.zeros(n_merged, device=device).index_add_(0, cluster_of, log1m)
    op_m = (-log_prod.expm1()).clamp(1e-4, 1 - 1e-4)
    if gauss.color_sh.shape[1] > 1:
        sh_hi = torch.zeros(n_merged, gauss.color_sh.shape[1] - 1, 3, device=device)
        sh_hi = sh_hi.index_add_(
            0, cluster_of,
            gauss.color_sh.detach()[all_idx, 1:] * w[:, None, None])
    # 旧路径：不做 all-equal 快路径，逐成员统计众数
    bones = gauss.bone_idx[all_idx]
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

    eye = 1e-9 * torch.eye(3, device=device)
    eigvals, eigvecs = torch.linalg.eigh(cov_m + eye)
    scales = eigvals.clamp_min(1e-12).sqrt()
    if planarize:
        scales[:, 0] = torch.minimum(scales[:, 0], 0.3 * scales[:, 1])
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
def _legacy_compact(gauss, voxel=0.05, color_thresh=0.08, planarize=True):
    from simplify import prune_gaussians
    g = prune_gaussians(gauss)
    g = _legacy_merge(g, voxel=voxel, color_thresh=color_thresh,
                      planarize=planarize)
    return g


def _bucket_stats(gauss, voxel=0.05, min_cluster=2) -> tuple[int, int]:
    """(总桶数, >=min_cluster 的桶数)，用于说明桶扫描优化的作用面。"""
    mu = gauss.mu.detach()
    keys = (mu / voxel).floor().long()
    keys = keys - keys.min(dim=0).values
    span = (keys.max(dim=0).values + 1).clamp_min(1)
    flat_key = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
    flat_key = flat_key.sort().values
    if flat_key.numel() == 0:
        return 0, 0
    change = torch.ones_like(flat_key, dtype=torch.bool)
    change[1:] = flat_key[1:] != flat_key[:-1]
    starts = torch.nonzero(change).squeeze(-1)
    ends = torch.cat([starts[1:], torch.tensor([flat_key.numel()])])
    sizes = (ends - starts).tolist()
    return len(sizes), sum(1 for s in sizes if s >= min_cluster)


BENCHES = {
    "cov": bench_cov,
    "lut": bench_lut,
    "attention": bench_attention,
    "time_emb": bench_time_emb,
    "camera": bench_camera,
    "splat": bench_splat,
    "moe": bench_moe,
    "stl": bench_stl,
    "compact": bench_compact,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="", help="保存参考输出与基线计时到 npz")
    ap.add_argument("--ref", default="", help="与参考输出对比并报告耗时")
    ap.add_argument("--json", default="", help="把计时写到 JSON")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(BENCHES)

    refs: dict = {}
    if args.ref:
        refs = dict(np.load(args.ref, allow_pickle=False))
        jpath = Path(args.ref).with_suffix(".timing.json")
        if jpath.exists():
            refs["_ref_timing_json"] = json.loads(jpath.read_text(encoding="utf-8"))
    saved: dict = {}
    timings: dict = {}
    failed = False
    for name in names:
        t0 = time.perf_counter()
        out = BENCHES[name](refs or None)
        timings[name] = out.pop("_timing", {})
        if args.ref:
            bad = compare({k: v for k, v in refs.items() if k.startswith(
                {"cov": "cov", "lut": "lut_", "attention": "attn_", "time_emb": "emb",
                 "camera": "cam_", "splat": "splat_", "moe": "moe_", "stl": "stl_",
                 "compact": "cmp_"}[name])}, out)
            status = "OK" if not bad else "DIFF"
            print(f"[{status}] {name}: {timings[name]} ({time.perf_counter() - t0:.1f}s)")
            for b in bad:
                print(f"    {b}")
            failed |= bool(bad)
        else:
            saved.update(out)
            print(f"[SAVE] {name}: {timings[name]} ({time.perf_counter() - t0:.1f}s)")

    if args.save:
        np.savez_compressed(args.save, **saved)
        tpath = Path(args.save).with_suffix(".timing.json")
        tpath.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"# ref -> {args.save} / {tpath}")
    if args.json:
        Path(args.json).write_text(json.dumps(timings, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    if args.ref:
        print("# 等价校验：" + ("全部通过" if not failed else "存在差异"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
