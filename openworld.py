"""openworld.py — 开放域泛化：图元组合器（Primitive Composer）。

v14 的形状流匹配模型只在训练分布内可靠；面对开放域文本（训练集中
没有的概念，如"水豚在月球上开火锅店"），本模块提供结构化兜底：

1. LLM 把未知物体分解为**几何图元组合**（球/盒/圆柱/平面，各自带
   位置/尺寸/颜色/朝向），输出 JSON 场景图；
2. 图元被实例化为高斯簇（每个图元表面采 K 个高斯），拼成完整物体；
3. 组合资产与普通 Text2Shape 资产走同一条渲染/物理管线。

置信度门控：先判断描述是否落在形状模型的已知分布（关键词覆盖），
已知 → 神经生成；未知 → 图元组合。两条路径输出同为 GaussianSet。
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F

from render import GaussianSet

# ---------------------------------------------------------------- 图元表面采样

def _color_to_sh(color: tuple[float, float, float], sh_coeffs: int = 9) -> torch.Tensor:
    """RGB → SH 系数（只填 DC 分量）。SH 约定：渲染时 color = DC，故直接写入。"""
    sh = torch.zeros(sh_coeffs, 3)
    sh[0] = torch.tensor(color).clamp(0, 1)
    return sh


def sample_sphere(n: int) -> torch.Tensor:
    """单位球面均匀采样 (n,3)（高斯法 + 归一化）。"""
    v = torch.randn(n, 3)
    return F.normalize(v, dim=-1)


def sample_box(n: int) -> torch.Tensor:
    """单位盒表面均匀采样 (n,3)（按面积选面 + 面内均匀）。

    D19：向量化实现（旧实现是逐点 Python 循环，n=256 也要跑 256 次索引写）。
    """
    face = torch.randint(0, 6, (n,))
    uv = torch.rand(n, 2) * 2 - 1
    axis = face % 3
    sign = torch.where(face < 3, 1.0, -1.0)
    pts = torch.zeros(n, 3)
    pts[torch.arange(n), axis] = sign
    # 面内两轴：按 (axis+1)%3、(axis+2)%3 填充，避免逐点列表推导
    other_a = (axis + 1) % 3
    other_b = (axis + 2) % 3
    rows = torch.arange(n)
    pts[rows, other_a] = uv[:, 0]
    pts[rows, other_b] = uv[:, 1]
    return pts


def sample_cylinder(n: int) -> torch.Tensor:
    """单位圆柱（含端盖）表面采样 (n,3)。

    侧面/端盖都按面积正确加权：单位圆柱侧面积 = 2π，两端盖合计 = 2π，
    故侧面与端盖各占 50%（旧实现拍了个 70%，且端盖 z 用 sign(0)=0 → 落在腰上）。
    """
    on_side = torch.rand(n) < 0.5
    theta = torch.rand(n) * 2 * math.pi
    z = torch.rand(n) * 2 - 1
    side = torch.stack([theta.cos(), theta.sin(), z], dim=-1)
    r = torch.rand(n).sqrt()
    cap_z = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    cap = torch.stack([r * theta.cos(), r * theta.sin(), cap_z], dim=-1)
    return torch.where(on_side.unsqueeze(-1), side, cap)


def sample_plane(n: int) -> torch.Tensor:
    """单位平面（XY 面片）采样 (n,3)。"""
    uv = torch.rand(n, 2) * 2 - 1
    return torch.stack([uv[:, 0], uv[:, 1], torch.zeros(n)], dim=-1)


_SAMPLERS = {
    "sphere":   (sample_sphere, (0.55, 0.55, 0.55)),   # 采样器, 各向异性压扁比例
    "box":      (sample_box, (0.5, 0.5, 0.5)),
    "cylinder": (sample_cylinder, (0.35, 0.35, 0.5)),
    "plane":    (sample_plane, (0.5, 0.5, 0.02)),      # 平面 → 面元，z 极薄
}


# ---------------------------------------------------------------- 图元 → 高斯簇

def primitive_gaussians(kind: str, position, size, color,
                        n_per: int = 256, opacity: float = 0.95,
                        device="cpu") -> GaussianSet:
    """把单个图元实例化为 n_per 个表面高斯。

    kind    : sphere / box / cylinder / plane
    position: (3,) 中心；size: (3,) 三轴半径/半长；color: (3,) RGB 0..1
    """
    if kind not in _SAMPLERS:
        raise ValueError(f"未知图元: {kind}（可选 {sorted(_SAMPLERS)}）")
    if n_per < 1:
        raise ValueError(f"n_per 必须 ≥1，收到 {n_per}")
    sampler, flat = _SAMPLERS[kind]
    pts = sampler(n_per).to(device)
    pos = torch.as_tensor(position, dtype=torch.float32, device=device)
    scl = torch.as_tensor(size, dtype=torch.float32, device=device).clamp_min(1e-3)
    g = GaussianSet(n_per).to(device)
    with torch.no_grad():
        g.mu.copy_(pts * scl + pos)
        # 高斯自身尺寸：图元表面间距量级，plane 图元沿法向压扁成面元
        spacing = (scl.prod() ** (1 / 3)) * (4.0 / n_per) ** (1 / 3)
        base = torch.as_tensor(flat, device=device) / 0.5 * spacing
        g.log_scale.copy_(base.log().expand(n_per, 3).clone())
        g.quat.copy_(F.normalize(torch.randn(n_per, 4, device=device), dim=-1))
        g.color_sh.copy_(_color_to_sh(tuple(color)).to(device).expand(n_per, -1, -1).clone())
        lo = math.log(opacity / (1 - opacity))
        g.logit_opacity.fill_(lo)
    return g


def concat_gaussians(sets: list[GaussianSet], device="cpu") -> GaussianSet:
    """拼接多个高斯集合为一个。"""
    if not sets:
        raise ValueError("空图元列表")
    n = sum(s.n for s in sets)
    out = GaussianSet(n).to(device)
    with torch.no_grad():
        out.mu.copy_(torch.cat([s.mu.detach() for s in sets]))
        out.log_scale.copy_(torch.cat([s.log_scale.detach() for s in sets]))
        out.quat.copy_(torch.cat([s.quat.detach() for s in sets]))
        out.color_sh.copy_(torch.cat([s.color_sh.detach() for s in sets]))
        out.logit_opacity.copy_(torch.cat([s.logit_opacity.detach() for s in sets]))
        out.bone_idx.copy_(torch.cat([s.bone_idx for s in sets]))
    return out


# ---------------------------------------------------------------- 场景图解析

def spec_from_json(text: str) -> list[dict]:
    """从 LLM 输出中解析图元列表 JSON；宽容处理（截取首个 [...]）。"""
    i, j = text.find("["), text.rfind("]")
    if i < 0 or j <= i:
        raise ValueError("LLM 输出中未找到图元 JSON 数组")
    spec = json.loads(text[i:j + 1])
    if not isinstance(spec, list) or not spec:
        raise ValueError("图元列表为空或类型错误")
    for item in spec:
        if not isinstance(item, dict):
            raise ValueError(f"图元必须是对象，收到 {type(item).__name__}")
        if item.get("type") not in _SAMPLERS:
            raise ValueError(f"未知图元类型: {item.get('type')}")
    return spec


def compose_from_spec(spec: list[dict], n_per: int = 256,
                      device="cpu") -> GaussianSet:
    """把图元 JSON 场景图实例化为一个高斯资产。

    G9：单图元用多少高斯由**体积**决定（图元越大越吃粒子），总预算固定为
    `n_per * len(spec)`，避免"一个大平面和一个小球各分到同样多的点"。
    """
    if not spec:
        raise ValueError("空的图元场景图")
    n = len(spec)
    budget = max(n, int(n_per) * n)
    volumes = []
    for item in spec:
        s = item.get("size", [1, 1, 1])
        try:
            v = float(abs(s[0])) * float(abs(s[1])) * float(abs(s[2]))
        except (TypeError, IndexError):
            v = 1.0
        volumes.append(max(v, 1e-6))
    raw = [budget * v / sum(volumes) for v in volumes]
    alloc = [max(1, int(math.floor(r))) for r in raw]
    # 最大余数法补齐 / 回收，保证 Σalloc == budget 且每份 ≥1
    # （旧的"最后一份吃余数"在体积悬殊时会把余数算成负数，总预算不成立）
    delta = budget - sum(alloc)
    if delta > 0:
        order = sorted(range(n), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
        for t in range(delta):
            alloc[order[t % n]] += 1
    elif delta < 0:
        order = sorted(range(n), key=lambda i: alloc[i], reverse=True)
        t = 0
        while delta < 0 and t < 10 * n:
            i = order[t % n]
            if alloc[i] > 1:
                alloc[i] -= 1
                delta += 1
            t += 1
    parts = []
    for item, k in zip(spec, alloc):
        parts.append(primitive_gaussians(
            item["type"], item.get("position", [0, 0, 0]),
            item.get("size", [1, 1, 1]),
            item.get("color", [0.7, 0.7, 0.7]),
            n_per=max(1, int(k)), device=device))
    return concat_gaussians(parts, device=device)


# ---------------------------------------------------------------- 置信度门控

class OpenDomainGate:
    """判断描述是否在形状模型训练分布内；不在则走图元组合兜底。

    known_words: 训练语料的物体词表（数据子系统统计得到）。
    覆盖率 = 描述中命中词表的 2-gram 比例；低于阈值视为开放域。
    """

    def __init__(self, known_words: set[str] | None = None,
                 threshold: float = 0.35):
        self.known_words = known_words or set()
        self.threshold = threshold

    def confidence(self, description: str) -> float:
        if not self.known_words:
            return 1.0                      # 无词表时默信任内（保守走神经生成）
        toks = [description[i:i + 2] for i in range(len(description) - 1)]
        if not toks:
            return 0.0
        hit = sum(t in self.known_words for t in toks)
        return hit / len(toks)

    def is_open_domain(self, description: str) -> bool:
        return self.confidence(description) < self.threshold


def compose_open_domain(description: str, decoder=None, gate: OpenDomainGate | None = None,
                        n_per: int = 256, device="cpu") -> GaussianSet:
    """开放域资产合成入口。

    有 decoder（LLM JSON 约束解码器）时让大模型把物体分解为图元；
    没有则用确定性默认分解（居中大球 + 基座平面），保证永远有输出。
    """
    prompt = (
        "你是 3D 资产建模师。把下面的物体分解为几何图元组合"
        "（sphere/box/cylinder/plane），每个图元给出 position(中心)、"
        "size(三轴半长)、color(RGB 0-1)。只输出 JSON 数组。\n"
        f"物体：{description}")
    if decoder is not None:
        try:
            text = decoder.generate_text(prompt, max_new=256)
            return compose_from_spec(spec_from_json(text), n_per, device)
        except Exception:
            pass  # 回退默认分解
    default = [
        {"type": "sphere", "position": [0, 0.8, 0], "size": [0.8, 0.8, 0.8],
         "color": [0.72, 0.68, 0.62]},
        {"type": "plane", "position": [0, 0, 0], "size": [2.0, 2.0, 0.02],
         "color": [0.35, 0.36, 0.38]},
    ]
    return compose_from_spec(default, n_per, device)
