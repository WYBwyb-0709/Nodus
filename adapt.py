"""adapt.py — 自适应分辨率规划器（Adaptive Resolution Planner）。

大模型按镜头内容自动决定该镜头用 1080p / 2K / 4K / 8K / 16K 渲染，
在性能消耗与画质上限之间取得平衡：

- 大全景、复杂纹理、高速运动、剧情关键镜头 → 高分辨率档；
- 过场、远景模糊、简单背景、快速剪切 → 低分辨率档；
- 有 LLM 时用 LLM 打分（JSON 约束解码），无权重时走确定性启发式，
  两条路径输出同构，保证无权重环境也能跑通全流程。

每个镜头输出：(tier 名, 目标分辨率, 渲染分辨率, 超分级数)。
渲染管线逐镜头调用 plan_shot()，而不是全局固定 gen.resolution。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

# ---------------------------------------------------------------- 分辨率档位

RES_TIERS: dict[str, tuple[int, int]] = {
    "1080p": (1920, 1080),
    "2K":    (2560, 1440),
    "4K":    (3840, 2160),
    "8K":    (7680, 4320),
    "16K":   (15360, 8640),
}
TIER_ORDER = list(RES_TIERS)  # 按分辨率升序

# 每档建议的超分级数：渲染底分辨率 = 目标 / 2^级数（每级 ×2）
TIER_SR_STAGES: dict[str, int] = {
    "1080p": 0, "2K": 1, "4K": 2, "8K": 3, "16K": 4,
}
# 相对算力消耗（以 1080p 为 1），供预算约束
TIER_COST: dict[str, float] = {
    "1080p": 1.0, "2K": 1.8, "4K": 4.0, "8K": 16.0, "16K": 64.0,
}
# 每档对应的"画质需求分"带中心：LLM 路径的 score 归一到同一语义（B4）
TIER_SCORE_BAND: dict[str, float] = {
    "1080p": 0.20, "2K": 0.52, "4K": 0.70, "8K": 0.85, "16K": 0.97,
}
# 档位阈值的下界（score >= 阈值 → 该档）
_TIER_THRESHOLDS: list[tuple[float, str]] = [
    (0.92, "16K"), (0.78, "8K"), (0.62, "4K"), (0.42, "2K"), (0.0, "1080p")]

# 启发式关键词表（确定性回退路径）
_HIGH_KW = ["特写", "微距", "细节", "纹理", "面部", "眼泪", "关键", "高潮",
            "logo", "文字", "招牌", "毛发", "雨滴", "星空", "爆炸",
            "close-up", "detail", "texture", "climax"]
_LOW_KW = ["远景模糊", "过场", "过渡", "空镜", "剪影", "背光", "闪回",
           "快速剪切", "晃动", "模糊", "雾", "远景", "transition", "blur"]
_COMPLEX_KW = ["战斗", "追逐", "群像", "城市", "人群", "复杂", "全景",
               "大场面", "crowd", "battle", "city"]


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@dataclass
class ShotPlan:
    """单个镜头的分辨率决策结果。"""
    tier: str
    target_res: tuple[int, int]     # 最终输出分辨率
    render_res: tuple[int, int]     # 光栅化底分辨率
    sr_stages: int                  # 级联超分级数
    score: float = 0.0              # 画质需求分（越大越需要高分辨率）
    reason: str = ""

    @property
    def cost(self) -> float:
        """相对算力消耗；自定义档（"custom"）按 1080p 计。"""
        return TIER_COST.get(self.tier, 1.0)


def render_res_for(tier: str) -> tuple[int, int]:
    """由目标档推导光栅化底分辨率：底 = 目标 / 2^sr_stages。

    E5：下限 960×540 必须**同时**作用在两轴上并保持宽高比，否则
    `max(w>>s, 960), max(h>>s, 540)` 会在极端档位上把画面拉变形。
    """
    w, h = RES_TIERS[tier]
    s = TIER_SR_STAGES[tier]
    # 能保持两轴都不低于下限的最大级数
    s_eff = 0
    while s_eff < s and (w >> (s_eff + 1)) >= 960 and (h >> (s_eff + 1)) >= 540:
        s_eff += 1
    return (w >> s_eff, h >> s_eff)


# ---------------------------------------------------------------- 超分级数语义（F1）

def stage_count_from_scales(scales) -> int:
    """把 `gen.sr_stages` 配置（每级放大倍率列表，2 的幂）折算成级数。

    旧实现里 `cfg.gen.sr_stages = [4, 8]` 只被 `len()` 读取（=2 级），
    配置里的 4/8 是死数据：同一字段被当成"倍率列表"和"级数"两种语义。
    这里统一：倍率列表 → 级数 = Σlog2(倍率)，与 CascadeSR 每级 ×2 一致。
    """
    total = 0
    for s in scales or []:
        v = float(s)
        if v < 1:
            raise ValueError(f"超分倍率必须 ≥1，收到 {s}")
        lg = math.log2(v)
        if abs(lg - round(lg)) > 1e-6:
            raise ValueError(f"超分倍率必须是 2 的幂（CascadeSR 每级固定 ×2），收到 {s}")
        total += int(round(lg))
    return total


def scales_from_stage_count(k: int) -> list[int]:
    """级数 → 倍率列表（每级 ×2）。"""
    return [2] * max(0, int(k))


# ---------------------------------------------------------------- 规划器

class ResolutionPlanner:
    """按镜头内容 + 全局算力预算决定分辨率档位。

    llm=None 时走启发式；budget 是可选的相对算力预算上限
    （所有镜头 cost 均值不超过 budget，超了就把低分镜头降档）。
    """

    def __init__(self, llm=None, decoder=None, max_tier: str = "8K",
                 budget: float | None = None):
        assert max_tier in RES_TIERS
        self.llm = llm
        self.decoder = decoder
        self.max_tier = max_tier
        self.budget = budget

    # ---------------------------------------------------------- 单镜头决策

    def plan_shot(self, description: str, importance: float = 0.5,
                  motion_mag: float = 0.5) -> ShotPlan:
        """importance/motion_mag ∈ [0,1]，来自剧本与光流统计。"""
        if self.llm is not None and self.decoder is not None:
            plan = self._plan_llm(description, importance, motion_mag)
            if plan is not None:
                return self._clamp(plan)
        return self._clamp(self._plan_heuristic(description, importance,
                                                motion_mag))

    def _plan_heuristic(self, desc: str, importance: float,
                        motion_mag: float) -> ShotPlan:
        """确定性启发式打分。

        打分必须真正跨越各档位区间：旧实现是"关键词命中比例 × 常数"，
        命中 1/16 个关键词就几乎不变，九成镜头落在 [0.3, 0.6] 同一带里，
        档位形同虚设。这里改为 base + 饱和命中项（1-e^(-命中数)）。
        """
        d = (desc or "").lower()
        hit_hi = sum(k in d for k in _HIGH_KW)
        hit_cx = sum(k in d for k in _COMPLEX_KW)
        hit_lo = sum(k in d for k in _LOW_KW)
        score = 0.30 + 0.35 * _clamp01(importance)
        score += 0.30 * (1.0 - math.exp(-hit_hi))
        score += 0.18 * (1.0 - math.exp(-hit_cx))
        score -= 0.30 * (1.0 - math.exp(-hit_lo))
        # 高速运动在大屏上更容易暴露瑕疵，略微提分
        score += 0.12 * _clamp01(motion_mag)
        score = _clamp01(score)
        tier = next(t for th, t in _TIER_THRESHOLDS if score >= th)
        return ShotPlan(tier=tier, target_res=RES_TIERS[tier],
                        render_res=render_res_for(tier),
                        sr_stages=TIER_SR_STAGES[tier], score=score,
                        reason=f"启发式评分（高画质词{hit_hi}/复杂词{hit_cx}/低需求词{hit_lo}）")

    def _plan_llm(self, desc: str, importance: float,
                  motion_mag: float) -> ShotPlan | None:
        """LLM 路径：让剧本大模型输出 {tier, reason}；失败回 None。

        B4：score 与启发式路径统一到"画质需求分"语义（档位分带中心 ×0.6 +
        重要度 ×0.4），否则混用两条路径时预算降级会挑错镜头。
        B16：解码器返回的是**文本**，必须先 json.loads 再取字段。
        """
        prompt = (
            "你是电影渲染资源调度器。根据镜头描述选择输出分辨率档位"
            "（1080p/2K/4K/8K/16K），画质需求越高档位越高，"
            "并给出一句理由。只输出 JSON。\n"
            f"镜头描述：{desc}\n重要度：{importance:.2f} 运动量：{motion_mag:.2f}\n"
            '输出格式：{"tier": "...", "reason": "..."}')
        try:
            raw = self.decoder.generate_json(prompt, max_new=64)
            out = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(out, dict):
                return None
            tier = str(out.get("tier", "")).strip()
            if tier not in RES_TIERS:
                self._llm_misses = getattr(self, "_llm_misses", 0) + 1
                return None
            self._llm_hits = getattr(self, "_llm_hits", 0) + 1
            score = _clamp01(0.6 * TIER_SCORE_BAND[tier] + 0.4 * _clamp01(importance))
            return ShotPlan(tier=tier, target_res=RES_TIERS[tier],
                            render_res=render_res_for(tier),
                            sr_stages=TIER_SR_STAGES[tier],
                            score=score,
                            reason=str(out.get("reason", "LLM 决策"))[:80])
        except Exception:
            self._llm_misses = getattr(self, "_llm_misses", 0) + 1
            return None

    def _annotate(self, reason: str, tag: str) -> str:
        """标注理由：同一标注不重复追加（B5）。"""
        return reason if tag in reason.split("；")[-1] else f"{reason}；{tag}"

    def _clamp(self, plan: ShotPlan) -> ShotPlan:
        """档位不超过 max_tier；非标准档（如用户自定义 "custom"）原样返回（E6）。"""
        if plan.tier not in RES_TIERS:
            return plan
        if TIER_ORDER.index(plan.tier) > TIER_ORDER.index(self.max_tier):
            tier = self.max_tier
            return ShotPlan(tier=tier, target_res=RES_TIERS[tier],
                            render_res=render_res_for(tier),
                            sr_stages=TIER_SR_STAGES[tier],
                            score=min(plan.score, TIER_SCORE_BAND[tier]),
                            reason=self._annotate(plan.reason, f"封顶 {self.max_tier}"))
        return plan

    # ---------------------------------------------------------- 整片预算

    def plan_script(self, scenes: list[dict]) -> list[ShotPlan]:
        """为整部电影的所有镜头出方案，并施加全局算力预算约束。"""
        plans = [self.plan_shot(s.get("description", ""),
                                float(s.get("importance", 0.5)),
                                float(s.get("motion", 0.5)))
                 for s in scenes]
        if not self.budget or not plans:
            return plans
        mean_cost = sum(p.cost for p in plans) / len(plans)
        # 超预算：每次挑"当前分数最低且还能降档"的镜头降一档（A6）
        while mean_cost > self.budget:
            cand = None
            best = None
            for i, p in enumerate(plans):
                idx = TIER_ORDER.index(p.tier) if p.tier in RES_TIERS else 0
                if idx == 0:
                    continue                      # 已是最低档，不可再降
                if best is None or p.score < best:
                    cand, best = i, p.score
            if cand is None:
                break                             # 没有任何可降档的镜头
            p = plans[cand]
            tier = TIER_ORDER[TIER_ORDER.index(p.tier) - 1]
            plans[cand] = ShotPlan(
                tier, RES_TIERS[tier], render_res_for(tier),
                TIER_SR_STAGES[tier],
                # B3：降档后按新档位重打分（否则同一镜头会被反复挑中，
                # 一路降到 1080p，而其它高分镜头一个都不动）
                score=_clamp01(0.5 * p.score + 0.5 * TIER_SCORE_BAND[tier]),
                reason=self._annotate(p.reason, "预算降级"))
            mean_cost = sum(p.cost for p in plans) / len(plans)
        return plans


def plan_summary(plans: list[ShotPlan]) -> str:
    """人类可读的整片分辨率方案摘要（供审阅门禁展示）。"""
    if not plans:
        return "（无镜头方案）"
    lines = [f"共 {len(plans)} 个镜头："]
    for i, p in enumerate(plans):
        lines.append(f"  镜头{i + 1}: {p.tier:>5}  渲染{p.render_res[0]}x{p.render_res[1]}"
                     f"  超分{p.sr_stages}级  评分{p.score:.2f}  {p.reason}")
    dist: dict[str, int] = {}
    for p in plans:
        dist[p.tier] = dist.get(p.tier, 0) + 1
    lines.append("档位分布：" + "、".join(f"{k}×{v}" for k, v in
                                          sorted(dist.items(),
                                                 key=lambda kv: TIER_COST.get(kv[0], 1.0))))
    cost = sum(p.cost for p in plans)
    # 上界用"最贵档全程"（旧实现取 max(RES_TIERS) 得到的是字典序最大的键
    # "8K"，却乘以 16K 的单价 64，两个数对不上）
    hi_tier = max(TIER_COST, key=lambda t: TIER_COST[t])
    lines.append(f"相对总算力：{cost:.1f}（1080p 全程 = {len(plans) * TIER_COST['1080p']:.1f}，"
                 f"{hi_tier} 全程 = {len(plans) * TIER_COST[hi_tier]:.1f}）")
    return "\n".join(lines)
