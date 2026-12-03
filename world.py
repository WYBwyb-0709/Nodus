"""world.py — 三维世界状态、初始布局、一致性记忆库、检查点。

- WorldState：角色（位置/速度/SMPL-X 姿态 6D/高斯集合）、场景高斯、SH 光照、动态物体。
- layout_from_script：从 JSON 剧本的空间描述初始化角色位置朝向。
- ConsistencyMemoryBank：键值记忆库（“角色A左颊疤痕位置”），每 10 秒核对，
  偏差超阈值时通过可微渲染反向传播微调未来几秒的高斯参数（L-BFGS）。
- 检查点：每分钟保存世界状态到磁盘（含 RNG）。

对应技术文档 §5.3、§5.8、§7.3。
"""
from __future__ import annotations

import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch

from render import GaussianSet
from utils import load_checkpoint, save_checkpoint, save_rng_state, restore_rng_state


# 世界检查点 schema 版本：结构变更（字段增删/语义变化）必须 +1，
# 并在 load 侧提供迁移或明确拒绝，避免缺键时抛裸 KeyError。
WORLD_SCHEMA_VERSION = 2
_SUPPORTED_WORLD_SCHEMAS = (1, 2)      # 1 = 无 schema 字段的旧格式（结构兼容）
_REQUIRED_CHAR_FIELDS = ("name", "pos", "vel", "pose6d", "shape_latent")
# 注：cls_idx 有默认值（0），旧检查点缺这一项时按默认迁移，不算缺字段


class WorldCheckpointError(RuntimeError):
    """世界检查点不完整/版本不兼容：带字段与修复建议，不泄漏裸 KeyError。"""


@dataclass
class CharacterState:
    name: str
    pos: torch.Tensor          # (3,)
    vel: torch.Tensor          # (3,)
    pose6d: torch.Tensor       # (144,) 24 关节 6D 旋转
    shape_latent: torch.Tensor  # (16,)
    cls_idx: int = 0
    gaussians: GaussianSet | None = None

    def to_dict(self) -> dict:
        return {"name": self.name, "pos": self.pos, "vel": self.vel,
                "pose6d": self.pose6d, "shape_latent": self.shape_latent,
                "cls_idx": self.cls_idx,
                "gaussians": self.gaussians.state_dict() if self.gaussians else None}

    @staticmethod
    def from_dict(d: dict, device) -> "CharacterState":
        g = None
        if d.get("gaussians") is not None:
            n = d["gaussians"]["mu"].shape[0]
            g = GaussianSet(n)
            g.load_state_dict(d["gaussians"])
            g = g.to(device)
        return CharacterState(d["name"], d["pos"].to(device), d["vel"].to(device),
                              d["pose6d"].to(device), d["shape_latent"].to(device),
                              int(d.get("cls_idx", 0)), g)


@dataclass
class WorldState:
    characters: list[CharacterState] = field(default_factory=list)
    scene_gaussians: GaussianSet | None = None
    env_sh: torch.Tensor | None = None       # (9, 3)
    dynamic_objects: list[dict] = field(default_factory=list)
    t: float = 0.0                            # 世界时间（秒）
    frame: int = 0

    def to_dict(self) -> dict:
        return {"schema": WORLD_SCHEMA_VERSION,
                "characters": [c.to_dict() for c in self.characters],
                "scene_gaussians": self.scene_gaussians.state_dict()
                if self.scene_gaussians else None,
                "env_sh": self.env_sh, "dynamic_objects": self.dynamic_objects,
                "t": self.t, "frame": self.frame}

    @staticmethod
    def from_dict(d: dict, device) -> "WorldState":
        _validate_world_dict(d)
        sg = None
        if d.get("scene_gaussians") is not None:
            n = d["scene_gaussians"]["mu"].shape[0]
            sg = GaussianSet(n)
            sg.load_state_dict(d["scene_gaussians"])
            sg = sg.to(device)
        return WorldState([CharacterState.from_dict(c, device) for c in d["characters"]],
                          sg, d.get("env_sh"), d.get("dynamic_objects", []),
                          d.get("t", 0.0), d.get("frame", 0))


# ---------------------------------------------------------------- 初始布局

_SPATIAL_PATTERNS = [
    (r"(\S+)站在(\S+)", "stand"),
    (r"(\S+)坐在(\S+)", "sit"),
    (r"(\S+)走向(\S+)", "walk_to"),
    (r"(\S+)躺在(\S+)", "lie"),
]

# 常见锚点的默认世界坐标（可用 data/datasets/anchors.json 覆盖）
_ANCHORS = {"门口": (3.0, 0.0, 0.0), "沙发": (0.0, 0.4, 2.0), "桌子": (0.0, 0.7, 0.0),
            "桌边": (0.0, 0.7, 0.0), "椅子": (0.0, 0.5, 0.8), "窗边": (-3.0, 0.0, 1.0),
            "窗": (-3.0, 0.0, 1.0), "床边": (-2.0, 0.4, -2.0), "床": (-2.0, 0.4, -2.0),
            "中央": (0.0, 0.0, 0.0), "中心": (0.0, 0.0, 0.0), "楼梯": (2.0, 0.0, -3.0),
            "阳台": (-3.2, 0.0, 2.0), "吧台": (1.5, 0.9, -1.5), "汽车旁": (4.0, 0.0, 0.0),
            "山丘": (0.0, 1.5, -6.0), "树下": (-1.5, 0.0, -4.0), "start": (0.0, 0.0, 0.0),
            "center": (0.0, 0.0, 0.0), "door": (3.0, 0.0, 0.0), "window": (-3.0, 0.0, 1.0)}


def load_anchors(path: str | Path | None = None) -> dict[str, tuple[float, float, float]]:
    """读取自定义锚点表（JSON: {"锚点名": [x, y, z]}），与内置表合并。"""
    anchors = dict(_ANCHORS)
    if path is None:
        return anchors
    p = Path(path)
    if not p.exists():
        return anchors
    try:
        import json
        user = json.loads(p.read_text(encoding="utf-8"))
        for k, v in user.items():
            if isinstance(v, (list, tuple)) and len(v) == 3:
                anchors[str(k)] = (float(v[0]), float(v[1]), float(v[2]))
    except Exception:
        pass
    return anchors


def _fallback_anchor(name: str) -> tuple[float, float, float]:
    """未知锚点的确定性兜底：按名字散列到场景内的稳定位置。

    旧实现在未知锚点时全部落到 (0,0,0)，多个角色会叠在一起。
    """
    import hashlib
    h = int.from_bytes(hashlib.md5(name.encode("utf-8")).digest()[:8], "little")
    x = (h % 1000) / 1000.0 * 8.0 - 4.0
    z = ((h // 1000) % 1000) / 1000.0 * 8.0 - 4.0
    y = 0.0
    return (x, y, z)


def layout_from_script(script: dict, device,
                       anchors: dict[str, tuple[float, float, float]] | None = None
                       ) -> list[CharacterState]:
    """解析 JSON 剧本中的角色与空间描述，返回初始角色状态列表。"""
    table = anchors if anchors is not None else _ANCHORS
    chars: dict[str, CharacterState] = {}
    poses = script.get("pose_dim", 144)
    for c in script.get("characters", []):
        name = c.get("name", f"角色{len(chars)}")
        chars[name] = CharacterState(
            name=name,
            pos=torch.tensor([float(len(chars)) * 1.5 - 1.5, 0.0, 0.0], device=device),
            vel=torch.zeros(3, device=device),
            pose6d=torch.zeros(int(poses), device=device),
            shape_latent=torch.zeros(16, device=device))
    for scene in script.get("scenes", []):
        desc = str(scene.get("description", "")) + " " + str(scene.get("action", ""))
        for pattern, kind in _SPATIAL_PATTERNS:
            for m in re.finditer(pattern, desc):
                who, where = m.group(1), m.group(2)
                if who in chars:
                    anchor = table.get(where) or _fallback_anchor(where)
                    chars[who].pos = torch.tensor(anchor, device=device,
                                                  dtype=torch.float32)
    return list(chars.values())


# ---------------------------------------------------------------- 一致性记忆库

class ConsistencyMemoryBank:
    """键值记忆库：防止长片穿帮（文档 §5.8、§7.3、§10.2 伪代码 4）。"""

    def __init__(self, threshold: float = 0.1):
        self.memory: dict[str, torch.Tensor] = {}
        self.threshold = threshold

    def update(self, key: str, value: torch.Tensor) -> None:
        self.memory[key] = value.detach().clone()

    def check(self, key: str, value: torch.Tensor) -> float:
        """返回与记忆值的 L2 偏差；未知键则记录并返回 0。"""
        if key not in self.memory:
            self.update(key, value)
            return 0.0
        return float((self.memory[key] - value.detach()).norm())

    def correct(self, key: str, measure_fn, params: list[torch.nn.Parameter],
                n_steps: int = 20) -> float:
        """偏差超阈值：微调高斯参数（仅影响后续帧，不回溯）。

        measure_fn() 必须返回**关于 params 可微**的测量张量（例如高斯质心、
        可微渲染出的特征）。旧实现在闭包里对测量值 `.detach()`，又加了
        `sum((p*0).sum())` 这个恒零项，loss 对 params 根本没有梯度，L-BFGS
        每步原地踏步——一致性记忆库事实上是空操作。

        不可微时退化为**白盒刚性平移**：位置类记忆的解析解就是整体平移
        delta = mem - cur，精确且零成本。

        返回修正后的残差范数（0 表示已在阈值内 / 无需修正）。
        """
        if key not in self.memory or not params:
            return 0.0
        mem = self.memory[key].detach()
        cur0 = measure_fn()
        if not torch.is_tensor(cur0):
            raise TypeError("measure_fn 必须返回 torch.Tensor")
        delta0 = (mem.to(cur0.device, cur0.dtype) - cur0.detach())
        if float(delta0.norm()) <= self.threshold:
            return 0.0

        if cur0.requires_grad:
            opt = torch.optim.LBFGS(params, lr=0.1, max_iter=max(1, n_steps),
                                    line_search_fn="strong_wolfe")
            moved = False

            def closure():
                nonlocal moved
                opt.zero_grad(set_to_none=True)
                loss = (measure_fn() - mem).pow(2).sum()
                loss.backward()
                if any(p.grad is not None and torch.isfinite(p.grad).all()
                       and float(p.grad.abs().sum()) > 0 for p in params):
                    moved = True
                return loss

            opt.step(closure)
            if moved:
                return float((mem - measure_fn().detach()).norm())

        # 白盒回退：刚性平移最后一位等于 delta 维度的参数张量
        with torch.no_grad():
            d = delta0.reshape(-1)
            for p in params:
                if p.shape[-1] == d.numel():
                    p.add_(d.to(p.device, p.dtype).reshape(p.shape[-1:]))
        return float((mem - measure_fn().detach()).norm())

    def state_dict(self) -> dict:
        return {"memory": self.memory, "threshold": self.threshold}

    def load_state_dict(self, sd: dict) -> None:
        self.memory = sd["memory"]
        self.threshold = sd["threshold"]


# ---------------------------------------------------------------- 检查点

def _validate_world_dict(d: dict) -> None:
    """最小完整性校验：缺关键字段时给出可操作的错误，而不是裸 KeyError。"""
    if not isinstance(d, Mapping):
        raise WorldCheckpointError(
            f"world 字段类型错误：期望 dict，实际 {type(d).__name__}")
    chars = d.get("characters")
    if not isinstance(chars, (list, tuple)):
        raise WorldCheckpointError(
            "world 缺少 characters 列表（检查点不完整，或由非世界检查点文件误用）")
    for i, c in enumerate(chars):
        if not isinstance(c, Mapping):
            raise WorldCheckpointError(
                f"world.characters[{i}] 类型错误：期望 dict，实际 {type(c).__name__}")
        missing = [k for k in _REQUIRED_CHAR_FIELDS if k not in c]
        if missing:
            who = c.get("name", f"#{i}")
            raise WorldCheckpointError(
                f"world.characters[{i}]（{who}）缺少字段 {missing}：检查点损坏或"
                "来自旧版本；请恢复更早的检查点，或删除该检查点从头生成")
    sg = d.get("scene_gaussians")
    if sg is not None and not (isinstance(sg, Mapping) and "mu" in sg):
        raise WorldCheckpointError(
            "world.scene_gaussians 缺少 'mu' 张量：检查点损坏或结构不兼容")


def save_world_checkpoint(world: WorldState, memory: ConsistencyMemoryBank,
                          path: str | Path) -> None:
    save_checkpoint({"schema": WORLD_SCHEMA_VERSION,
                     "world": world.to_dict(), "memory": memory.state_dict(),
                     "rng": save_rng_state(), "wall_time": time.time()}, path)


def load_world_checkpoint(path: str | Path, device) -> tuple[WorldState, ConsistencyMemoryBank]:
    ck = load_checkpoint(path, map_location="cpu")
    name = Path(path).name
    if not isinstance(ck, Mapping):
        raise WorldCheckpointError(
            f"世界检查点 {name} 顶层不是 dict（实际 {type(ck).__name__}）")
    # schema 缺失 = 旧格式（v1，结构与本版兼容）；显式更高版本直接拒绝
    schema = ck.get("schema", 1)
    world_d = ck.get("world")
    if isinstance(world_d, Mapping) and isinstance(world_d.get("schema"), int) \
            and isinstance(schema, int):
        schema = max(schema, int(world_d["schema"]))
    if not isinstance(schema, int) or schema not in _SUPPORTED_WORLD_SCHEMAS:
        raise WorldCheckpointError(
            f"世界检查点 {name} schema={schema!r} 不受支持"
            f"（本程序支持 {list(_SUPPORTED_WORLD_SCHEMAS)}，当前 {WORLD_SCHEMA_VERSION}）："
            "请升级程序，或用该版本产出的检查点重新生成")
    if world_d is None:
        raise WorldCheckpointError(
            f"世界检查点 {name} 缺少 'world' 字段：文件损坏或不是世界检查点；"
            "请删除后从头生成（或换用更早的检查点）")
    world = WorldState.from_dict(world_d, device)
    mem_sd = ck.get("memory")
    if not isinstance(mem_sd, Mapping) or "memory" not in mem_sd \
            or "threshold" not in mem_sd:
        raise WorldCheckpointError(
            f"世界检查点 {name} 缺少一致性记忆库（memory/threshold）字段："
            "检查点不完整；请恢复更早的检查点，或删除该检查点从头生成")
    memory = ConsistencyMemoryBank()
    memory.load_state_dict(mem_sd)
    if "rng" in ck:
        restore_rng_state(ck["rng"])
    return world, memory
