"""styles.py — 美术风格注册表（仅标准库，可被轻量模块导入）。

风格 -> 专家路由的权威列表放在这里，而不是 `moe.py`：
`cfg.py` 校验 `gen.style`、Qt/Web GUI 填充下拉框时不应该因此拉起
torch（在 3GB 机器上一次 import 就是几百 MB 的常驻内存）。

`moe.py` 仍然 re-export 这些名字，旧代码 `from moe import STYLE_NAMES`
无需修改。
"""
from __future__ import annotations

STYLE_NAMES: list[str] = [
    "写实", "动漫", "赛博朋克", "水墨", "复古胶片", "科幻", "奇幻", "黑色电影",
]
STYLE_IDS: dict[str, int] = {name: i for i, name in enumerate(STYLE_NAMES)}


def style_id(name: str) -> int:
    """风格名 -> id；未知名称回退到“写实”。"""
    return STYLE_IDS.get(name, 0)
