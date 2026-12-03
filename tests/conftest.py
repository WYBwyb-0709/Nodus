"""tests/conftest.py — 让测试导入项目根目录下的模块（无需安装）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)          # 相对路径配置（./data 等）以项目根为基准
