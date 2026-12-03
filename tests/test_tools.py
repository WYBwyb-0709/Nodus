"""tests/test_tools.py — tools/ 下的独立脚本。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_vcrt():
    path = ROOT / "tools" / "fix_vcruntime.py"
    if not path.exists():
        pytest.skip("缺少 tools/fix_vcruntime.py")
    spec = importlib.util.spec_from_file_location("fix_vcruntime", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fix_vcruntime"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dll_list_covers_runtime_families() -> None:
    mod = _load_vcrt()
    joined = " ".join(mod.DLL_NAMES)
    for family in ("vcruntime140", "msvcp140", "concrt140"):
        assert family in joined


def test_version_reader_and_torch_lib(capsys) -> None:
    mod = _load_vcrt()
    sys.path.insert(0, str(ROOT))
    lib = mod.torch_lib_dir()
    assert lib.is_dir()
    assert mod.report(lib) >= 0                 # 0 = 已修复，>0 = 需要修复
    out = capsys.readouterr().out
    assert "torch/lib" in out


@pytest.mark.skipif(sys.platform != "win32", reason="仅 Windows 需要")
def test_dll_versions_are_known() -> None:
    mod = _load_vcrt()
    lib = mod.torch_lib_dir()
    dll = lib / "vcruntime140.dll"
    if not dll.exists():
        pytest.skip("torch/lib 下没有 vcruntime140.dll（非 CPU 构建）")
    major, minor = mod.file_version(dll)
    assert major >= 14, f"读到的 VC 运行时版本异常：{major}.{minor}"
