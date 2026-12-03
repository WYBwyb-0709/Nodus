"""tools/fix_vcruntime.py — 修复 Windows 上 `import torch` 报 WinError 1114。

现象：`OSError: [WinError 1114] 动态链接库(DLL)初始化例程失败` 出现在加载
`torch\\lib\\c10.dll` 时。原因：torch 会把 `<site-packages>/torch/lib` 加进 DLL
搜索路径，其优先级高于 `C:\\Windows\\System32`，于是先加载到系统里那份**过旧**的
VC 运行时（例如 14.32），与 conda-forge / PyPI 新版 torch 所需的 14.40+ ABI 不兼容。

修复：把 14.40+ 的 VC 运行时 DLL（vcruntime140*.dll / msvcp140*.dll / concrt140.dll）
复制到 `torch/lib`，让新增的那份被优先加载。

用法：
    python tools/fix_vcruntime.py                 # 检查并按需修复（从本机 VS 或 PyPI 取 DLL）
    python tools/fix_vcruntime.py --check         # 只检查，不改动
    python tools/fix_vcruntime.py --from DIR      # 使用指定目录里的 DLL（如 VS 的 Redist 目录）
    python tools/fix_vcruntime.py --no-download   # 不联网，只用本机已找到的 DLL

注意：重装/升级 torch 后 `torch/lib` 会被覆盖，需要重新运行本脚本。
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

DLL_NAMES = (
    "vcruntime140.dll", "vcruntime140_1.dll", "vcruntime140_threads.dll",
    "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "concrt140.dll",
)
MIN_MAJOR, MIN_MINOR = 14, 40  # torch 2.x 需要 VC 运行时 14.40+


def file_version(path: Path) -> tuple[int, int]:
    """读取 PE 版本资源里的 (major, minor)，失败返回 (0, 0)。"""
    if not path.exists():
        return (0, 0)
    try:
        ver = ctypes.windll.version  # type: ignore[attr-defined]
        size = ver.GetFileVersionInfoSizeW(str(path), None)
        if not size:
            return (0, 0)
        buf = ctypes.create_string_buffer(size)
        if not ver.GetFileVersionInfoW(str(path), 0, size, buf):
            return (0, 0)
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint()
        if not ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(length)):
            return (0, 0)
        # VS_FIXEDFILEINFO: dwSignature, dwStrucVersion, dwFileVersionMS, ...
        info = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32 * 13)).contents
        ms = info[2]
        return (ms >> 16, ms & 0xFFFF)
    except Exception:
        return (0, 0)


def torch_lib_dir() -> Path:
    import importlib.util
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        raise SystemExit("未找到 torch（请先激活项目虚拟环境）")
    lib = Path(spec.origin).parent / "lib"
    if not lib.is_dir():
        raise SystemExit(f"没有 {lib}，该平台无需此修复")
    return lib


def report(lib: Path) -> int:
    print(f"torch/lib       = {lib}")
    print(f"Windows\\System32 = {Path(os.environ.get('SystemRoot', r'C:\\Windows')) / 'System32'}")
    out = 0
    for name in DLL_NAMES:
        p = lib / name
        if not p.exists():
            continue
        maj, minor = file_version(p)
        ok = (maj, minor) >= (MIN_MAJOR, MIN_MINOR)
        out += 0 if ok else 1
        print(f"[{'OK  ' if ok else 'OLD '}] {name}: {maj}.{minor}"
              + (f"（已备份 {p.name}.bak）" if p.with_suffix(p.suffix + '.bak').exists() else ""))
    if out:
        print(f"\n发现 {out} 个过旧/缺失的 VC 运行时 DLL（需要 {MIN_MAJOR}.{MIN_MINOR}+）。")
    else:
        print("\ntorch/lib 里的 VC 运行时版本正常。")
    return out


def candidates_from_vs() -> list[Path]:
    """本机 Visual Studio 的 Redist 目录（可能有多份）。"""
    roots = [
        Path(r"C:\Program Files\Microsoft Visual Studio"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022"),
    ]
    found: list[Path] = []
    for root in roots:
        if root.exists():
            found += [p for p in root.rglob("vcruntime140.dll")
                      if "x64" in str(p).lower() and "onecore" not in str(p).lower()]
    return found


def download_dlls(tmp: Path) -> list[Path]:
    """pypi 上的 msvc-runtime 轮子里带一份可再分发的 VC 运行时。"""
    cmd = [sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary", ":all:",
           "-d", str(tmp), "msvc-runtime>=14.40"]
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)
    out: list[Path] = []
    for whl in tmp.glob("*.whl"):
        with zipfile.ZipFile(whl) as zf:
            for member in zf.namelist():
                if Path(member).name.lower() in DLL_NAMES:
                    dest = tmp / Path(member).name
                    with zf.open(member) as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    out.append(dest)
    return out


def fix(lib: Path, sources: list[Path], check_only: bool) -> int:
    by_name: dict[str, Path] = {}
    for src in sources:
        by_name.setdefault(src.name.lower(), src)
    if not by_name:
        print("没有可用的 DLL 来源。请用 --from 指定目录，或去掉 --no-download。")
        return 2
    copied = 0
    for name in DLL_NAMES:
        src = by_name.get(name)
        if src is None:
            continue
        dest = lib / name
        maj, minor = file_version(src)
        if (maj, minor) < (MIN_MAJOR, MIN_MINOR):
            print(f"跳过 {name}（来源版本 {maj}.{minor} 过旧）")
            continue
        old = file_version(dest)
        if (old >= (MIN_MAJOR, MIN_MINOR)):
            print(f"已有 {name} {old[0]}.{old[1]}，无需更新")
            continue
        if check_only:
            print(f"需要更新 {name}：{old[0]}.{old[1]} -> {maj}.{minor}")
            continue
        if dest.exists() and not dest.with_suffix(dest.suffix + ".bak").exists():
            shutil.copy2(dest, dest.with_suffix(dest.suffix + ".bak"))
        shutil.copy2(src, dest)
        copied += 1
        print(f"已复制 {name} {maj}.{minor} -> {dest}")
    if copied:
        print(f"\n完成：更新 {copied} 个 DLL。重新运行 `python -c \"import torch\"` 验证。")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="修复 torch 的 WinError 1114（VC 运行时过旧）")
    ap.add_argument("--check", action="store_true", help="只检查，不修改")
    ap.add_argument("--from", dest="src_dir", default=None,
                    help="从指定目录取 DLL（递归查找）")
    ap.add_argument("--no-download", action="store_true", help="不联网下载")
    args = ap.parse_args(argv)

    lib = torch_lib_dir()
    n_old = report(lib)
    if n_old == 0:
        print("无需修复。")
        return 0

    sources: list[Path] = []
    if args.src_dir:
        sources = [p for p in Path(args.src_dir).rglob("*") if p.is_file()
                   and p.name.lower() in DLL_NAMES]
    else:
        sources = candidates_from_vs()
        print(f"本机 VS Redist 候选：{len(sources)} 个")
    if not args.no_download and not any(
            file_version(p) >= (MIN_MAJOR, MIN_MINOR) for p in sources):
        with tempfile.TemporaryDirectory(prefix="nodus_vcrt_") as td:
            sources = download_dlls(Path(td)) + sources
            if args.check:
                return fix(lib, sources, check_only=True)
            return fix(lib, sources, check_only=False)
    if args.check:
        return fix(lib, sources, check_only=True)
    return fix(lib, sources, check_only=False)


if __name__ == "__main__":
    raise SystemExit(main())
