"""tools/verify_all.py — 一条命令跑完全部验证（与 CI 同款）。

步骤：
  1. compileall      所有 .py 都能编译
  2. pyflakes        静态检查（未安装则跳过，不算失败）
  3. smoke_test.py   24 项冒烟测试
  4. pytest          全部单元 / 集成 / CLI 测试
  5. web_probe       本地 Web UI 端到端探针（HTTP/SSE/token/资产/缩略图）
  6. gui_probe       GUI 行为探针（内存管家 + 审阅流程，18 项）

用法：
    .venv\\Scripts\\python.exe tools\\verify_all.py
    .venv\\Scripts\\python.exe tools\\verify_all.py --qt offscreen   # 无字体环境
    .venv\\Scripts\\python.exe tools\\verify_all.py --skip gui
    .venv\\Scripts\\python.exe tools\\verify_all.py --skip web --skip gui

退出码 0 = 全部通过；任何一步失败都以 1 退出，并打印该步输出末尾。
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _env(qt: str | None) -> dict[str, str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    if qt:
        env["QT_QPA_PLATFORM"] = qt
    return env


def _run(name: str, args: list[str], qt: str | None, timeout: int = 1800):
    t0 = time.time()
    try:
        p = subprocess.run([PY, "-X", "utf8", "-u", *args], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=_env(qt), timeout=timeout)
        out = (p.stdout or "") + (p.stderr or "")
        return name, p.returncode, out, time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or "") + (e.stderr or "")) if isinstance(e.stdout, str) else ""
        return name, -9, out + f"\n[TIMEOUT] 超过 {timeout}s", time.time() - t0
    except FileNotFoundError as e:
        return name, -1, f"[NOT FOUND] {e}", time.time() - t0


def _project_files() -> list[str]:
    files = sorted(str(p.relative_to(ROOT)) for p in ROOT.glob("*.py"))
    for sub in ("tests", "tools"):
        files += sorted(str(p.relative_to(ROOT)) for p in (ROOT / sub).glob("*.py"))
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nodus 全量验证")
    default_qt = "windows" if os.name == "nt" else "offscreen"
    ap.add_argument("--qt", default=default_qt,
                    help=f"Qt 平台（默认 {default_qt}；无字体环境用 offscreen）")
    ap.add_argument("--skip", action="append", default=[], choices=["static", "smoke", "pytest", "web", "gui"],
                    help="跳过某一步（可重复）")
    args = ap.parse_args(argv)
    skip = set(args.skip)

    steps: list[tuple[str, list[str]]] = []
    if "static" not in skip:
        steps.append(("compileall", ["-m", "compileall", "-q", "."]))
        if importlib.util.find_spec("pyflakes") is not None:
            steps.append(("pyflakes", ["-m", "pyflakes", *_project_files()]))
        else:
            print("[skip] pyflakes 未安装（pip install pyflakes）")
    if "smoke" not in skip:
        steps.append(("smoke", ["smoke_test.py"]))
    if "pytest" not in skip:
        steps.append(("pytest", ["-m", "pytest", "-q", "-p", "no:cacheprovider"]))
    if "web" not in skip:
        steps.append(("web_probe", ["tools/web_probe.py"]))
    if "gui" not in skip:
        steps.append(("gui_probe", ["tools/gui_probe.py", "--platform", args.qt]))

    print(f"Nodus 验证 · 解释器 {PY}")
    print(f"Qt 平台 {args.qt} · 共 {len(steps)} 步\n")

    results: list[tuple[str, bool, str, float]] = []
    for i, (name, cmd) in enumerate(steps, 1):
        label = f"[{i}/{len(steps)}] {name}"
        print(f"{label} ...", end="", flush=True)
        n, rc, out, dt = _run(name, cmd, args.qt if name in ("pytest", "gui_probe") else None)
        ok = rc == 0
        results.append((name, ok, out, dt))
        print(f" {'PASS' if ok else 'FAIL'}  {dt:.1f}s")
        if not ok:
            tail = out.strip().splitlines()[-40:]
            print("\n".join("    " + ln for ln in tail))
            print()

    failed = [r for r in results if not r[1]]
    pytest_out = next((r[2] for r in results if r[0] == "pytest" and r[1]), "")
    m = re.search(r"(\d+) passed(?:, (\d+) skipped)?", pytest_out)
    if m:
        print(f"\npytest: {m.group(1)} passed, {m.group(2) or 0} skipped")

    print("\n" + "=" * 46)
    if failed:
        print(f"验证失败：{len(failed)}/{len(results)} 步未通过 → "
              + "、".join(r[0] for r in failed))
        return 1
    print(f"全部验证通过（{len(results)}/{len(results)} 步）✔")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[verify_all] 已中断", file=sys.stderr)
        raise SystemExit(130)
