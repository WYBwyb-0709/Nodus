"""main.py — 程序入口。

用法：
    python main.py                       # 启动本地 Web UI（默认，自动开浏览器）
    python main.py --qt                  # 旧 Qt 界面（需要 PySide6）
    python main.py --web --port 8765     # 显式启动 Web UI
    python main.py --train               # 无界面直接训练
    python main.py --gen 项目名 --script 剧本.txt   # 无界面直接生成
    python main.py --crawl "电影 4K" 风景  # 无界面爬取训练数据
    python main.py --check               # 环境自检（依赖/权重/ffmpeg…）
    python main.py --version             # 版本信息

无 GUI 时审阅门禁不会无限等待：GateKeeper 会按 NODUS_REVIEW_TIMEOUT
（默认 1800 秒）自动放行未确认环节（A11）。
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

from cfg import ConfigError, load_cfg

VERSION = "v15"
APP = "Nodus——filmaker"


def _make_shared():
    """无 GUI 运行时的共享状态（明确声明没有 GUI 接管审阅）。"""
    from ipc import make_shared_state
    manager = mp.Manager()
    shared = make_shared_state(manager)
    shared["gui_attached"] = False  # GUI 才是审阅端；无 GUI 时启用兜底超时
    return manager, shared


def _announce_headless_review(shared) -> None:
    stages = shared.get("review_stages", None)
    timeout = float(shared.get("review_timeout_s", 0.0) or 0.0)
    if timeout > 0:
        return
    print("[review] 无 GUI：未确认的审阅环节将在 "
          f"{shared.get('review_timeout_default', 0.0) or 'NODUS_REVIEW_TIMEOUT(默认1800)'} "
          "秒后自动通过；如需全自动可设 gen.review_stages: []"
          + (f"（当前预选：{stages}）" if stages else ""))


def _run_check(cfg_path: str | None) -> int:
    from selfcheck import collect_checks, format_report
    try:
        cfg = load_cfg(cfg_path)
    except ConfigError as e:
        print(f"配置错误：{e}", file=sys.stderr)
        return 2
    checks = collect_checks(cfg, cfg_path)
    print(format_report(checks))
    return 1 if any(not ok for _, ok, _ in checks) else 0


def _run_crawl(cfg_path: str | None, keywords: list[str], sources: list[str] | None,
               assets: bool, limit: int) -> int:
    cfg = load_cfg(cfg_path)
    crawl_cfg = dict(cfg.train.to_dict().get("crawl") or {})
    out = cfg.path("data_dir", create=True) / ("assets" if assets else "raw")
    if assets:
        from crawl import crawl_assets
        paths = crawl_assets(keywords, out, sources=sources, limit=limit,
                             crawl_cfg=crawl_cfg)
    else:
        from crawl import search_and_download
        paths = search_and_download(
            keywords, limit, out,
            min_duration=int(crawl_cfg.get("min_duration", 30) or 0),
            min_height=int(crawl_cfg.get("min_height", 1080) or 0),
            min_likes=int(crawl_cfg.get("min_likes", 0) or 0),
            crawl_cfg=crawl_cfg)
    print(f"[crawl] 完成：{len(paths)} 个文件 -> {out}")
    return 0


def _read_script(path: str | None, project: str | None, cfg) -> str:
    """取原始剧本：优先 --script，其次项目目录下的剧本文件（F2）。"""
    if path:
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"找不到剧本文件：{p}")
        if p.is_dir():
            raise SystemExit(f"--script 需要文件而不是目录：{p}")
        try:
            return p.read_text(encoding="utf-8", errors="ignore")
        except OSError as e:
            raise SystemExit(f"剧本文件无法读取 {p}：{e}") from e
    if project:
        d = cfg.path("projects_dir") / project
        for name in ("script.txt", "script_optimized.json", "raw_script.txt"):
            f = d / name
            if f.exists():
                print(f"[gen] 使用项目内剧本：{f}")
                return f.read_text(encoding="utf-8", errors="ignore")
        raise SystemExit(f"--gen {project}：{d} 下没有剧本文件，也未指定 --script")
    raise SystemExit("--gen 需要 --script 或项目内剧本文件")


def main() -> int:
    parser = argparse.ArgumentParser(description=f"{APP} {VERSION}")
    parser.add_argument("--cfg", default=None, help="cfg.yaml 路径")
    parser.add_argument("--version", action="version", version=f"{APP} {VERSION}")
    parser.add_argument("--check", action="store_true", help="环境自检后退出")
    parser.add_argument("--web", action="store_true", help="启动本地 Web UI（默认）")
    parser.add_argument("--qt", action="store_true", help="启动旧 Qt 界面")
    parser.add_argument("--host", default="127.0.0.1", help="Web UI 监听地址")
    parser.add_argument("--port", type=int, default=8765, help="Web UI 端口（被占用时自动顺延）")
    parser.add_argument("--no-browser", action="store_true", help="Web UI 启动后不自动打开浏览器")
    parser.add_argument("--train", action="store_true", help="直接开始训练")
    parser.add_argument("--gen", metavar="PROJECT", default=None, help="直接生成")
    parser.add_argument("--script", default=None, help="剧本文件路径（配合 --gen）")
    parser.add_argument("--crawl", nargs="+", metavar="KEYWORD", default=None,
                        help="爬取训练数据（关键词，可多个）")
    parser.add_argument("--crawl-assets", action="store_true",
                        help="配合 --crawl：抓图片/文本素材而非长视频")
    parser.add_argument("--crawl-sources", nargs="+", default=None,
                        help="配合 --crawl：指定来源（bilibili/bing/…）")
    parser.add_argument("--crawl-limit", type=int, default=40, help="每个关键词上限")
    args = parser.parse_args()

    if args.web and args.qt:
        parser.error("--web 与 --qt 只能选一个")
    if args.check:
        return _run_check(args.cfg)

    try:
        cfg = load_cfg(args.cfg)
    except ConfigError as e:
        print(f"配置错误：{e}", file=sys.stderr)
        return 2
    for key in ("data_dir", "weights_dir", "projects_dir", "logs_dir"):
        cfg.path(key, create=True)

    mp.set_start_method("spawn", force=True)

    if args.crawl:
        return _run_crawl(args.cfg, args.crawl, args.crawl_sources,
                          args.crawl_assets, args.crawl_limit)

    if args.train:
        manager, shared = _make_shared()
        _announce_headless_review(shared)
        from train import run_training_process
        run_training_process(args.cfg, manager.Queue(), shared)
        return 0

    if args.gen:
        raw = _read_script(args.script, args.gen, cfg)
        manager, shared = _make_shared()
        _announce_headless_review(shared)
        from gen import run_generation_process
        run_generation_process(args.cfg, args.gen, raw, manager.Queue(), shared)
        return 0

    if args.qt:
        from gui import run_gui
        return run_gui(args.cfg)

    # 默认：本地 Web UI（不 import torch / PySide6）
    from webui import run_web
    return run_web(args.cfg, host=args.host, port=args.port,
                   open_browser=not args.no_browser)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        # Ctrl+C 时优雅退出：训练/生成进程各自在 stop 标志处保存后退出
        print("\n[main] 已中断（KeyboardInterrupt）", file=sys.stderr)
        raise SystemExit(130)
