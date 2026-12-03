"""crawl.py — 数据爬取编排层（多来源、去重、续跑、配额、可观测）。

对上层只暴露一个稳定入口：

    search_and_download(keywords, max_per_keyword, out_dir,
                        min_duration=30, min_height=1080, min_likes=0,
                        log=print, should_stop=lambda: False)

v15 扩展（I 组需求）：
- I-9  去重索引：URL 哈希 + 内容 sha256 双重去重，二次运行不重复下载
- I-10 断点续跑：每个 (来源, 关键词) 记住 offset/完成状态，中断后接着跑
- I-11 配额：条目数/字节数/耗时上限（cfg.train.crawl.quota）
- I-12 增量爬取：来源级别的调度间隔（cfg.train.crawl.min_interval_hours）
- I-13 多来源：B 站/优酷/腾讯/爱奇艺（视频）+ 必应/百度/搜狗（网页素材）
       + 小红书/抖音（社交，需登录态）
- I-14 站内搜索 API 抽象（crawl_sources.SearchAPI）
- I-7  内容校验：魔数/大小/HTML 伪装页判定，拒绝半成品与登录页
- I-8  可观测性：logs/crawl.json（请求/字节/重试/拦截/每来源统计）
- I-6  反爬状态：验证码/登录墙命中即停用该来源，不绕过验证码

yt-dlp 只在真正需要下载视频时惰性导入；网页素材爬取走标准库 HTTP。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

from crawl_index import CrawlIndex, CrawlState, QuotaLedger
from crawl_net import build_session, sha256_file, validate_content
from crawl_sources import ALL_SOURCES, VIDEO_SOURCES, WEB_SOURCES, get_api, list_sources

ALLOWED_EXTRACTORS = {"BiliIntl", "Bilibili", "Youku", "TencentVideo",
                      "Iqiyi", "XiaoHongShu", "Douyin", "TikTok"}


# ---------------------------------------------------------------- 过滤

def _check_extractor(info: dict) -> bool:
    return info.get("extractor_key") in ALLOWED_EXTRACTORS or \
           info.get("extractor") in ALLOWED_EXTRACTORS


def _passes_filters(info: dict, min_duration: int, min_height: int, min_likes: int) -> bool:
    if (info.get("duration") or 0) < min_duration:
        return False
    if (info.get("height") or 0) < min_height:
        return False
    if (info.get("like_count") or 0) < min_likes:
        return False
    return _check_extractor(info)


# ---------------------------------------------------------------- yt-dlp 下载

# yt-dlp 失败时会残留分片/临时文件；反复失败会累积垃圾，需主动清理
_PARTIAL_PATTERNS = ("*.part", "*.part-Frag*", "*.ytdl", "*.temp")


def _cleanup_partials(out_dir: Path, log: Callable[[str], None]) -> None:
    for pattern in _PARTIAL_PATTERNS:
        for p in out_dir.glob(pattern):
            try:
                p.unlink()
                log(f"[crawl] 已清理临时文件 {p.name}")
            except OSError as e:
                log(f"[crawl] 临时文件清理失败 {p.name}：{e}")


def _yt_dlp():
    try:
        import yt_dlp  # type: ignore
        return yt_dlp
    except ImportError as e:
        raise ImportError("缺少 yt-dlp（视频下载必需）：pip install yt-dlp") from e


def download_video(url: str, out_dir: Path, log: Callable[[str], None],
                   cookie_file: Path | None = None,
                   min_height: int = 0, height: int | None = None) -> tuple[Path | None, dict, str]:
    """yt-dlp 下载单个视频并做内容校验。返回 (路径|None, info, 说明)。"""
    yt_dlp = _yt_dlp()
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
    if min_height:
        fmt = (f"bestvideo[height>={min_height}][ext=mp4]+bestaudio[ext=m4a]/"
               f"bestvideo[ext=mp4]+bestaudio/best")
        if height:
            fmt = (f"bestvideo[height>={min(int(height), 4320)}][ext=mp4]+bestaudio[ext=m4a]/"
                   f"bestvideo[ext=mp4]+bestaudio/best")
    opts = {
        "format": fmt,
        "outtmpl": str(out_dir / "%(extractor)s_%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True, "no_warnings": True, "noplaylist": True,
        "retries": 3, "fragment_retries": 3, "socket_timeout": 30,
        "writeinfojson": False, "overwrites": False,
    }
    if cookie_file and Path(cookie_file).exists():
        opts["cookiefile"] = str(cookie_file)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = None
            reqs = (info or {}).get("requested_downloads") or []
            if reqs and reqs[0].get("filepath"):
                path = Path(reqs[0]["filepath"])
            if path is None or not path.exists():
                path = Path(ydl.prepare_filename(info))
    except Exception as e:                       # yt-dlp 的异常类型很多，统一兜住
        _cleanup_partials(out_dir, log)
        return None, {}, f"yt-dlp 失败：{type(e).__name__}: {e}"
    if not path.exists():
        _cleanup_partials(out_dir, log)
        return None, info or {}, "下载后找不到文件"
    ok, why = validate_content(path, "video")
    if not ok:
        path.unlink(missing_ok=True)
        return None, info or {}, why
    return path, info or {}, "ok"


# ---------------------------------------------------------------- 主入口

def _crawl_settings(crawl_cfg: dict | None) -> dict:
    cfg = dict(crawl_cfg or {})
    quota = dict(cfg.get("quota") or {})
    return {
        "sources": list(cfg.get("sources") or VIDEO_SOURCES),
        "asset_sources": list(cfg.get("asset_sources") or []),
        "min_interval_hours": float(cfg.get("min_interval_hours", 24.0) or 0.0),
        "state_dir": cfg.get("state_dir"),
        "cookies": cfg.get("cookies"),
        "quota": {"max_items": int(quota.get("max_items", 0) or 0),
                  "max_bytes": int(float(quota.get("max_gb", 0) or 0) * (1 << 30)),
                  "max_seconds": float(quota.get("max_minutes", 0) or 0) * 60.0},
        "respect_robots": bool(cfg.get("respect_robots", True)),
    }


def search_and_download(keywords: list[str], max_per_keyword: int, out_dir: str | Path,
                        min_duration: int = 30, min_height: int = 1080, min_likes: int = 0,
                        log: Callable[[str], None] = print,
                        should_stop: Callable[[], bool] = lambda: False,
                        crawl_cfg: dict | None = None) -> list[Path]:
    """按关键词多来源搜索并下载合规视频（去重/续跑/配额/可观测）。

    兼容旧签名：前 8 个参数与 v14 一致，返回下载到的视频路径列表。
    新增 `crawl_cfg`（cfg.train.crawl）以启用多来源与配额。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = _crawl_settings(crawl_cfg)
    state_dir = Path(settings["state_dir"]) if settings["state_dir"] else (out_dir.parent / "crawl")
    state_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir.parent.parent / "logs"

    index = CrawlIndex(state_dir / "index.jsonl")
    state = CrawlState(state_dir / "state.json",
                       min_interval_hours=settings["min_interval_hours"])
    quota = QuotaLedger(**settings["quota"])
    block_state: dict = {}
    session = build_session({"proxies": (crawl_cfg or {}).get("proxies"),
                             "min_interval": (crawl_cfg or {}).get("min_interval", 1.0),
                             "jitter": (crawl_cfg or {}).get("jitter", 0.4),
                             "retries": (crawl_cfg or {}).get("retries", 3),
                             "respect_robots": settings["respect_robots"]},
                            log, state_dir, block_state)

    downloaded: list[Path] = []
    blocked_sources: set[str] = set()
    force = bool((crawl_cfg or {}).get("force", False))
    log(f"[crawl] 来源 {settings['sources']} / 配额 {quota.summary()['limits']}")

    for kw in keywords:
        if should_stop() or quota.exhausted():
            break
        for src in settings["sources"]:
            if should_stop() or quota.exhausted():
                break
            if src in blocked_sources:
                continue
            # 未完成的（来源, 关键词）任务可立即续抓；已完成的才尊重增量间隔
            if state.completed(src, kw) and not state.due(src, force=force):
                continue
            offset = state.offset(src, kw)
            log(f"[crawl] {src} 搜索：{kw}（offset={offset}）")
            try:
                api = get_api(src, session, log=log, cfg=crawl_cfg)
                items = api.search(kw, limit=max_per_keyword, offset=offset)
            except (ValueError, ImportError) as e:
                log(f"[crawl] 来源 {src} 不可用：{e}")
                blocked_sources.add(src)
                continue
            # 结果不足一页才算「抓完」；否则保留 offset 供下次续抓下一页
            exhausted = len(items) < max_per_keyword
            # 广告位/无 URL 过滤 + 时长/清晰度/点赞过滤
            picked = [it for it in items
                      if it.url and it.pass_filters(min_duration, min_height, min_likes)]
            if not picked:
                state.mark(src, kw, offset=offset + len(items),
                           completed=exhausted, note="无命中结果")
                log(f"[crawl] {src} 无合格结果")
                continue
            got = 0
            consumed = 0
            for i, it in enumerate(items, 1):
                if should_stop() or quota.exhausted():
                    break                 # 本页剩余条目未消费，offset 不前进
                if it.url and it.pass_filters(min_duration, min_height, min_likes):
                    if index.seen(it.source, it.url):
                        consumed = i
                        continue
                    path, info, why = download_video(
                        it.url, out_dir, log,
                        cookie_file=Path(settings["cookies"]) if settings["cookies"] else
                        (state_dir / "cookies.txt"),
                        min_height=min_height, height=it.height)
                    if path is None:
                        log(f"[crawl] 下载失败 {it.url}（{why}）")
                        state.mark(src, kw, failed=1, note=why)
                        consumed = i
                        continue
                    size = path.stat().st_size
                    digest = sha256_file(path)
                    if index.content_seen(digest):
                        log(f"[crawl] 内容重复（sha256 命中），丢弃 {path.name}")
                        path.unlink(missing_ok=True)
                        index.add(it.source, it.url, duplicate=True)
                        consumed = i
                        continue
                    if not quota.can_take(1, size):
                        log(f"[crawl] 配额用尽，停止（{quota.summary()}）")
                        path.unlink(missing_ok=True)
                        break             # 本条目未消费，下次还能取到
                    quota.consume(1, size)
                    meta = {**it.as_dict(), "path": path.name, "bytes": size,
                            "sha256": digest, "keyword": kw,
                            "duration": it.duration or info.get("duration"),
                            "height": it.height or info.get("height"),
                            "like_count": it.likes if it.likes is not None else info.get("like_count"),
                            "extractor": info.get("extractor_key") or it.source}
                    (out_dir / f"{path.stem}.meta.json").write_text(
                        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                    index.add(it.source, it.url, sha256=digest, file=path.name, bytes=size)
                    downloaded.append(path)
                    got += 1
                    log(f"[crawl] 已下载 {path.name}（{size / 1e6:.1f}MB）"
                        f" 关键字={kw} 来源={it.source}")
                consumed = i
            # 只在结果耗尽且整页都消费完时才标记完成；配额/停止打断则保留 offset
            state.mark(src, kw, offset=offset + consumed,
                       completed=exhausted and consumed >= len(items),
                       downloaded=got)
            if block_state.get(src) or any(src in k for k in block_state):
                blocked_sources.add(src)
                log(f"[crawl] {src} 触发反爬状态，本次运行停用该来源")
        if should_stop():
            log("[crawl] 收到停止指令，退出爬取")
            break

    session.cookies.save()
    session.stats.dump(log_dir / "crawl.json")
    report = {
        "downloads": len(downloaded), "blocked_sources": sorted(blocked_sources),
        "index": index.stats(), "state": state.summary(),
        "quota": quota.summary(), "http": session.stats.snapshot(),
        "block_state": {k: v.get("reason") for k, v in block_state.items()},
    }
    try:
        (state_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as e:
        log(f"[crawl] 报告写入失败：{e}")
    log(f"[crawl] 完成：本次下载 {len(downloaded)} 个视频，"
        f"索引累计 {index.stats()['records']} 条，配额 {quota.summary()}")
    return downloaded


def crawl_assets(keywords: list[str], out_dir: str | Path, sources: list[str] | None = None,
                 limit: int = 40, kind: str = "image",
                 log: Callable[[str], None] = print,
                 should_stop: Callable[[], bool] = lambda: False,
                 crawl_cfg: dict | None = None) -> list[Path]:
    """爬取网页/社交素材（参考图、风格样片、文本语料）。

    网页搜索来源（必应/百度/搜狗）返回链接后按 `kind` 下载图片/视频/文本；
    社交来源（小红书/抖音）返回笔记/视频链接，按同样流程处理。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = _crawl_settings(crawl_cfg)
    sources = list(sources or settings["asset_sources"] or WEB_SOURCES)
    state_dir = Path(settings["state_dir"]) if settings["state_dir"] else (out_dir.parent / "crawl")
    state_dir.mkdir(parents=True, exist_ok=True)
    index = CrawlIndex(state_dir / "index_assets.jsonl")
    # 资产抓取独立断点文件：与视频抓取的 (来源, 关键词) 状态互不干扰
    state = CrawlState(state_dir / "state_assets.json", min_interval_hours=0.0)
    force = bool((crawl_cfg or {}).get("force", False))
    quota = QuotaLedger(**settings["quota"])
    block_state: dict = {}
    session = build_session({"proxies": (crawl_cfg or {}).get("proxies"),
                             "respect_robots": settings["respect_robots"]},
                            log, state_dir, block_state)
    saved: list[Path] = []
    for kw in keywords:
        if should_stop() or quota.exhausted():
            break
        for src in sources:
            if should_stop() or quota.exhausted():
                break
            if state.completed(src, kw) and not force:
                continue
            offset = state.offset(src, kw)
            try:
                api = get_api(src, session, log=log, cfg=crawl_cfg)
                items = api.search(kw, limit=limit, offset=offset)
            except (ValueError, ImportError) as e:
                log(f"[crawl] 素材来源 {src} 不可用：{e}")
                continue
            exhausted = len(items) < limit
            consumed = 0
            for i, it in enumerate(items, 1):
                if should_stop() or quota.exhausted():
                    break                 # 未消费的条目下次仍从 offset 取到
                target = it.kind if it.kind in ("image", "video", "text") else kind
                ext = {"image": ".jpg", "video": ".mp4", "text": ".txt"}[target]
                name = f"{src}_{abs(hash(it.url)) % (10 ** 10)}{ext}"
                if index.seen(src, it.url) or (out_dir / name).exists():
                    consumed = i
                    continue
                if target == "text":
                    try:
                        resp = session.get(it.url)
                    except (PermissionError, ConnectionError):
                        consumed = i
                        continue
                    if resp.status != 200 or len(resp.body) < 64:
                        consumed = i
                        continue
                    (out_dir / name).write_bytes(resp.body)
                else:
                    path, why = session.download(it.url, out_dir / name, kind=target)
                    if path is None:
                        consumed = i
                        continue
                    name = path.name
                size = (out_dir / name).stat().st_size
                if not quota.can_take(1, size):
                    (out_dir / name).unlink(missing_ok=True)
                    break                     # 本条目未消费
                quota.consume(1, size)
                index.add(src, it.url, file=name, bytes=size, kind=target)
                (out_dir / f"{Path(name).stem}.meta.json").write_text(
                    json.dumps(it.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                saved.append(out_dir / name)
                log(f"[crawl] 素材 {name}（{size / 1e3:.0f}KB，{src}/{target}）")
                consumed = i
            state.mark(src, kw, offset=offset + consumed,
                       completed=exhausted and consumed >= len(items))
    session.cookies.save()
    session.stats.dump(out_dir.parent.parent / "logs" / "crawl_assets.json")
    log(f"[crawl] 素材抓取完成：{len(saved)} 个文件 -> {out_dir}")
    return saved


def crawl_report(state_dir: str | Path) -> dict:
    """读取最近一次爬取报告（GUI/CLI 展示用）。"""
    p = Path(state_dir) / "report.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nodus 数据爬取（多来源）")
    ap.add_argument("--keywords", nargs="+", required=True, help="搜索关键词")
    ap.add_argument("--sources", nargs="+", default=None,
                    help=f"来源（默认视频站）：{', '.join(ALL_SOURCES)}")
    ap.add_argument("--assets", action="store_true", help="改抓网页/社交素材")
    ap.add_argument("--out", default="data/raw", help="输出目录")
    ap.add_argument("--limit", type=int, default=20, help="每个关键词抓取上限")
    ap.add_argument("--min-duration", type=int, default=30)
    ap.add_argument("--min-height", type=int, default=1080)
    ap.add_argument("--min-likes", type=int, default=0)
    ap.add_argument("--max-items", type=int, default=0, help="配额：条目上限（0=不限）")
    ap.add_argument("--max-gb", type=float, default=0.0, help="配额：磁盘上限 GB")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="配额：耗时上限分钟")
    ap.add_argument("--no-robots", action="store_true", help="忽略 robots.txt（自担风险）")
    ap.add_argument("--list-sources", action="store_true", help="列出可用来源")
    args = ap.parse_args(argv)

    if args.list_sources:
        for name, channel in sorted(list_sources().items()):
            print(f"{name:12s} {channel}")
        return 0

    from utils import setup_logging
    logger = setup_logging("crawl", Path(__file__).resolve().parent / "logs")
    logger.info("爬取启动：关键词 %s", args.keywords)
    cfg = {
        "sources": args.sources or ([] if args.assets else VIDEO_SOURCES),
        "asset_sources": args.sources or [] if args.assets else [],
        "respect_robots": not args.no_robots,
        "force": True,
        "quota": {"max_items": args.max_items, "max_gb": args.max_gb,
                  "max_minutes": args.max_minutes},
    }
    t0 = time.time()
    if args.assets:
        files = crawl_assets(args.keywords, args.out, sources=args.sources,
                             limit=args.limit, crawl_cfg=cfg)
    else:
        files = search_and_download(args.keywords, args.limit, args.out,
                                    min_duration=args.min_duration,
                                    min_height=args.min_height,
                                    min_likes=args.min_likes, crawl_cfg=cfg)
    print(f"完成：{len(files)} 个文件，用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
