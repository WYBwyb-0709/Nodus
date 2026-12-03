"""tests/test_crawl.py — 爬虫基础设施（离线：去重/断点/配额/内容校验）。

不发任何网络请求：只测本地可验证的行为（I 类）。
"""
from __future__ import annotations

import struct
import time
from pathlib import Path

import pytest

from crawl_index import CrawlIndex, CrawlState, QuotaLedger, normalize_url
from crawl_net import (CookieStore, ProxyPool, RateLimiter, RobotsCache, Stats,
                       detect_block, sniff_kind, validate_content)


def test_normalize_url_strips_tracking() -> None:
    a = normalize_url("https://example.com/v?id=1&utm_source=x&spm=abc#frag")
    b = normalize_url("https://example.com/v?id=1")
    assert a == b
    assert normalize_url("HTTP://Example.com/A/") == "http://example.com/A"
    assert normalize_url("https://e.com/w?b=2&a=1") == normalize_url("https://e.com/w?a=1&b=2")


def test_index_dedup_by_url_and_digest(tmp_path) -> None:
    idx = CrawlIndex(tmp_path / "index.jsonl")
    assert not idx.seen("bilibili", "https://a/1")
    idx.add("bilibili", "https://a/1", file="a.mp4", sha256="d" * 64, bytes=10)
    assert idx.seen("bilibili", "https://a/1")
    assert idx.content_seen("d" * 64)
    assert not idx.content_seen("e" * 64)
    idx2 = CrawlIndex(tmp_path / "index.jsonl")          # 重启后仍能识别
    assert idx2.seen("bilibili", "https://a/1")
    assert idx2.stats()["records"] >= 1


def test_index_compact_rewrites(tmp_path) -> None:
    idx = CrawlIndex(tmp_path / "index.jsonl")
    for i in range(5):
        idx.add("bing", f"https://b/{i}", file=f"{i}.jpg", sha256=str(i) * 64)
    for i in range(5):                                    # 重复写入同一 URL
        idx.add("bing", f"https://b/{i}", file=f"{i}.jpg", sha256=str(i) * 64)
    assert idx.stats()["records"] == 10
    idx.compact()
    idx2 = CrawlIndex(tmp_path / "index.jsonl")
    assert idx2.seen("bing", "https://b/3")
    assert idx2.stats()["records"] == 5                   # 去重后只剩 5 条


def test_state_resume_and_incremental(tmp_path) -> None:
    st = CrawlState(tmp_path / "state.json", min_interval_hours=0.0)
    assert st.due("bilibili") and not st.completed("bilibili", "电影")
    st.mark("bilibili", "电影", offset=20, completed=False)
    assert st.offset("bilibili", "电影") == 20
    assert not st.completed("bilibili", "电影")
    st.mark("bilibili", "电影", offset=40, completed=True, downloaded=3)
    assert st.completed("bilibili", "电影")
    assert st.summary()["downloaded"] == 3
    st2 = CrawlState(tmp_path / "state2.json", min_interval_hours=24.0)
    st2.mark("youku", "风景", completed=True)
    assert not st2.due("youku")                           # 刚抓过 -> 增量跳过
    assert st2.due("youku", force=True)
    assert CrawlState(tmp_path / "state2.json").completed("youku", "风景")  # 持久化


def test_quota_ledger() -> None:
    q = QuotaLedger(max_items=2, max_bytes=1000, max_seconds=0.0)
    assert q.can_take(1, 600) and not q.can_take(3, 600)
    q.consume(1, 600)
    assert not q.can_take(1, 600)                         # 字节数超限
    q.consume(1, 100)
    assert q.exhausted()                                  # 条目数超限
    assert q.summary()["limits"]["items"] == 2
    assert q.summary()["bytes"] == 700


def test_validate_and_sniff(tmp_path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"not a video")
    ok, why = validate_content(p, "video", min_bytes=16)
    assert not ok and why
    with open(p, "wb") as f:                              # 最小 ftyp 头
        f.write(struct.pack(">I", 24) + b"ftypisom" + b"\0" * 32)
    assert sniff_kind(p) == "video"
    assert validate_content(p, "video", min_bytes=16)[0]

    html = tmp_path / "fake.mp4"
    html.write_text("<!DOCTYPE html><html>请先登录</html>", encoding="utf-8")
    ok, why = validate_content(html, "video", min_bytes=16)
    assert not ok and "HTML" in why


def test_detect_block() -> None:
    assert detect_block(429, "") == "rate-limit"
    assert detect_block(403, "") == "blocked"
    assert detect_block(200, "请进行人机验证") == "captcha"
    assert detect_block(200, "环境异常，请稍后再试") in ("captcha", "rate-limit")
    assert detect_block(200, "正常页面内容") is None


def test_rate_limiter_spacing() -> None:
    rl = RateLimiter(min_interval=0.05, jitter=0.0)
    rl.wait("h")                                          # 首次不等待
    t0 = time.time()
    rl.wait("h")
    assert time.time() - t0 >= 0.03                       # 受最小间隔约束
    rl2 = RateLimiter(min_interval=0.0, jitter=0.0)
    rl2.set_delay("h2", 0.05)                             # robots 的 Crawl-delay
    rl2.wait("h2")
    t0 = time.time()
    rl2.wait("h2")
    assert time.time() - t0 >= 0.03


def test_proxy_pool_rotation_and_cooldown() -> None:
    pool = ProxyPool(["http://a:1", "http://b:2"], cooldown=60.0)
    first = pool.get()
    pool.report(first, ok=False)
    second = pool.get()
    assert first != second
    pool.report(second, ok=False)
    assert pool.get() is None                             # 全部冷却中 -> 直连
    assert pool.stats() == {"total": 2, "cooldown": 2}


def test_cookies_login_hint(tmp_path) -> None:
    p = tmp_path / "cookies.txt"
    p.write_text("# Netscape HTTP Cookie File\n"
                 ".bilibili.com\tTRUE\t/\tFALSE\t0\tSESSDATA\tabc\n", encoding="utf-8")
    cs = CookieStore(p)
    assert cs.login_hint("bilibili.com") == "SESSDATA"
    assert cs.login_hint("youku.com") is None
    cs.save()                                             # 保存不报错
    assert CookieStore(p).login_hint("bilibili.com") == "SESSDATA"


def test_robots_cache_offline() -> None:
    robots = b"User-agent: *\nDisallow: /private/\nCrawl-delay: 2\n"
    cache = RobotsCache("ua/1.0", ttl=60.0, fetcher=lambda url: robots)
    assert not cache.allowed("https://e.com/private/x")
    assert cache.allowed("https://e.com/public")
    assert cache.delay("https://e.com/public") == 2.0


def test_stats_dump(tmp_path) -> None:
    s = Stats()
    s.inc("requests", host="e.com")
    s.inc("bytes", 10, host="e.com")
    path = tmp_path / "stats.json"
    s.dump(path)
    assert path.exists() and "e.com" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["bilibili", "youku", "tencent", "iqiyi",
                                  "bing", "baidu", "sogou", "xiaohongshu", "douyin"])
def test_all_sources_registered(name: str) -> None:
    from crawl_sources import ALL_SOURCES

    assert name in ALL_SOURCES


def test_crawl_assets_default_sources(tmp_path, monkeypatch) -> None:
    """未指定素材来源时应回退到 WEB_SOURCES。

    回归：`crawl_assets` 曾引用未导入的 WEB_SOURCES，一旦 cfg 里没有
    asset_sources 就 NameError（GUI“爬取资产”直接崩）。
    """
    import crawl

    def _no_api(*a, **k):
        raise ValueError("offline")

    monkeypatch.setattr(crawl, "get_api", _no_api)
    out = tmp_path / "assets"
    got = crawl.crawl_assets(["demo"], out, sources=None, limit=1,
                             log=lambda _m: None,
                             crawl_cfg={"asset_sources": [],
                                        "state_dir": str(tmp_path / "crawl")})
    assert got == []                                  # 全部来源离线跳过，但不崩
    assert out.is_dir()


# ---------------------------------------------------------------- 本次修复回归

def test_offset_passed_and_unfinished_resumes(tmp_path, monkeypatch) -> None:
    """回归：offset 未透传 -> 永远抓第一页；未完成任务不应被增量间隔挡住。"""
    import crawl
    from crawl_sources import SearchItem

    calls: list[int] = []

    def _page(n: int, tag: str) -> list[SearchItem]:
        return [SearchItem(source="demo", title=f"{tag}{i}",
                           url=f"https://e/{tag}/{i}", duration=120,
                           height=1080, kind="video") for i in range(n)]

    class FakeAPI:
        def search(self, keyword, limit=20, offset=0):
            calls.append(offset)
            return _page(limit, f"a{offset}-") if offset == 0 else []

    monkeypatch.setattr(crawl, "get_api", lambda *a, **k: FakeAPI())
    monkeypatch.setattr(crawl, "download_video", lambda *a, **k: (None, {}, "skip"))

    cfg = {"sources": ["demo"], "min_interval_hours": 24.0,
           "state_dir": str(tmp_path / "crawl"), "quota": {}}

    def run() -> None:
        crawl.search_and_download(["kw"], 20, tmp_path / "raw",
                                  log=lambda _m: None, crawl_cfg=cfg)

    run()                       # 第一页 20 条：结果未必耗尽 -> 未完成
    run()                       # 来源刚跑过，但未完成必须从 offset=20 续抓
    run()                       # 第二页为空 -> 标记完成，此后再抓应被跳过

    assert calls == [0, 20]
    state = CrawlState(tmp_path / "crawl" / "state.json", min_interval_hours=24.0)
    assert state.completed("demo", "kw")
    assert state.offset("demo", "kw") == 20      # 空页不推进 offset


def test_download_failure_cleans_part_files(tmp_path, monkeypatch) -> None:
    """回归：yt-dlp 失败后 .part/临时文件残留。"""
    import crawl

    class _BoomYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            raise RuntimeError("boom")

    class _BoomModule:
        YoutubeDL = _BoomYDL

    monkeypatch.setattr(crawl, "_yt_dlp", lambda: _BoomModule)
    part = tmp_path / "bilibili_x.mp4.part"
    part.write_bytes(b"junk" * 100)
    ytdl = tmp_path / "bilibili_x.info.json.ytdl"
    ytdl.write_text("{}", encoding="utf-8")

    path, info, why = crawl.download_video("https://e/v", tmp_path, lambda _m: None)
    assert path is None and "失败" in why
    assert not part.exists() and not ytdl.exists()


def test_index_io_failure_logged_not_silent(tmp_path, caplog) -> None:
    """回归：索引读写失败曾被 `except OSError: pass` 静默吞掉。"""
    import logging

    from crawl_index import CrawlIndex

    bad = tmp_path / "index.jsonl"
    bad.mkdir()                                   # 用目录伪造不可读写路径
    with caplog.at_level(logging.WARNING, logger="crawl_index"):
        idx = CrawlIndex(bad)
        idx.add("bing", "https://b/1")
    msgs = [r.getMessage() for r in caplog.records]
    assert any("读取失败" in m for m in msgs)
    assert any("写入失败" in m for m in msgs)


def test_corrupt_state_backed_up_and_rebuilt(tmp_path, caplog) -> None:
    """回归：state.json 损坏曾静默重置；现在要留日志 + 备份。"""
    import logging

    p = tmp_path / "state.json"
    p.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="crawl_index"):
        st = CrawlState(p, min_interval_hours=0.0)
    assert st.data == {"tasks": {}, "sources": {}}
    backups = list(tmp_path.glob("state.json.corrupt-*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "{not json"
    assert any("损坏" in r.getMessage() for r in caplog.records)


# ------------------------------------------------- 资产断点 / 配额感知 offset

class _FakeCookies:
    def save(self) -> None:
        pass


class _FakeStats:
    def dump(self, *args, **kwargs) -> None:
        pass


class _FakeSession:
    """离线替身：素材下载直接落盘，不发网络请求。"""

    def __init__(self) -> None:
        self.cookies = _FakeCookies()
        self.stats = _FakeStats()

    def download(self, url, path, kind="image"):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"img" * 200)
        return p, ""

    def get(self, url):
        class _Resp:
            status = 200
            body = b"text" * 32
        return _Resp()


def _asset_links(n: int):
    from crawl_sources import SearchItem

    return [SearchItem(source="bing", title=f"t{i}", url=f"https://img/{i}",
                       kind="image") for i in range(n)]


def test_assets_offset_persists_across_runs(tmp_path, monkeypatch) -> None:
    """回归：crawl_assets 的 offset 固定为 0，多次运行永远抓第一页。"""
    import crawl

    links = _asset_links(3)
    calls: list[int] = []

    class FakeAPI:
        def search(self, keyword, limit=40, offset=0):
            calls.append(offset)
            return links[offset:offset + limit]

    monkeypatch.setattr(crawl, "get_api", lambda *a, **k: FakeAPI())
    monkeypatch.setattr(crawl, "build_session", lambda *a, **k: _FakeSession())
    cfg = {"asset_sources": ["bing"], "state_dir": str(tmp_path / "crawl"),
           "quota": {"max_items": 100}}
    out = tmp_path / "assets"

    def run():
        return crawl.crawl_assets(["kw"], out, limit=3,
                                  log=lambda _m: None, crawl_cfg=cfg)

    assert len(run()) == 3                      # 满一页 -> 未完成
    st = CrawlState(tmp_path / "crawl" / "state_assets.json")
    assert st.offset("bing", "kw") == 3 and not st.completed("bing", "kw")

    assert run() == []                          # offset=3 -> 空页 -> 完成
    st = CrawlState(tmp_path / "crawl" / "state_assets.json")
    assert st.completed("bing", "kw") and st.offset("bing", "kw") == 3

    run()                                       # 已完成 -> 不再搜索
    assert calls == [0, 3]


def test_assets_quota_break_advances_only_consumed(tmp_path, monkeypatch) -> None:
    """回归：配额提前 break 时曾按整页推进 offset，跳过未消费结果。"""
    import crawl

    links = _asset_links(5)
    calls: list[int] = []

    class FakeAPI:
        def search(self, keyword, limit=40, offset=0):
            calls.append(offset)
            return links[offset:offset + limit]

    monkeypatch.setattr(crawl, "get_api", lambda *a, **k: FakeAPI())
    monkeypatch.setattr(crawl, "build_session", lambda *a, **k: _FakeSession())
    cfg = {"asset_sources": ["bing"], "state_dir": str(tmp_path / "crawl"),
           "quota": {"max_items": 2}}
    out = tmp_path / "assets"
    saved = crawl.crawl_assets(["kw"], out, limit=5,
                               log=lambda _m: None, crawl_cfg=cfg)
    assert len(saved) == 2                      # 只消费了 2 条
    st = CrawlState(tmp_path / "crawl" / "state_assets.json")
    assert st.offset("bing", "kw") == 2         # 不是整页 5
    assert not st.completed("bing", "kw")


def test_video_quota_break_keeps_unconsumed_offset(tmp_path, monkeypatch) -> None:
    import crawl

    links = _asset_links(3)
    for it in links:
        it.kind = "video"
        it.duration = 120
        it.height = 1080
    calls: list[int] = []

    class FakeAPI:
        def search(self, keyword, limit=20, offset=0):
            calls.append(offset)
            return links[offset:offset + limit]

    counter = {"n": 0}

    def fake_download(url, out_dir, log, **kwargs):
        counter["n"] += 1
        p = Path(out_dir) / f"v{counter['n']}.mp4"
        p.write_bytes(b"v" * 4096)
        return p, {"duration": 120, "height": 1080}, ""

    monkeypatch.setattr(crawl, "get_api", lambda *a, **k: FakeAPI())
    monkeypatch.setattr(crawl, "download_video", fake_download)
    cfg = {"sources": ["bing"], "state_dir": str(tmp_path / "crawl"),
           "quota": {"max_items": 1}}
    crawl.search_and_download(["kw"], 3, tmp_path / "raw",
                              log=lambda _m: None, crawl_cfg=cfg)
    st = CrawlState(tmp_path / "crawl" / "state.json")
    assert st.offset("bing", "kw") == 1         # 只消费 1 条，不是整页 3
    assert not st.completed("bing", "kw")
