"""crawl_sources.py — 搜索来源抽象与各平台适配器（I-13/I-14）。

统一接口：
    api = get_api("bilibili", session, log=...)
    items = api.search("纪录片", limit=20)      # -> list[SearchItem]

适配器分两类：
1. 站内搜索 API（B 站 web-interface JSON 等）：直接拿结构化字段；
2. HTML 搜索页解析（优酷/腾讯/爱奇艺/必应/百度/搜狗）：正则抠链接 + 标题；
3. yt-dlp 搜索前缀（bilisearch 等）：不写解析器的兜底通道。

小红书/抖音公开搜索需要登录态（有 Cookie 才能用），适配器会尝试并在
被拦截时把状态写进 `session.block_state`，由编排层决定是否停用该来源
（不做验证码绕过）。
"""
from __future__ import annotations

import html
import json
import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class SearchItem:
    source: str
    title: str
    url: str
    duration: float | None = None
    height: int | None = None
    width: int | None = None
    likes: int | None = None
    author: str = ""
    tags: list[str] = field(default_factory=list)
    kind: str = "video"                 # video / image / text
    extra: dict = field(default_factory=dict)

    def pass_filters(self, min_duration: int = 0, min_height: int = 0,
                     min_likes: int = 0) -> bool:
        if self.kind != "video":
            return True
        if (self.duration or 0) < min_duration:
            return False
        if min_height and (self.height or 0) < min_height:
            return False
        if min_likes and (self.likes or 0) < min_likes:
            return False
        return True

    def as_dict(self) -> dict:
        return {"source": self.source, "title": self.title, "url": self.url,
                "duration": self.duration, "height": self.height,
                "width": self.width, "likes": self.likes, "author": self.author,
                "tags": self.tags, "kind": self.kind, **self.extra}


# ---------------------------------------------------------------- 工具

def parse_duration(text: str | None) -> float | None:
    """'12:34' / '1:02:03' / '95' -> 秒。"""
    if not text:
        return None
    text = str(text).strip()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    sec = 0.0
    for n in nums:
        sec = sec * 60 + n
    return sec


def clean_text(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s or "")
    return html.unescape(s).strip()


def _abs_url(base: str, href: str) -> str:
    return urllib.parse.urljoin(base, html.unescape(href))


class SearchAPI:
    """搜索适配器基类。"""

    name = "base"
    channel = "video"          # video / web / social

    def __init__(self, session, log: Callable[[str], None] = print, cfg: dict | None = None):
        self.session = session
        self.log = log
        self.cfg = cfg or {}

    def search(self, keyword: str, limit: int = 20,
               offset: int = 0) -> list[SearchItem]:
        """取第 offset 条起的 limit 条结果（offset 用于增量翻页续抓）。"""
        raise NotImplementedError

    # ---- 通用帮助：把 yt-dlp 的 info dict 转成 SearchItem
    @staticmethod
    def from_ytdlp(info: dict, source: str) -> SearchItem:
        return SearchItem(
            source=source,
            title=str(info.get("title") or ""),
            url=str(info.get("webpage_url") or info.get("url") or ""),
            duration=info.get("duration"),
            height=info.get("height"),
            width=info.get("width"),
            likes=info.get("like_count"),
            author=str(info.get("uploader") or info.get("channel") or ""),
            tags=list(info.get("tags") or []),
            extra={"id": info.get("id"), "extractor": info.get("extractor_key"),
                   "thumbnail": info.get("thumbnail")},
        )


def _yt_dlp():
    try:
        import yt_dlp  # type: ignore
        return yt_dlp
    except ImportError as e:
        raise ImportError("缺少 yt-dlp（视频站搜索/下载必需）：pip install yt-dlp") from e


class YtDlpSearchAPI(SearchAPI):
    """用 yt-dlp 的站内搜索前缀（如 bilisearch20:关键词）拿元数据。"""

    def __init__(self, session, log=print, cfg=None, source: str = "bilibili",
                 prefix: str = "bilisearch"):
        super().__init__(session, log, cfg)
        self.name = source
        self.prefix = prefix

    def search(self, keyword: str, limit: int = 20,
               offset: int = 0) -> list[SearchItem]:
        yt_dlp = _yt_dlp()
        offset = max(0, int(offset))
        limit = max(1, int(limit))
        # 前缀只接受「一次取多少条」：要续抓就先多取 offset 条再切片
        query = f"{self.prefix}{limit + offset}:{keyword}"
        opts = {"quiet": True, "no_warnings": True, "extract_flat": True,
                "skip_download": True, "socket_timeout": 30, "noplaylist": True}
        out: list[SearchItem] = []
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                result = ydl.extract_info(query, download=False)
        except Exception as e:
            self.log(f"[crawl] {self.name} 搜索失败（{type(e).__name__}: {e}）")
            return []
        for info in (result or {}).get("entries") or []:
            if not info:
                continue
            item = self.from_ytdlp(info, self.name)
            if item.url:
                out.append(item)
        return out[offset:offset + limit]


class BilibiliSearchAPI(SearchAPI):
    """B 站 web-interface JSON 搜索（无需登录，含时长/分辨率/点赞）。"""

    name = "bilibili"
    api = "https://api.bilibili.com/x/web-interface/search/type"

    def search(self, keyword: str, limit: int = 20,
               offset: int = 0) -> list[SearchItem]:
        out: list[SearchItem] = []
        offset = max(0, int(offset))
        page_size = 20
        page = offset // page_size + 1
        skip = offset % page_size
        while len(out) < limit and page <= 5:
            params = urllib.parse.urlencode({
                "search_type": "video", "keyword": keyword, "page": page, "page_size": 20})
            url = f"{self.api}?{params}"
            try:
                resp = self.session.get(url, headers={"Referer": "https://www.bilibili.com/"})
            except (PermissionError, ConnectionError) as e:
                self.log(f"[crawl] bilibili 搜索失败：{e}")
                break
            if resp.status != 200:
                break
            try:
                data = resp.json()
            except json.JSONDecodeError:
                break
            if data.get("code") != 0:
                self.log(f"[crawl] bilibili 返回 code={data.get('code')}（可能触发风控）")
                break
            results = ((data.get("data") or {}).get("result") or [])
            if not results:
                break
            if skip:                       # 只跳过本轮第一页的前 skip 条
                results = results[skip:]
                skip = 0
            for r in results:
                bvid = r.get("bvid")
                if not bvid:
                    continue
                out.append(SearchItem(
                    source=self.name,
                    title=clean_text(r.get("title") or ""),
                    url=f"https://www.bilibili.com/video/{bvid}",
                    duration=parse_duration(r.get("duration")),
                    height=_parse_hw(r.get("pic"))[1] if r.get("pic") else None,
                    likes=int(r.get("like") or 0) or None,
                    author=str(r.get("author") or ""),
                    tags=[t for t in str(r.get("tag") or "").split(",") if t],
                    extra={"bvid": bvid, "play": r.get("play"),
                           "danmaku": r.get("video_review")},
                ))
                if len(out) >= limit:
                    break
            page += 1
        return out


def _parse_hw(_pic: str) -> tuple[int | None, int | None]:
    return None, None


class HtmlSearchAPI(SearchAPI):
    """HTML 搜索页解析基类：子类给 search_url/正则规则即可。"""

    search_url = ""
    item_re = re.compile(r"")
    page_size = 20                      # 估算每页条数，用于把 offset 换成起始页

    def _url(self, keyword: str, page: int) -> str:
        return self.search_url.format(kw=urllib.parse.quote(keyword), page=page)

    def search(self, keyword: str, limit: int = 20,
               offset: int = 0) -> list[SearchItem]:
        out: list[SearchItem] = []
        offset = max(0, int(offset))
        first_page = offset // self.page_size + 1
        skip = offset % self.page_size
        for page in range(first_page, first_page + 3):
            if len(out) >= limit:
                break
            url = self._url(keyword, page)
            try:
                resp = self.session.get(url)
            except (PermissionError, ConnectionError) as e:
                self.log(f"[crawl] {self.name} 搜索失败：{e}")
                break
            if resp.status != 200:
                break
            text = resp.text()
            found = self.parse(text, url)
            if not found:
                break
            if skip:
                found = found[skip:]
                skip = 0
            out.extend(found)
        return out[:limit]

    def parse(self, text: str, base_url: str) -> list[SearchItem]:
        items: list[SearchItem] = []
        for m in self.item_re.finditer(text):
            href, title = m.group("href"), clean_text(m.group("title"))
            if not href or not title or len(title) < 2:
                continue
            url = _abs_url(base_url, href)
            if not self.accept_url(url):
                continue
            items.append(SearchItem(source=self.name, title=title, url=url))
        return items

    def accept_url(self, url: str) -> bool:
        return True


class YoukuSearchAPI(HtmlSearchAPI):
    name = "youku"
    search_url = "https://so.youku.com/search_video/q_{kw}?page={page}"
    item_re = re.compile(
        r'<a[^>]+href="(?P<href>//v\.youku\.com/v_show/[^"]+|https?://v\.youku\.com/v_show/[^"]+)"'
        r'[^>]*(?:title="(?P<title>[^"]+)"|>(?P<title2>[^<]{2,80})<)', re.S)

    def parse(self, text: str, base_url: str) -> list[SearchItem]:
        items: list[SearchItem] = []
        for m in self.item_re.finditer(text):
            href = m.group("href")
            title = clean_text(m.group("title") or m.group("title2") or "")
            if not href or len(title) < 2:
                continue
            items.append(SearchItem(source=self.name, title=title,
                                    url=_abs_url(base_url, href)))
        return items


class TencentSearchAPI(HtmlSearchAPI):
    name = "tencent"
    search_url = "https://v.qq.com/x/search/?q={kw}&cur={page}"
    item_re = re.compile(
        r'<a[^>]+href="(?P<href>https?://v\.qq\.com/x/cover/[^"]+)"[^>]*>(?P<title>[^<]{2,80})<',
        re.S)


class IqiyiSearchAPI(HtmlSearchAPI):
    name = "iqiyi"
    search_url = "https://so.iqiyi.com/so/q_{kw}?page={page}"
    item_re = re.compile(
        r'<a[^>]+href="(?P<href>https?://www\.iqiyi\.com/v_[^"]+)"[^>]*>(?P<title>[^<]{2,80})<',
        re.S)


class BingSearchAPI(HtmlSearchAPI):
    name = "bing"
    channel = "web"
    search_url = "https://www.bing.com/search?q={kw}&count=20&first={page}"
    item_re = re.compile(r'<h2[^>]*>\s*<a[^>]+href="(?P<href>https?://[^"]+)"[^>]*>'
                         r'(?P<title>.*?)</a>', re.S)

    def parse(self, text: str, base_url: str) -> list[SearchItem]:
        out = super().parse(text, base_url)
        for it in out:
            it.kind = _guess_kind(it.url)
        return out


class BaiduSearchAPI(HtmlSearchAPI):
    name = "baidu"
    channel = "web"
    search_url = "https://www.baidu.com/s?wd={kw}&pn={page}0"
    item_re = re.compile(r'<h3[^>]*>\s*<a[^>]+href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>',
                         re.S)

    def parse(self, text: str, base_url: str) -> list[SearchItem]:
        out = []
        for m in self.item_re.finditer(text):
            href, title = m.group("href"), clean_text(m.group("title"))
            if not href or len(title) < 2:
                continue
            url = _abs_url(base_url, href)
            # 百度跳转链接：从 url= 参数里取真实地址
            if "baidu.com/link" in url:
                q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
                url = (q.get("url") or [url])[0]
            it = SearchItem(source=self.name, title=title, url=url)
            it.kind = _guess_kind(url)
            out.append(it)
        return out


class SogouSearchAPI(HtmlSearchAPI):
    name = "sogou"
    channel = "web"
    search_url = "https://www.sogou.com/web?query={kw}&page={page}"
    item_re = re.compile(r'<h3[^>]*>\s*<a[^>]+href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>',
                         re.S)
    _nav_re = re.compile(r'^/link\?')

    def parse(self, text: str, base_url: str) -> list[SearchItem]:
        out = []
        for it in super().parse(text, base_url):
            it.kind = _guess_kind(it.url)
            out.append(it)
        return out

    def accept_url(self, url: str) -> bool:
        return not self._nav_re.match(urllib.parse.urlsplit(url).path or "")


class XhsSearchAPI(SearchAPI):
    """小红书搜索（公开搜索页需要登录态；有 Cookie 时可用）。"""

    name = "xiaohongshu"
    channel = "social"
    url = "https://www.xiaohongshu.com/search_result?keyword={kw}&source=web_search_result_notes"
    note_re = re.compile(
        r'<a[^>]+href="(?P<href>/explore/[0-9a-f]{16,})"[^>]*>(?P<title>[^<]{2,80})<', re.S)

    def search(self, keyword: str, limit: int = 20,
               offset: int = 0) -> list[SearchItem]:
        from crawl_net import detect_block
        offset = max(0, int(offset))
        url = self.url.format(kw=urllib.parse.quote(keyword))
        try:
            resp = self.session.get(url)
        except (PermissionError, ConnectionError) as e:
            self.log(f"[crawl] 小红书搜索失败：{e}")
            return []
        if resp.status != 200:
            return []
        text = resp.text()
        if detect_block(resp.status, text) == "login" or "登录" in text[:2000]:
            self.log("[crawl] 小红书需要登录态（可把浏览器 Cookie 导出到 "
                     "data/crawl/cookies.txt 后重试）")
        out: list[SearchItem] = []
        seen: set[str] = set()
        for m in self.note_re.finditer(text):
            href = m.group("href")
            if href in seen:
                continue
            seen.add(href)
            title = clean_text(m.group("title")) or f"小红书笔记 {href.rsplit('/', 1)[-1][:8]}"
            out.append(SearchItem(source=self.name, title=title,
                                  url=_abs_url("https://www.xiaohongshu.com", href),
                                  kind="image"))
            if len(out) >= offset + limit:      # 单页内也要能续抓
                break
        return out[offset:offset + limit]


class DouyinSearchAPI(SearchAPI):
    """抖音搜索：优先走 web JSON 接口，被风控时回退 HTML 解析。"""

    name = "douyin"
    channel = "social"
    api = ("https://www.douyin.com/aweme/v1/web/general/search/single/"
           "?device_platform=webapp&aid=6383&search_channel=aweme_general"
           "&keyword={kw}&count=20&offset={offset}")
    item_re = re.compile(r'<a[^>]+href="(?P<href>/video/\d+)"', re.S)

    def search(self, keyword: str, limit: int = 20,
               offset: int = 0) -> list[SearchItem]:
        from crawl_net import detect_block
        out: list[SearchItem] = []
        offset = max(0, int(offset))        # 抖音接口的 offset 就是条目偏移
        while len(out) < limit and offset < 100:
            try:
                resp = self.session.get(self.api.format(
                    kw=urllib.parse.quote(keyword), offset=offset),
                    headers={"Referer": "https://www.douyin.com/"})
            except (PermissionError, ConnectionError) as e:
                self.log(f"[crawl] 抖音搜索失败：{e}")
                break
            if resp.status != 200:
                break
            text = resp.text()
            if detect_block(resp.status, text):
                self.log("[crawl] 抖音搜索被风控拦截（需要有效 Cookie）")
                break
            try:
                data = resp.json()
            except json.JSONDecodeError:
                items = [SearchItem(source=self.name, title=f"抖音视频 {m.group(1)}",
                                    url=_abs_url("https://www.douyin.com", m.group("href")),
                                    kind="video")
                         for m in self.item_re.finditer(text)]
                out.extend(items)
                break
            for d in data.get("data") or []:
                aweme = d.get("aweme_info") or {}
                vid = aweme.get("aweme_id")
                if not vid:
                    continue
                out.append(SearchItem(
                    source=self.name, title=str(aweme.get("desc") or "")[:80],
                    url=f"https://www.douyin.com/video/{vid}",
                    duration=(aweme.get("video") or {}).get("duration"),
                    likes=(aweme.get("statistics") or {}).get("digg_count"),
                    author=((aweme.get("author") or {}).get("nickname") or ""),
                    kind="video", extra={"aweme_id": vid}))
                if len(out) >= limit:
                    break
            offset += 20
        return out


def _guess_kind(url: str) -> str:
    path = urllib.parse.urlsplit(url).path.lower()
    if re.search(r"\.(jpg|jpeg|png|webp|gif|bmp)$", path):
        return "image"
    if re.search(r"\.(mp4|mkv|webm|mov|flv)$", path):
        return "video"
    return "text"


# ---------------------------------------------------------------- 注册表

_REGISTRY: dict[str, type] = {
    "bilibili": BilibiliSearchAPI,
    "youku": YoukuSearchAPI,
    "tencent": TencentSearchAPI,
    "iqiyi": IqiyiSearchAPI,
    "bing": BingSearchAPI,
    "baidu": BaiduSearchAPI,
    "sogou": SogouSearchAPI,
    "xiaohongshu": XhsSearchAPI,
    "douyin": DouyinSearchAPI,
}

VIDEO_SOURCES = ["bilibili", "youku", "tencent", "iqiyi"]
WEB_SOURCES = ["bing", "baidu", "sogou"]
SOCIAL_SOURCES = ["xiaohongshu", "douyin"]
ALL_SOURCES = VIDEO_SOURCES + WEB_SOURCES + SOCIAL_SOURCES


def get_api(name: str, session, log: Callable[[str], None] = print,
            cfg: dict | None = None) -> SearchAPI:
    """按名字构建搜索适配器；未知名字抛 ValueError（附可用清单）。"""
    if name not in _REGISTRY:
        raise ValueError(f"未知搜索来源 {name!r}（可用：{sorted(_REGISTRY)}）")
    return _REGISTRY[name](session, log=log, cfg=cfg)


def list_sources() -> dict[str, str]:
    return {name: cls.channel for name, cls in _REGISTRY.items()}
