"""crawl_net.py — 爬取网络层：UA/代理池、限速、Cookie、robots、重试、反爬识别。

只依赖标准库（urllib），yt-dlp 等为可选依赖。对应技术文档 §4.1 的
"抓取基础设施"部分（I 组需求）：

- I-1  UA 池（按请求轮换，可自定义）
- I-2  代理池（健康度 + 冷却，轮换；来自 cfg 或 NODUS_PROXIES）
- I-3  每主机限速（令牌桶 + 抖动），尊重 robots.txt 的 Crawl-delay
- I-4  Cookie 持久化（登录态复用，跨进程/跨轮次）
- I-5  重试（指数退避 + 抖动，识别 429/5xx/网络错误）
- I-6  反爬识别（验证码 / 登录墙 / 频率限制 / IP 封禁）
- I-7  内容校验（大小、魔数、HTML 伪装页、图片/视频类型）
- I-8  可观测性（请求数/字节数/重试/拦截统计，落 logs/crawl.json）
"""
from __future__ import annotations

import hashlib
import http.cookiejar
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36 Edg/128.0.0.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:127.0) Gecko/20100101 Firefox/127.0",
]

# 反爬特征词（中英混合；只做提示与状态标记，不试图绕过验证码）
BLOCK_MARKERS = {
    "captcha": ("验证码", "滑动验证", "人机验证", "captcha", "recaptcha", "验证失败",
                "安全验证", "环境异常", "网络存在异常"),
    "login": ("请先登录", "登录后查看", "扫码登录", "sign in to continue", "login required"),
    "rate-limit": ("访问过于频繁", "请求过于频繁", "操作太快", "too many requests",
                   "请稍后再试"),
    "blocked": ("403 forbidden", "access denied", "ip 已封禁", "您的网络存在异常"),
}

VIDEO_MAGIC = {
    b"\x00\x00\x00": "mp4",          # ftyp 在偏移 4
    b"\x1a\x45\xdf\xa3": "mkv",
    b"RIFF": "avi",
    b"FLV\x01": "flv",
}
IMAGE_MAGIC = {
    b"\xff\xd8\xff": "jpeg",
    b"\x89PNG\r\n\x1a\n": "png",
    b"GIF8": "gif",
    b"RIFF": "webp",
    b"BM": "bmp",
}


def sniff_kind(path: str | Path) -> str:
    """按魔数判断文件类型：video / image / html / unknown。"""
    path = Path(path)
    try:
        with open(path, "rb") as f:
            head = f.read(64)
    except OSError:
        return "unknown"
    low = head[:512].lower()
    if low.lstrip().startswith((b"<!doctype html", b"<html", b"<?xml", b"<head")):
        return "html"
    for magic in VIDEO_MAGIC:
        if head.startswith(magic):
            return "video"
    if len(head) > 8 and head[4:8] == b"ftyp":
        return "video"
    for magic in IMAGE_MAGIC:
        if head.startswith(magic):
            return "image"
    return "unknown"


def validate_content(path: str | Path, kind: str, min_bytes: int | None = None) -> tuple[bool, str]:
    """内容校验：返回 (是否通过, 原因)。HTML/过小/类型不符一律拒绝（I-7）。"""
    p = Path(path)
    if not p.exists():
        return False, "文件不存在"
    size = p.stat().st_size
    floor = min_bytes if min_bytes is not None else (100 * 1024 if kind == "video" else 1024)
    if size < floor:
        return False, f"文件过小（{size} < {floor} 字节）"
    got = sniff_kind(p)
    if got == "html":
        return False, "内容是 HTML 伪装页（很可能被登录/验证码拦截）"
    if kind == "video" and got != "video":
        return False, f"不是有效视频（魔数判定 {got}）"
    if kind == "image" and got not in ("image",):
        return False, f"不是有效图片（魔数判定 {got}）"
    return True, got


def detect_block(status: int, text: str, headers: dict | None = None) -> str | None:
    """识别反爬/登录态：返回 captcha/login/rate-limit/blocked 或 None（I-6）。"""
    if status == 429:
        return "rate-limit"
    if status in (401, 403):
        return "blocked"
    body = (text or "")[:20000].lower()
    for reason, words in BLOCK_MARKERS.items():
        if any(w.lower() in body for w in words):
            return reason
    return None


@dataclass
class HttpResponse:
    url: str
    status: int
    headers: dict
    body: bytes
    elapsed: float = 0.0

    def text(self, encoding: str = "utf-8") -> str:
        enc = encoding
        ctype = self.headers.get("Content-Type", "")
        if "charset=" in ctype:
            enc = ctype.split("charset=")[-1].split(";")[0].strip() or enc
        try:
            return self.body.decode(enc, errors="replace")
        except LookupError:
            return self.body.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.text())


class Stats:
    """可观测性统计（I-8）：线程安全计数器。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.counters: dict[str, float] = {}
        self.per_host: dict[str, dict[str, float]] = {}

    def inc(self, key: str, n: float = 1.0, host: str | None = None) -> None:
        with self._lock:
            self.counters[key] = self.counters.get(key, 0) + n
            if host:
                h = self.per_host.setdefault(host, {})
                h[key] = h.get(key, 0) + n

    def snapshot(self) -> dict:
        with self._lock:
            return {"counters": dict(self.counters),
                    "hosts": {k: dict(v) for k, v in self.per_host.items()},
                    "ts": time.time()}

    def dump(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2),
                     encoding="utf-8")


class UAPool:
    def __init__(self, agents: Iterable[str] | None = None, seed: int | None = None):
        self.agents = list(agents) if agents else list(UA_POOL)
        self.rng = random.Random(seed)

    def get(self) -> str:
        return self.rng.choice(self.agents)


class ProxyPool:
    """代理池：轮换 + 失败冷却（I-2）。proxies 形如 http://host:port 或 socks5://。"""

    def __init__(self, proxies: list[str] | None = None, cooldown: float = 300.0,
                 seed: int | None = None):
        self.proxies = list(proxies or [])
        self.cooldown = cooldown
        self.rng = random.Random(seed)
        self._dead: dict[str, float] = {}

    @staticmethod
    def from_env_or_cfg(cfg_proxies: list[str] | None = None) -> "ProxyPool":
        raw = cfg_proxies or []
        env = os.environ.get("NODUS_PROXIES", "")
        if env:
            raw = raw + [p.strip() for p in env.split(",") if p.strip()]
        return ProxyPool(raw)

    def get(self) -> str | None:
        if not self.proxies:
            return None
        now = time.time()
        alive = [p for p in self.proxies if self._dead.get(p, 0) < now]
        if not alive:
            return None
        return self.rng.choice(alive)

    def report(self, proxy: str | None, ok: bool) -> None:
        if not proxy:
            return
        if ok:
            self._dead.pop(proxy, None)
        else:
            self._dead[proxy] = time.time() + self.cooldown

    def stats(self) -> dict:
        return {"total": len(self.proxies), "cooldown": len(self._dead)}


class RateLimiter:
    """每主机最小间隔 + 抖动（I-3），可被 robots Crawl-delay 抬高。"""

    def __init__(self, min_interval: float = 1.0, jitter: float = 0.4,
                 seed: int | None = None):
        self.min_interval = float(min_interval)
        self.jitter = float(jitter)
        self.rng = random.Random(seed)
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._delay: dict[str, float] = {}

    def set_delay(self, host: str, delay: float) -> None:
        with self._lock:
            self._delay[host] = max(self._delay.get(host, 0.0), float(delay))

    def wait(self, host: str) -> float:
        interval = max(self.min_interval, self._delay.get(host, 0.0))
        with self._lock:
            last = self._last.get(host, 0.0)
            now = time.time()
            sleep = max(0.0, last + interval - now)
            self._last[host] = max(now, last + interval) + \
                self.rng.uniform(0, self.jitter)
        if sleep > 0:
            time.sleep(sleep)
        return sleep


class CookieStore:
    """Cookie 持久化：登录态跨进程复用（I-4）。"""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.jar = http.cookiejar.CookieJar()
        if self.path and self.path.exists():
            self.load()

    def load(self) -> None:
        try:
            self.jar = http.cookiejar.MozillaCookieJar(str(self.path))
            self.jar.load(ignore_discard=True, ignore_expires=True)
        except (OSError, http.cookiejar.LoadError):
            self.jar = http.cookiejar.CookieJar()

    def save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            jar = http.cookiejar.MozillaCookieJar(str(self.path))
            for c in self.jar:
                jar.set_cookie(c)
            jar.save(ignore_discard=True, ignore_expires=True)
        except OSError:
            pass

    def login_hint(self, domain: str) -> str | None:
        for c in self.jar:
            if domain in (c.domain or "") and any(
                    k in c.name.lower() for k in ("session", "sess", "token", "login")):
                return c.name
        return None


class RobotsCache:
    """robots.txt 缓存：允许性与 Crawl-delay（I-3）。"""

    def __init__(self, ua: str, ttl: float = 3600.0, fetcher: Callable[[str], bytes] | None = None):
        self.ua = ua
        self.ttl = ttl
        self._cache: dict[str, tuple[float, "urllib.robotparser.RobotFileParser"]] = {}
        self._fetcher = fetcher

    def _get(self, base: str):
        import urllib.robotparser as robotparser
        now = time.time()
        hit = self._cache.get(base)
        if hit and now - hit[0] < self.ttl:
            return hit[1]
        rp = robotparser.RobotFileParser()
        url = urllib.parse.urljoin(base, "/robots.txt")
        try:
            if self._fetcher is not None:
                data = self._fetcher(url).decode("utf-8", errors="replace")
            else:
                req = urllib.request.Request(url, headers={"User-Agent": self.ua})
                with urllib.request.urlopen(req, timeout=10) as r:
                    data = r.read().decode("utf-8", errors="replace")
            rp.parse(data.splitlines())
        except Exception:
            # robots 取不到时按"允许"处理，但记录（避免整站不可用）
            rp.parse(["User-agent: *", "Allow: /"])
        self._cache[base] = (now, rp)
        return rp

    def allowed(self, url: str) -> bool:
        parts = urllib.parse.urlsplit(url)
        base = f"{parts.scheme}://{parts.netloc}"
        try:
            return bool(self._get(base).can_fetch(self.ua, url))
        except Exception:
            return True

    def delay(self, url: str) -> float:
        parts = urllib.parse.urlsplit(url)
        base = f"{parts.scheme}://{parts.netloc}"
        try:
            d = self._get(base).crawl_delay(self.ua)
            return float(d) if d else 0.0
        except Exception:
            return 0.0


class HttpSession:
    """带池化/限速/重试/反爬识别的 HTTP 会话（urllib 实现，零额外依赖）。"""

    def __init__(self, ua_pool: UAPool | None = None, proxy_pool: ProxyPool | None = None,
                 cookies: CookieStore | None = None, rate: RateLimiter | None = None,
                 retries: int = 3, timeout: float = 30.0, respect_robots: bool = True,
                 stats: Stats | None = None,
                 log: Callable[[str], None] = lambda s: None,
                 block_state: dict | None = None, seed: int | None = None):
        self.ua_pool = ua_pool or UAPool(seed=seed)
        self.proxy_pool = proxy_pool or ProxyPool()
        self.cookies = cookies or CookieStore()
        self.rate = rate or RateLimiter(seed=seed)
        self.robots = RobotsCache(self.ua_pool.get())
        self.retries = max(0, int(retries))
        self.timeout = float(timeout)
        self.respect_robots = respect_robots
        self.stats = stats or Stats()
        self.log = log
        self.rng = random.Random(seed)
        self.block_state = block_state if block_state is not None else {}
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.cookies.jar))

    # ---------------------------------------------------------- 请求

    def _open(self, req: urllib.request.Request, proxy: str | None, timeout: float):
        if proxy:
            handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
            opener = urllib.request.build_opener(
                handler, urllib.request.HTTPCookieProcessor(self.cookies.jar))
        else:
            opener = self._opener
        return opener.open(req, timeout=timeout)

    def request(self, url: str, method: str = "GET", data: bytes | None = None,
                headers: dict | None = None, max_bytes: int | None = None,
                allow_robots: bool = True) -> HttpResponse:
        host = urllib.parse.urlsplit(url).netloc
        if self.respect_robots and allow_robots and not self.robots.allowed(url):
            self.stats.inc("robots_denied", 1, host)
            raise PermissionError(f"robots.txt 不允许抓取：{url}")
        delay = self.robots.delay(url)
        if delay:
            self.rate.set_delay(host, delay)
        self.rate.wait(host)
        hdrs = {"User-Agent": self.ua_pool.get(),
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                "Accept": "text/html,application/json,application/xhtml+xml,*/*;q=0.8"}
        hdrs.update(headers or {})
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            proxy = self.proxy_pool.get()
            req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
            t0 = time.time()
            try:
                with self._open(req, proxy, self.timeout) as r:
                    body = r.read() if max_bytes is None else r.read(max_bytes)
                    resp = HttpResponse(url=r.geturl(), status=int(r.status),
                                        headers={k: v for k, v in r.headers.items()},
                                        body=body, elapsed=time.time() - t0)
                self.proxy_pool.report(proxy, True)
                self.stats.inc("requests", 1, host)
                self.stats.inc("bytes", len(resp.body), host)
                block = detect_block(resp.status, resp.text()[:5000] if resp.body else "",
                                     resp.headers)
                if block:
                    self._note_block(block, url)
                    self.stats.inc(f"blocked_{block}", 1, host)
                return resp
            except urllib.error.HTTPError as e:
                code = int(e.code)
                try:
                    body = e.read() or b""
                except Exception:
                    body = b""
                self.stats.inc("http_errors", 1, host)
                block = detect_block(code, body.decode("utf-8", errors="replace")[:5000])
                if block:
                    self._note_block(block, url)
                    self.stats.inc(f"blocked_{block}", 1, host)
                    if block in ("captcha", "login"):
                        # 验证码/登录墙重试无用：直接抛出，由上层决定是否停用该来源
                        self.proxy_pool.report(proxy, False)
                        raise PermissionError(f"{block}: HTTP {code} {url}") from e
                last_err = e
                if code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    self.stats.inc("retries", 1, host)
                    self._sleep_backoff(attempt, code)
                    continue
                self.proxy_pool.report(proxy, code not in (403, 429))
                return HttpResponse(url=url, status=code,
                                    headers={k: v for k, v in (e.headers or {}).items()},
                                    body=body, elapsed=time.time() - t0)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = e
                self.proxy_pool.report(proxy, False)
                self.stats.inc("net_errors", 1, host)
                if attempt < self.retries:
                    self.stats.inc("retries", 1, host)
                    self._sleep_backoff(attempt, None)
                    continue
                raise ConnectionError(f"网络错误 {url}: {type(e).__name__}: {e}") from e
        raise ConnectionError(f"请求失败 {url}: {last_err}")

    def _sleep_backoff(self, attempt: int, code: int | None) -> None:
        base = 1.5 ** attempt
        if code == 429:
            base *= 2
        time.sleep(min(60.0, base) + self.rng.uniform(0, 0.6))

    def _note_block(self, reason: str, url: str) -> None:
        host = urllib.parse.urlsplit(url).netloc
        self.block_state[host] = {"reason": reason, "url": url, "ts": time.time()}
        self.log(f"[crawl] 反爬拦截（{reason}）：{host}")

    def get(self, url: str, **kw) -> HttpResponse:
        return self.request(url, "GET", **kw)

    def post(self, url: str, data: bytes | None = None, **kw) -> HttpResponse:
        return self.request(url, "POST", data=data, **kw)

    # ---------------------------------------------------------- 下载

    def download(self, url: str, out_path: str | Path, kind: str = "video",
                 min_bytes: int | None = None, headers: dict | None = None,
                 max_bytes: int | None = None) -> tuple[Path | None, str]:
        """流式下载 + 内容校验 + 原子落盘。返回 (路径|None, 说明)。"""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        host = urllib.parse.urlsplit(url).netloc
        try:
            resp = self.request(url, "GET", headers=headers, max_bytes=max_bytes,
                                allow_robots=False)
        except (PermissionError, ConnectionError) as e:
            return None, str(e)
        if resp.status >= 400:
            return None, f"HTTP {resp.status}"
        try:
            with open(tmp, "wb") as f:
                f.write(resp.body)
            ok, why = validate_content(tmp, kind, min_bytes)
            if not ok:
                self.stats.inc("invalid_content", 1, host)
                tmp.unlink(missing_ok=True)
                return None, why
            os.replace(tmp, out)
            self.stats.inc("downloaded", 1, host)
            return out, why
        except OSError as e:
            tmp.unlink(missing_ok=True)
            return None, f"写入失败：{e}"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_session(crawl_cfg: dict, log: Callable[[str], None],
                  state_dir: str | Path | None = None,
                  block_state: dict | None = None) -> HttpSession:
    """按配置构建会话（被 crawl.py 与各来源适配器复用）。"""
    state_dir = Path(state_dir) if state_dir else None
    cookie_path = (state_dir / "cookies.txt") if state_dir else None
    proxies = crawl_cfg.get("proxies") if isinstance(crawl_cfg, dict) else None
    return HttpSession(
        ua_pool=UAPool(crawl_cfg.get("user_agents") if isinstance(crawl_cfg, dict) else None),
        proxy_pool=ProxyPool.from_env_or_cfg(proxies),
        cookies=CookieStore(cookie_path),
        rate=RateLimiter(min_interval=float(crawl_cfg.get("min_interval", 1.0) or 1.0),
                         jitter=float(crawl_cfg.get("jitter", 0.4) or 0.4)),
        retries=int(crawl_cfg.get("retries", 3) or 0),
        timeout=float(crawl_cfg.get("timeout", 30.0) or 30.0),
        respect_robots=bool(crawl_cfg.get("respect_robots", True)),
        log=log, block_state=block_state)
