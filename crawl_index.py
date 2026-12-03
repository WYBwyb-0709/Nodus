"""crawl_index.py — 爬取去重索引、断点续跑状态与配额台账。

- 去重索引（I-9）：URL 归一化 + 内容 sha256，二次运行不再重复下载；
- 断点续跑（I-10）：按 (来源, 关键词) 记录进度，中断后从上次位置继续；
- 配额（I-11）：单次运行的条目数/字节数/时长上限，防止把磁盘跑满；
- 增量爬取（I-12）：记录每个来源上次成功时间，`due_sources()` 决定本次抓谁。

全部落 JSON/JSONL，原子写（tmp + os.replace），崩溃不会写坏。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
import urllib.parse
from pathlib import Path

logger = logging.getLogger("crawl_index")


# 跟踪/分享类查询参数：参与 URL 去重前先剔除（同一视频的分享链接出了名地多）
TRACKING_PARAMS = {
    "spm", "spm_id_from", "from", "from_source", "from_spmid", "vd_source",
    "share_source", "share_medium", "share_plat", "share_session_id", "share_tag",
    "buvid", "msource", "refer", "referer", "referrer", "seid", "trackid",
    "traceid", "wtv", "tab", "t", "share_token", "timestamp", "_t", "sr",
}


def _keep_param(name: str) -> bool:
    low = name.lower()
    return not (low.startswith("utm_") or low in TRACKING_PARAMS)


def normalize_url(url: str) -> str:
    """URL 归一化：去 fragment、剔除跟踪参数、排序查询参数、统一小写主机。"""
    try:
        p = urllib.parse.urlsplit(url.strip())
        query = urllib.parse.urlencode(
            sorted((k, v) for k, v in urllib.parse.parse_qsl(p.query)
                   if _keep_param(k)))
        netloc = p.netloc.lower()
        path = p.path.rstrip("/") or "/"
        return urllib.parse.urlunsplit((p.scheme.lower(), netloc, path, query, ""))
    except ValueError:
        return url.strip()


def url_key(source: str, url: str) -> str:
    return hashlib.sha1(f"{source}|{normalize_url(url)}".encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


class CrawlIndex:
    """去重索引：JSONL 追加 + 内存集合（O(1) 查询）。"""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.urls: set[str] = set()
        self.hashes: dict[str, dict] = {}
        self.records = 0
        if self.path and self.path.exists():
            self._load()

    def _load(self) -> None:
        bad = 0
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        bad += 1        # 崩溃时可能残留半行，跳过但要计数
                        continue
                    if not isinstance(rec, dict):
                        bad += 1
                        continue
                    self._remember(rec)
        except OSError as e:
            logger.warning("爬取索引读取失败 %s：%s（本次去重能力受限）", self.path, e)
            return
        if bad:
            logger.warning("爬取索引 %s 有 %d 行无法解析（已跳过）", self.path, bad)

    def _remember(self, rec: dict) -> None:
        if rec.get("key"):
            self.urls.add(rec["key"])
        if rec.get("sha256"):
            self.hashes[rec["sha256"]] = rec
        self.records += 1

    def seen(self, source: str, url: str) -> bool:
        return url_key(source, url) in self.urls

    def content_seen(self, digest: str) -> bool:
        return digest in self.hashes

    def add(self, source: str, url: str, **fields) -> None:
        rec = {"key": url_key(source, url), "source": source,
               "url": normalize_url(url), "ts": time.time(), **fields}
        self._remember(rec)
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError as e:
                logger.warning("爬取索引写入失败 %s：%s（本次已见记录不会落盘）",
                               self.path, e)

    def stats(self) -> dict:
        return {"records": self.records, "urls": len(self.urls),
                "contents": len(self.hashes), "path": str(self.path) if self.path else None}

    def compact(self) -> None:
        """重写文件去掉重复行（长时间增量抓取后体积可控）。"""
        if not self.path or not self.path.exists():
            return
        seen: dict[str, dict] = {}
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("key"):
                    seen[rec["key"]] = rec
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        os.close(fd)
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                for rec in seen.values():
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


class CrawlState:
    """断点续跑 + 增量调度状态。"""

    def __init__(self, path: str | Path | None = None, min_interval_hours: float = 24.0):
        self.path = Path(path) if path else None
        self.min_interval = float(min_interval_hours) * 3600.0
        self.data: dict = {"tasks": {}, "sources": {}}
        if self.path and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError(f"顶层应为映射，实际为 {type(loaded).__name__}")
                self.data = loaded
            except (OSError, ValueError) as e:
                self._backup_corrupt(e)
        self.data.setdefault("tasks", {})
        self.data.setdefault("sources", {})

    def _backup_corrupt(self, reason) -> None:
        """状态文件损坏：备份为 .corrupt-<ts> 后重建，并记录日志（不静默重置）。"""
        self.data = {"tasks": {}, "sources": {}}
        bak = self.path.with_name(
            f"{self.path.name}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}")
        try:
            shutil.copy2(self.path, bak)
        except OSError as e:
            logger.warning("爬取状态文件损坏 %s（%s），备份失败：%s；已重建空状态",
                           self.path, reason, e)
            return
        logger.warning("爬取状态文件损坏 %s（%s），已备份为 %s 并重建",
                       self.path, reason, bak.name)

    @staticmethod
    def _task_id(source: str, keyword: str) -> str:
        return f"{source}::{keyword}"

    def task(self, source: str, keyword: str) -> dict:
        return self.data["tasks"].get(self._task_id(source, keyword), {})

    def offset(self, source: str, keyword: str) -> int:
        return int(self.task(source, keyword).get("offset", 0) or 0)

    def completed(self, source: str, keyword: str) -> bool:
        return bool(self.task(source, keyword).get("completed", False))

    def mark(self, source: str, keyword: str, *, offset: int | None = None,
             completed: bool | None = None, downloaded: int = 0,
             failed: int = 0, note: str = "") -> None:
        tid = self._task_id(source, keyword)
        rec = self.data["tasks"].setdefault(tid, {})
        if offset is not None:
            rec["offset"] = int(offset)
        if completed is not None:
            rec["completed"] = bool(completed)
        rec["downloaded"] = int(rec.get("downloaded", 0)) + int(downloaded)
        rec["failed"] = int(rec.get("failed", 0)) + int(failed)
        if note:
            rec["note"] = note
        rec["updated"] = time.time()
        self.data["sources"][source] = {"last_run": time.time()}
        self.save()

    def due(self, source: str, force: bool = False) -> bool:
        if force:
            return True
        last = float(self.data["sources"].get(source, {}).get("last_run", 0) or 0)
        return (time.time() - last) >= self.min_interval

    def save(self) -> None:
        if self.path:
            _atomic_write_json(self.path, self.data)

    def summary(self) -> dict:
        tasks = self.data["tasks"]
        return {"tasks": len(tasks),
                "completed": sum(1 for t in tasks.values() if t.get("completed")),
                "downloaded": sum(int(t.get("downloaded", 0) or 0) for t in tasks.values())}


class QuotaLedger:
    """单次运行配额：条目 / 字节 / 时长（0 或 None 表示不限）。"""

    def __init__(self, max_items: int = 0, max_bytes: int = 0,
                 max_seconds: float = 0.0):
        self.max_items = int(max_items or 0)
        self.max_bytes = int(max_bytes or 0)
        self.max_seconds = float(max_seconds or 0.0)
        self.items = 0
        self.bytes = 0
        self.t0 = time.time()

    def can_take(self, items: int = 1, size_bytes: int = 0) -> bool:
        if self.max_items and self.items + items > self.max_items:
            return False
        if self.max_bytes and self.bytes + size_bytes > self.max_bytes:
            return False
        if self.max_seconds and (time.time() - self.t0) > self.max_seconds:
            return False
        return True

    def consume(self, items: int = 0, size_bytes: int = 0) -> None:
        self.items += int(items)
        self.bytes += int(size_bytes)

    def remaining(self) -> dict:
        return {
            "items": None if not self.max_items else max(0, self.max_items - self.items),
            "bytes": None if not self.max_bytes else max(0, self.max_bytes - self.bytes),
            "seconds": None if not self.max_seconds else
            max(0.0, self.max_seconds - (time.time() - self.t0)),
            "elapsed": time.time() - self.t0,
        }

    def exhausted(self) -> bool:
        if self.max_items and self.items >= self.max_items:
            return True
        if self.max_seconds and (time.time() - self.t0) >= self.max_seconds:
            return True
        return False

    def summary(self) -> dict:
        return {"items": self.items, "bytes": self.bytes,
                "elapsed": round(time.time() - self.t0, 2),
                "limits": {"items": self.max_items, "bytes": self.max_bytes,
                           "seconds": self.max_seconds}}
