"""tests/test_webui.py — Web UI 的纯函数、设置契约与 HTTP 行为。

这里刻意不实例化 `WebController`：它的构造函数会拉起 multiprocessing.Manager，
在 3GB 机器上不适合每个用例都来一遍。HTTP 层用 duck-typed 的假控制器，真实
控制器的方法（safe_file / save_settings / open_target）则用 `object.__new__`
直接调用，覆盖逻辑而不启动子进程。
"""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

import webui
from cfg import DEFAULTS, load_cfg


# ---------------------------------------------------------------- 小工具


def _settings_ctl(tmp_path: Path):
    """不启动 Manager 的控制器壳，只够 save_settings/settings_payload 用。"""
    ctl = object.__new__(webui.WebController)
    ctl.cfg_path = str(tmp_path / "cfg.yaml")
    ctl.cfg = load_cfg(ctl.cfg_path)
    ctl._shared_set = lambda key, value: None
    ctl._append_log = lambda *args, **kwargs: None
    return ctl


def _safe_ctl(root: Path):
    ctl = object.__new__(webui.WebController)
    ctl._allowed_roots = lambda: [root.resolve()]
    return ctl


def _http(addr: str, path: str, method: str = "GET",
          body: bytes | dict | None = None,
          headers: dict[str, str] | None = None):
    data = None
    if isinstance(body, dict):
        data = json.dumps(body).encode("utf-8")
    elif isinstance(body, bytes):
        data = body
    req = urllib.request.Request(
        f"http://{addr}{path}", data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


class FakeCtl:
    """Handler 需要的全部控制器表面；文件只允许临时根目录。"""

    def __init__(self, root: Path):
        self.root = (root / "root").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.token = "test-token-abc"
        self.cfg_path = str(self.root / "cfg.yaml")
        self.host, self.port, self.httpd = "127.0.0.1", 0, None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._dirty = threading.Event()
        self._sse_slots = threading.BoundedSemaphore(webui.MAX_SSE_CLIENTS)
        self.log_seq = 2
        now = time.time()
        self.logs = [
            {"seq": 1, "ts": now, "source": "web", "level": "info", "text": "one"},
            {"seq": 2, "ts": now, "source": "web", "level": "info", "text": "two"},
        ]
        self.calls: list[str] = []
        self.review: dict | None = None
        self.shutdown_requested = False
        self.file = self.root / "clip.mp4"
        self.file.write_bytes(b"0123456789abcdef")
        self.jpg = self.root / "thumb.jpg"
        self.jpg.write_bytes(b"\xff\xd8fakejpeg")

    def _allowed_roots(self):
        return [self.root]

    def safe_file(self, raw: str) -> Path:
        return webui.WebController.safe_file(self, raw)

    def thumb(self, raw: str, t: float = 0.8) -> Path | None:
        return self.jpg if raw else None

    def state(self) -> dict:
        return {"ok": True, "version": "v15", "server_time": time.time(),
                "gen": {"movie": "", "assets": []}, "projects": [],
                "logs": {"seq": self.log_seq, "count": len(self.logs)},
                "memory": {"known": False}, "procs": {}}

    def projects(self, force: bool = False) -> list:
        return [{"name": "fake-film", "movie": "", "assets": 0}]

    def project_detail(self, name: str) -> dict:
        return {"ok": True, "name": name, "script": "fake", "assets": []}

    def assets_list(self, **kwargs) -> dict:
        return {"ok": True, "items": [{"name": "clip.mp4", "kind": "video"}]}

    def crawl_report(self, force: bool = True) -> dict:
        return {"downloads": 0}

    def loss_payload(self, since: int = 0) -> dict:
        return {"ok": True, "items": {}, "seq": 0}

    def settings_payload(self) -> dict:
        return {"ok": True, "fields": [], "values": {"gen.codec": "h264"}}

    def start_check(self) -> dict:
        self.calls.append("start_check")
        return {"ok": True, "running": True}

    def release_memory(self) -> dict:
        self.calls.append("release_memory")
        return {"ok": True, "freed": 0}

    def import_script(self, data: bytes, filename: str) -> dict:
        return {"ok": True, "name": filename, "chars": len(data)}

    def start_training(self, force: bool = False) -> dict:
        return {"ok": True, "kind": "train"}

    def stop_training(self, force: bool = False) -> dict:
        return {"ok": True, "kind": "train", "stopped": True}

    def start_generation(self, **kwargs) -> dict:
        return {"ok": True, "kind": "gen"}

    def pause_generation(self) -> dict:
        return {"ok": True, "paused": True}

    def resume_generation(self, project: str = "", force: bool = False) -> dict:
        return {"ok": True, "kind": "gen"}

    def stop_generation(self, force: bool = False) -> dict:
        return {"ok": True, "kind": "gen", "stopped": True}

    def start_crawl(self, *args, **kwargs) -> dict:
        return {"ok": True, "kind": "crawl"}

    def stop_crawl(self, force: bool = False) -> dict:
        return {"ok": True, "kind": "crawl", "stopped": True}

    def respond_review(self, request_id: str, action: str, edited, feedback: str) -> dict:
        self.review = {"request_id": request_id, "action": action,
                       "edited": edited, "feedback": feedback}
        return {"ok": True, "request_id": request_id}

    def set_review_stages(self, stages: list) -> dict:
        return {"ok": True, "stages": stages}

    def feedback(self, text: str) -> dict:
        return {"ok": True, "text": text}

    def save_settings(self, patch: dict) -> dict:
        self.calls.append("save_settings")
        return {"ok": True, "patch": patch}

    def save_yaml(self, text: str) -> dict:
        return {"ok": True, "yaml": text}

    def open_target(self, target: str) -> dict:
        self.calls.append("open:" + target)
        return {"ok": True, "path": target}

    def request_shutdown(self) -> None:
        self.shutdown_requested = True


@pytest.fixture()
def live(tmp_path: Path):
    ctl = FakeCtl(tmp_path)
    srv, port = webui.create_server(ctl, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05},
                          name="nodus-test-web", daemon=True)
    th.start()
    try:
        yield ctl, f"127.0.0.1:{port}"
    finally:
        ctl._stop.set()
        ctl._dirty.set()
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)


# ---------------------------------------------------------------- 纯函数


def test_safe_project_keeps_unicode_and_blocks_paths() -> None:
    assert webui.safe_project("  港口/夜 ") == "港口_夜"
    assert webui.safe_project("a\\b/c") == "a_b_c"
    assert "/" not in webui.safe_project("..\\..\\evil")
    assert "\\" not in webui.safe_project("..\\..\\evil")


def test_safe_project_default_and_truncation() -> None:
    assert webui.safe_project("") == "default"
    assert webui.safe_project(None) == "default"
    assert webui.safe_project("a" * 100) == "a" * 64
    assert webui.safe_project("\x00\x01bad") == "__bad"


def test_clamp_int() -> None:
    assert webui._clamp_int("12", 1, 10, 5) == 10
    assert webui._clamp_int(-3, 0, 10, 5) == 0
    assert webui._clamp_int("bad", 1, 10, 7) == 7
    assert webui._clamp_int(None, 1, 10, 7) == 7
    assert webui._clamp_int(3.9, 1, 10, 5) == 3


def test_deep_merge_copies_and_nests() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": [1]}
    out = webui._deep_merge(base, {"a": {"b": 3}})
    assert out == {"a": {"b": 3, "c": 2}, "d": [1]}
    assert out is not base and out["d"] is not base["d"]
    assert base["a"]["b"] == 1


def test_get_dotted() -> None:
    data = {"a": {"b": {"c": 4}}}
    assert webui._get_dotted(data, "a.b.c") == 4
    assert webui._get_dotted(data, "a.b.missing", "fallback") == "fallback"
    assert webui._get_dotted({}, "a.b") is None


def test_fmt_ago() -> None:
    now = time.time()
    assert webui._fmt_ago(0) == ""
    assert webui._fmt_ago(now - 5).endswith("秒前")
    assert webui._fmt_ago(now - 90) == "1 分钟前"
    assert webui._fmt_ago(now - 3700) == "1 小时前"
    assert webui._fmt_ago(now - 90000) == "1 天前"


def test_guess_mime() -> None:
    assert webui._guess_mime(Path("a.mp4")) == "video/mp4"
    assert webui._guess_mime(Path("a.stl")) == "application/octet-stream"
    assert webui._guess_mime(Path("a.js")) == "text/javascript; charset=utf-8"
    assert webui._guess_mime(Path("a.json")) == "application/json; charset=utf-8"
    assert webui._guess_mime(Path("a.unknown")) == "application/octet-stream"


def test_settings_registry_is_consistent() -> None:
    webui._build_fields()
    keys = [f["key"] for f in webui.SETTINGS_FIELDS]
    assert len(keys) >= 60
    assert len(keys) == len(set(keys))
    allowed_kinds = {"bool", "int", "float", "pair", "list_int", "list_str",
                     "style", "enum", "path", "str"}
    for f in webui.SETTINGS_FIELDS:
        assert f["kind"] in allowed_kinds
        assert webui._get_dotted(DEFAULTS, f["key"], "__missing__") != "__missing__", f["key"]
    codec = webui.FIELD_BY_KEY["gen.codec"]
    assert codec["kind"] == "enum"
    assert codec["choices"] == ["h264", "h265"]


def test_default_codec_is_browser_friendly() -> None:
    assert DEFAULTS["gen"]["codec"] == "h264"


@pytest.mark.parametrize("value,expected", [
    (True, True), (False, False), ("on", True), ("off", False),
    ("YES", True), ("0", False), (1, True), (0, False),
])
def test_coerce_bool(value, expected) -> None:
    assert webui._coerce_field(webui.FIELD_BY_KEY["system.guard"], value) is expected


@pytest.mark.parametrize("value,expected", [("24", 24), (30.0, 30), (" 7 ", 7)])
def test_coerce_int(value, expected) -> None:
    assert webui._coerce_field(webui.FIELD_BY_KEY["gen.fps"], value) == expected


@pytest.mark.parametrize("value", ["24.5", "", "abc", None, True])
def test_coerce_int_rejects_bad_values(value) -> None:
    with pytest.raises(webui.ApiError) as ei:
        webui._coerce_field(webui.FIELD_BY_KEY["gen.fps"], value)
    assert ei.value.status == 400


def test_coerce_float() -> None:
    field = webui.FIELD_BY_KEY["train.lr"]
    assert webui._coerce_field(field, "0.001") == 0.001
    with pytest.raises(webui.ApiError):
        webui._coerce_field(field, "fast")


@pytest.mark.parametrize("value,expected", [
    ("1920x1080", [1920, 1080]),
    ("1920×1080", [1920, 1080]),
    ("1920 1080", [1920, 1080]),
    ([1280, 720], [1280, 720]),
])
def test_coerce_pair(value, expected) -> None:
    assert webui._coerce_field(webui.FIELD_BY_KEY["gen.resolution"], value) == expected


@pytest.mark.parametrize("value", ["0x1080", [0, 720], [1280], "abc", None])
def test_coerce_pair_rejects_bad_values(value) -> None:
    with pytest.raises(webui.ApiError):
        webui._coerce_field(webui.FIELD_BY_KEY["gen.resolution"], value)


def test_coerce_lists() -> None:
    sr = webui.FIELD_BY_KEY["gen.sr_stages"]
    assert webui._coerce_field(sr, "4，8") == [4, 8]
    assert webui._coerce_field(sr, ["2", 4]) == [2, 4]
    with pytest.raises(webui.ApiError):
        webui._coerce_field(sr, "4, x")
    with pytest.raises(webui.ApiError):
        webui._coerce_field(sr, "")

    keys = webui.FIELD_BY_KEY["train.crawl.keywords"]
    assert webui._coerce_field(keys, "港口, 夜景") == ["港口", "夜景"]
    assert webui._coerce_field(keys, ["  ", "人物"]) == ["人物"]


def test_coerce_enum_style_path() -> None:
    assert webui._coerce_field(webui.FIELD_BY_KEY["gen.max_tier"], "8K") == "8K"
    with pytest.raises(webui.ApiError):
        webui._coerce_field(webui.FIELD_BY_KEY["gen.max_tier"], "12K")
    assert webui._coerce_field(webui.FIELD_BY_KEY["gen.style"], "写实") == "写实"
    with pytest.raises(webui.ApiError):
        webui._coerce_field(webui.FIELD_BY_KEY["gen.style"], "不存在的风格")
    assert webui._coerce_field(webui.FIELD_BY_KEY["gen.codec"], "h265") == "h265"
    with pytest.raises(webui.ApiError):
        webui._coerce_field(webui.FIELD_BY_KEY["gen.codec"], "av1")
    assert webui._coerce_field(webui.FIELD_BY_KEY["data_dir"], " ./data ") == "./data"
    with pytest.raises(webui.ApiError):
        webui._coerce_field(webui.FIELD_BY_KEY["data_dir"], "  ")


# ---------------------------------------------------------------- 控制器逻辑


def test_safe_file_allows_root_and_denies_outside(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    inside = root / "ok.txt"
    inside.write_text("ok", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("no", encoding="utf-8")
    ctl = _safe_ctl(root)

    assert webui.WebController.safe_file(ctl, str(inside)) == inside.resolve()
    with pytest.raises(webui.ApiError) as ei:
        webui.WebController.safe_file(ctl, str(outside))
    assert ei.value.status == 403
    with pytest.raises(webui.ApiError) as ei:
        webui.WebController.safe_file(ctl, str(root))
    assert ei.value.status == 404
    with pytest.raises(webui.ApiError) as ei:
        webui.WebController.safe_file(ctl, str(root / "missing.txt"))
    assert ei.value.status == 404
    with pytest.raises(webui.ApiError) as ei:
        webui.WebController.safe_file(ctl, "")
    assert ei.value.status == 400


def test_open_target_stays_inside_projects(tmp_path: Path, monkeypatch) -> None:
    ctl = object.__new__(webui.WebController)
    ctl.cfg = load_cfg()
    for key in ("data_dir", "weights_dir", "projects_dir", "logs_dir"):
        ctl.cfg.set(key, str(tmp_path / key))
    opened: list[str] = []
    if os.name == "nt":
        monkeypatch.setattr(webui.os, "startfile", lambda p: opened.append(str(p)),
                            raising=False)
    else:
        monkeypatch.setattr(webui.subprocess, "Popen",
                            lambda args, **kw: opened.append(str(args[-1])),
                            raising=False)

    res = webui.WebController.open_target(ctl, "project:../../evil")
    p = Path(res["path"]).resolve()
    assert p.is_relative_to((tmp_path / "projects_dir").resolve())
    assert p.name == webui.safe_project("../../evil")
    assert opened and Path(opened[-1]).resolve() == p

    res = webui.WebController.open_target(ctl, "project-output:demo")
    p = Path(res["path"]).resolve()
    assert p == (tmp_path / "projects_dir" / "demo" / "output").resolve()
    assert p.is_dir()

    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    with pytest.raises(webui.ApiError) as ei:
        webui.WebController.open_target(ctl, str(outside))
    assert ei.value.status == 400


def test_settings_payload_exposes_codec(tmp_path: Path) -> None:
    ctl = _settings_ctl(tmp_path)
    payload = webui.WebController.settings_payload(ctl)
    assert payload["ok"] is True
    assert any(f["key"] == "gen.codec" for f in payload["fields"])
    assert payload["values"]["gen.codec"] == "h264"
    assert isinstance(payload["warnings"], list)


def test_save_settings_roundtrip_and_validation(tmp_path: Path) -> None:
    ctl = _settings_ctl(tmp_path)
    res = webui.WebController.save_settings(
        ctl, {"gen.fps": "24", "gen.codec": "h265", "gen.resolution": "1280x720"})
    assert res["ok"] is True
    saved = load_cfg(ctl.cfg_path)
    assert saved.gen["fps"] == 24
    assert saved.gen["codec"] == "h265"
    assert saved.gen["resolution"] == [1280, 720]

    for patch, message in (
        ({"gen.codec": "av1"}, "允许值"),
        ({"gen.fps": 9999}, "范围"),
        ({"no.such.key": 1}, "允许列表"),
    ):
        with pytest.raises(webui.ApiError) as ei:
            webui.WebController.save_settings(ctl, patch)
        assert ei.value.status == 400
        assert message in ei.value.message
    assert load_cfg(ctl.cfg_path).gen["fps"] == 24

    with pytest.raises(webui.ApiError):
        webui.WebController.save_settings(ctl, {})


def test_save_yaml_roundtrip_and_rejects_invalid(tmp_path: Path) -> None:
    ctl = _settings_ctl(tmp_path)
    res = webui.WebController.save_yaml(
        ctl, "gen:\n  fps: 24\n  codec: h264\ntrain:\n  batch_size: 1\n")
    assert res["ok"] is True
    saved = load_cfg(ctl.cfg_path)
    assert saved.gen["fps"] == 24
    assert saved.train["batch_size"] == 1

    for text, message in (
        ("gen: [unclosed", "语法错误"),
        ("- just\n- a list\n", "顶层"),
        ("gen:\n  codec: av1\n", "允许值"),
    ):
        with pytest.raises(webui.ApiError) as ei:
            webui.WebController.save_yaml(ctl, text)
        assert ei.value.status == 400
        assert message in ei.value.message
    assert load_cfg(ctl.cfg_path).gen["fps"] == 24


# ---------------------------------------------------------------- HTTP


def test_index_injects_token_and_security_headers(live) -> None:
    ctl, addr = live
    status, headers, body = _http(addr, "/")
    assert status == 200
    html = body.decode("utf-8")
    assert 'name="nodus-token"' in html
    assert ctl.token in html
    assert headers.get("Cache-Control") == "no-store"
    csp = headers.get("Content-Security-Policy", "")
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert headers.get("X-Frame-Options") == "DENY"


def test_get_state_does_not_leak_token(live) -> None:
    ctl, addr = live
    status, _, body = _http(addr, "/api/state")
    assert status == 200
    data = json.loads(body)
    assert data["version"] == "v15"
    assert ctl.token not in body.decode("utf-8")


def test_static_assets_and_traversal(live) -> None:
    ctl, addr = live
    status, headers, body = _http(addr, "/static/app.js")
    assert status == 200
    assert headers.get("Content-Type", "").startswith("text/javascript")
    assert b"applyState" in body

    conn = http.client.HTTPConnection(addr, timeout=5)
    try:
        for path in ("/static/../webui.py", "/static/%2e%2e/webui.py"):
            conn.request("GET", path)
            r = conn.getresponse()
            assert r.status == 404, path
            r.read()
    finally:
        conn.close()

    status, _, _ = _http(addr, "/static/missing.js")
    assert status == 404


def test_post_requires_token(live) -> None:
    ctl, addr = live
    status, _, body = _http(addr, "/api/review", "POST",
                            {"request_id": "r1", "action": "approve"},
                            {"Content-Type": "application/json"})
    assert status == 403
    assert "令牌" in json.loads(body)["error"]
    assert ctl.review is None

    status, _, body = _http(addr, "/api/review", "POST",
                            {"request_id": "r1", "action": "approve"},
                            {"Content-Type": "application/json",
                             "X-Nodus-Token": "wrong"})
    assert status == 403
    assert ctl.review is None

    status, _, body = _http(addr, "/api/review", "POST",
                            {"request_id": "r1", "action": "approve"},
                            {"Content-Type": "application/json",
                             "X-Nodus-Token": ctl.token})
    assert status == 200
    assert json.loads(body)["ok"] is True
    assert ctl.review == {"request_id": "r1", "action": "approve",
                          "edited": None, "feedback": ""}


def test_post_rejects_malformed_json(live) -> None:
    ctl, addr = live
    status, _, body = _http(addr, "/api/review", "POST", b"{bad",
                            {"Content-Type": "application/json",
                             "X-Nodus-Token": ctl.token})
    assert status == 400
    assert "JSON" in json.loads(body)["error"]


def test_file_range_head_etag_and_download(live) -> None:
    ctl, addr = live
    data = ctl.file.read_bytes()
    q = urllib.parse.quote(str(ctl.file), safe="")

    status, headers, body = _http(addr, f"/api/file?path={q}")
    assert status == 200 and body == data
    assert headers.get("Accept-Ranges") == "bytes"
    etag = headers.get("ETag")
    assert etag

    status, headers, body = _http(addr, f"/api/file?path={q}",
                                  headers={"Range": "bytes=2-5"})
    assert status == 206 and body == data[2:6]
    assert headers.get("Content-Range") == f"bytes 2-5/{len(data)}"

    status, headers, body = _http(addr, f"/api/file?path={q}",
                                  headers={"Range": "bytes=-4"})
    assert status == 206 and body == data[-4:]

    status, headers, body = _http(addr, f"/api/file?path={q}", method="HEAD")
    assert status == 200 and body == b""
    assert headers.get("Content-Length") == str(len(data))

    status, headers, body = _http(addr, f"/api/file?path={q}",
                                  headers={"If-None-Match": etag})
    assert status == 304 and body == b""

    status, headers, body = _http(addr, f"/api/file?path={q}",
                                  headers={"Range": "bytes=999-1000"})
    assert status == 416
    assert headers.get("Content-Range") == f"bytes */{len(data)}"

    status, headers, body = _http(addr, f"/api/file?path={q}&download=1")
    assert status == 200
    assert "attachment" in headers.get("Content-Disposition", "")


def test_file_outside_root_is_forbidden(live, tmp_path: Path) -> None:
    _, addr = live
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")
    q = urllib.parse.quote(str(outside), safe="")
    status, _, body = _http(addr, f"/api/file?path={q}")
    assert status == 403
    assert "只允许读取" in json.loads(body)["error"]


def test_thumb_has_private_cache(live) -> None:
    ctl, addr = live
    q = urllib.parse.quote(str(ctl.file), safe="")
    status, headers, body = _http(addr, f"/api/thumb?path={q}&t=0.2")
    assert status == 200
    assert headers.get("Content-Type", "").startswith("image/jpeg")
    assert "max-age=300" in headers.get("Cache-Control", "")
    assert body == ctl.jpg.read_bytes()


def test_options_and_unknown_api(live) -> None:
    _, addr = live
    status, headers, body = _http(addr, "/api/state", "OPTIONS")
    assert status == 204 and body == b""
    assert "POST" in headers.get("Allow", "")

    status, _, body = _http(addr, "/api/nope")
    assert status == 404
    assert b"Not Found" in body

    ctl, _ = live
    status, _, body = _http(addr, "/api/nope", "POST", {},
                            {"Content-Type": "application/json",
                             "X-Nodus-Token": ctl.token})
    assert status == 404
    assert "未知 API" in body.decode("utf-8")


def test_sse_initial_state_and_logs(live) -> None:
    ctl, addr = live
    conn = http.client.HTTPConnection(addr, timeout=10)
    try:
        conn.request("GET", "/api/events")
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.getheader("Content-Type", "").startswith("text/event-stream")
        first = resp.fp.readline().decode("utf-8", "replace")
        assert first.strip() == "retry: 2000"
        events: list[str] = []
        for _ in range(60):
            line = resp.fp.readline().decode("utf-8", "replace")
            assert line, "SSE 提前结束"
            if line.startswith("event:"):
                events.append(line.split(":", 1)[1].strip())
            if "state" in events and "logs" in events:
                break
        assert "state" in events
        assert "logs" in events
    finally:
        conn.close()


def test_shutdown_requires_token_and_calls_controller(live) -> None:
    ctl, addr = live
    status, _, _ = _http(addr, "/api/shutdown", "POST", {})
    assert status == 403 and ctl.shutdown_requested is False

    status, _, body = _http(addr, "/api/shutdown", "POST", {},
                            {"Content-Type": "application/json",
                             "X-Nodus-Token": ctl.token})
    assert status == 200
    assert json.loads(body)["ok"] is True
    assert ctl.shutdown_requested is True
