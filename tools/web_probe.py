"""tools/web_probe.py — 本地 Web UI 的端到端探针。

启动一个临时配置的 webui.py 子进程（随机端口），用真实 HTTP 请求检查：

* 首页 token 注入、静态资源、路径穿越拦截
* /api/state、/api/settings（含 gen.codec）与 token 保护
* 临时项目的列表、详情、资产、Range 文件读取
* ffmpeg 缩略图（有 ffmpeg 时）与缓存头
* SSE 首包 state / logs
* 设置写入、非法值拒绝

不跑训练/生成/爬取，也不跑自检（那些由 pytest / smoke 覆盖），所以它能在
3GB 机器上快速跑完。退出码 0 = 全部通过；失败时保留临时目录并打印服务日志。

用法：
    .venv\\Scripts\\python.exe tools\\web_probe.py
    .venv\\Scripts\\python.exe tools\\web_probe.py --keep
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import webui  # noqa: E402  （只用于探测 ffmpeg，不会拉起 Manager）

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII=")
STL = """solid probe
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
endloop
endfacet
endsolid probe
"""


class Probe:
    def __init__(self, keep: bool = False):
        self.keep = keep
        self.results: list[tuple[str, bool | None, str]] = []
        self.proc: subprocess.Popen | None = None
        self.log_handle = None
        self.tmp: Path | None = None
        self.base = ""
        self.token = ""
        self.movie_ok = False

    # ---- reporting

    def check(self, name: str, fn) -> None:
        t0 = time.time()
        try:
            detail = fn() or ""
            self.results.append((name, True, str(detail)))
            print(f"[PASS] {name}" + (f" · {detail}" if detail else ""))
        except Exception as e:  # noqa: BLE001
            detail = f"{type(e).__name__}: {e}"
            self.results.append((name, False, detail))
            print(f"[FAIL] {name} · {detail}")
        finally:
            dt = time.time() - t0
            if dt > 5:
                print(f"       （{dt:.1f}s）")

    def skip(self, name: str, why: str) -> None:
        self.results.append((name, None, why))
        print(f"[SKIP] {name} · {why}")

    # ---- HTTP

    def req(self, path: str, method: str = "GET", body: dict | None = None,
            headers: dict[str, str] | None = None,
            timeout: float = 20.0):
        data = None
        hdrs = dict(headers or {})
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(self.base + path, data=data,
                                     method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def get_json(self, path: str) -> tuple[int, dict]:
        status, _, body = self.req(path)
        try:
            return status, json.loads(body)
        except json.JSONDecodeError as e:
            raise AssertionError(f"{path} 返回非 JSON（{status}）：{body[:200]!r}") from e

    def auth(self) -> dict[str, str]:
        return {"X-Nodus-Token": self.token}

    def post_json(self, path: str, body: dict, auth: bool = True):
        headers = self.auth() if auth else {}
        status, hdrs, raw = self.req(path, "POST", body, headers)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw": raw.decode("utf-8", "replace")}
        return status, hdrs, data

    # ---- setup

    def setup(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="nodus-webprobe-"))
        dirs = {name: self.tmp / name
                for name in ("data", "weights", "projects", "logs")}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        cfg = {
            "data_dir": str(dirs["data"]),
            "weights_dir": str(dirs["weights"]),
            "projects_dir": str(dirs["projects"]),
            "logs_dir": str(dirs["logs"]),
            "gen": {"fps": 10, "resolution": [320, 180],
                    "render_res": [320, 180], "max_tier": "1080p"},
            "train": {"num_workers": 0, "batch_size": 1},
            "system": {"mem_limit_gb": 0, "max_workers": 0},
        }
        cfg_path = self.tmp / "cfg.yaml"
        import yaml
        cfg_path.write_text(
            "# tools/web_probe.py 临时配置\n" +
            yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
            encoding="utf-8")

        proj = dirs["projects"] / "probe-film"
        (proj / "output").mkdir(parents=True)
        (proj / "assets" / "chars").mkdir(parents=True)
        (proj / "raw_script.txt").write_text(
            "probe script: 港口的夜与一盏灯。\n", encoding="utf-8")
        (proj / "script_optimized.json").write_text(
            json.dumps({"scenes": [{"desc": "港口"}]}, ensure_ascii=False),
            encoding="utf-8")
        (proj / "assets" / "notes.txt").write_text(
            "web probe asset\n", encoding="utf-8")
        (proj / "assets" / "scene.stl").write_text(STL, encoding="utf-8")
        (proj / "assets" / "chars" / "pixel.png").write_bytes(PNG)

        assets = dirs["data"] / "assets"
        raw = dirs["data"] / "raw"
        assets.mkdir(parents=True, exist_ok=True)
        raw.mkdir(parents=True, exist_ok=True)
        (assets / "crawl.png").write_bytes(PNG)

        ff = webui._ffmpeg_bin()
        if ff:
            movie = proj / "output" / "movie.mp4"
            cmd = [ff, "-nostdin", "-loglevel", "error", "-y",
                   "-f", "lavfi", "-i", "color=c=black:s=320x180:d=1:r=10",
                   "-c:v", "libx264", "-preset", "ultrafast",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   str(movie)]
            p = subprocess.run(cmd, capture_output=True, timeout=90,
                               creationflags=0x08000000 if os.name == "nt" else 0)
            self.movie_ok = p.returncode == 0 and movie.exists() and movie.stat().st_size > 0
            if self.movie_ok:
                (raw / "sample.mp4").write_bytes(movie.read_bytes())
            else:
                print("[warn] ffmpeg 未能生成测试视频："
                      + p.stderr.decode("utf-8", "replace")[:300])
        else:
            print("[warn] 未找到 ffmpeg，跳过视频/缩略图检查")

        self.log_path = self.tmp / "server.log"
        self.log_handle = open(self.log_path, "w", encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
                   NODUS_NO_BROWSER="1")
        flags = 0
        if os.name == "nt":
            flags = 0x00000008 | 0x00000200 | 0x08000000
        self.proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", str(ROOT / "webui.py"),
             "--cfg", str(cfg_path), "--port", "0", "--no-browser"],
            cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
            stdout=self.log_handle, stderr=subprocess.STDOUT,
            creationflags=flags, close_fds=True)

        deadline = time.time() + 40
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"webui.py 提前退出（{self.proc.returncode}）：\n"
                    + self.server_log()[-2000:])
            text = self.server_log()
            m = re.search(r"控制台：(http://127\.0\.0\.1:(\d+)/)", text)
            if m:
                self.base = m.group(1).rstrip("/")
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("webui.py 40s 内未打印监听地址：\n"
                               + self.server_log()[-2000:])

        status, _, body = self.req("/")
        assert status == 200, f"首页 HTTP {status}"
        html = body.decode("utf-8", "replace")
        m = re.search(r'name="nodus-token" content="([^"]+)"', html)
        assert m, "首页缺少 nodus-token meta"
        self.token = m.group(1)

    def server_log(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def cleanup(self) -> None:
        # 先请求优雅退出，失败再整棵进程树 taskkill。
        try:
            if self.base and self.token:
                self.post_json("/api/shutdown", {})
        except Exception:
            pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(self.proc.pid),
                                    "/T", "/F"], capture_output=True, timeout=20)
                else:
                    self.proc.kill()
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except OSError:
                pass
        if self.tmp is not None:
            if self.keep or any(ok is False for _, ok, _ in self.results):
                print(f"[info] 临时目录保留：{self.tmp}")
            else:
                shutil.rmtree(self.tmp, ignore_errors=True)

    # ---- checks

    def run_checks(self) -> None:
        def index():
            status, headers, body = self.req("/")
            assert status == 200
            html = body.decode("utf-8")
            assert self.token in html
            assert "default-src 'self'" in headers.get("Content-Security-Policy", "")
            assert headers.get("X-Frame-Options") == "DENY"
            return "token + CSP"

        def static():
            status, headers, body = self.req("/static/app.js")
            assert status == 200
            assert "text/javascript" in headers.get("Content-Type", "")
            assert b"NodusWeb" in body
            status, _, _ = self.req("/static/stl.js")
            assert status == 200
            for path in ("/static/../webui.py", "/static/%2e%2e/webui.py"):
                conn = http.client.HTTPConnection(self.base.split("//")[1], timeout=5)
                try:
                    conn.request("GET", path)
                    r = conn.getresponse()
                    assert r.status == 404, f"{path} -> {r.status}"
                    r.read()
                finally:
                    conn.close()
            return "app.js/stl.js + traversal blocked"

        def state():
            status, data = self.get_json("/api/state")
            assert status == 200 and data.get("ok"), data
            assert data.get("version") == "v15"
            assert "memory" in data and "gen" in data and "review" in data
            assert self.token not in json.dumps(data)
            return f"version {data.get('version')}"

        def settings_get():
            status, data = self.get_json("/api/settings")
            assert status == 200 and data.get("ok"), data
            keys = {f["key"] for f in data.get("fields", [])}
            assert "gen.codec" in keys
            assert data["values"].get("gen.codec") == "h264"
            return f"{len(keys)} fields"

        def settings_auth():
            status, _, data = self.post_json(
                "/api/settings", {"patch": {"gen.fps": 12}}, auth=False)
            assert status == 403 and not data.get("ok"), (status, data)
            status, _, data = self.post_json(
                "/api/settings", {"patch": {"gen.fps": 12}})
            assert status == 200 and data.get("ok"), (status, data)
            assert data["values"]["gen.fps"] == 12
            status, _, data = self.post_json(
                "/api/settings", {"patch": {"gen.codec": "av1"}})
            assert status == 400 and not data.get("ok"), (status, data)
            status, data = self.get_json("/api/settings")
            assert data["values"]["gen.codec"] == "h264"
            assert data["values"]["gen.fps"] == 12
            return "token required; invalid codec rejected"

        def projects():
            status, data = self.get_json("/api/projects?force=1")
            assert status == 200 and data.get("ok"), data
            items = data.get("items") or []
            one = next((x for x in items if x.get("name") == "probe-film"), None)
            assert one, items
            assert one.get("script_preview")
            if self.movie_ok:
                assert one.get("movie_size", 0) > 0, one
            return f"{len(items)} project(s)"

        def detail():
            status, data = self.get_json("/api/project?name=probe-film")
            assert status == 200 and data.get("ok"), data
            assert "probe script" in data.get("script", "")
            names = {a.get("name") for a in data.get("assets", [])}
            assert {"notes.txt", "scene.stl", "pixel.png"} <= names, names
            if self.movie_ok:
                assert data.get("movie"), data
            return f"{len(names)} assets"

        def assets():
            status, data = self.get_json(
                "/api/assets?scope=project&project=probe-film&force=1")
            assert status == 200 and data.get("ok"), data
            project_names = {a.get("name") for a in data.get("items", [])}
            assert {"notes.txt", "scene.stl", "pixel.png"} <= project_names, project_names
            status, data = self.get_json("/api/assets?scope=data&force=1")
            data_names = {a.get("name") for a in data.get("items", [])}
            assert "crawl.png" in data_names, data_names
            return f"project {len(project_names)} · data {len(data_names)}"

        def file_range():
            png = self.tmp / "projects" / "probe-film" / "assets" / "chars" / "pixel.png"
            q = urllib.parse.quote(str(png), safe="")
            status, headers, body = self.req(
                f"/api/file?path={q}", headers={"Range": "bytes=0-7"})
            assert status == 206, status
            assert headers.get("Content-Range", "").startswith("bytes 0-7/")
            assert len(body) == 8
            assert headers.get("Content-Type", "").startswith("image/png")
            if self.movie_ok:
                movie = self.tmp / "projects" / "probe-film" / "output" / "movie.mp4"
                q = urllib.parse.quote(str(movie), safe="")
                status, headers, body = self.req(f"/api/file?path={q}")
                assert status == 200 and len(body) > 100
                assert headers.get("Content-Type") == "video/mp4"
            return "206 + content-type"

        def thumb():
            if not self.movie_ok:
                return "movie missing"
            movie = self.tmp / "projects" / "probe-film" / "output" / "movie.mp4"
            q = urllib.parse.quote(str(movie), safe="")
            status, headers, body = self.req(f"/api/thumb?path={q}&t=0.2")
            assert status == 200, status
            assert headers.get("Content-Type", "").startswith("image/jpeg")
            assert "max-age=300" in headers.get("Cache-Control", "")
            assert body.startswith(b"\xff\xd8") and len(body) > 100
            return f"{len(body)} bytes"

        def crawl_loss():
            status, data = self.get_json("/api/crawl?force=1")
            assert status == 200 and data.get("ok"), data
            assert isinstance(data.get("report"), dict)
            status, data = self.get_json("/api/loss?since=0")
            assert status == 200 and data.get("ok"), data
            return "crawl/loss"

        def review_empty():
            status, _, data = self.post_json(
                "/api/review", {"request_id": "none", "action": "approve"})
            assert status == 409, (status, data)
            return "409 without pending"

        def sse():
            host = self.base.split("//", 1)[1]
            conn = http.client.HTTPConnection(host, timeout=15)
            try:
                conn.request("GET", "/api/events")
                r = conn.getresponse()
                assert r.status == 200, r.status
                assert r.getheader("Content-Type", "").startswith("text/event-stream")
                first = r.fp.readline().decode("utf-8", "replace")
                assert first.strip() == "retry: 2000", first
                events: list[str] = []
                state_ok = False
                logs_ok = False
                event, data_lines = "", []
                deadline = time.time() + 12
                while time.time() < deadline and not (state_ok and logs_ok):
                    line = r.fp.readline().decode("utf-8", "replace")
                    if not line:
                        break
                    line = line.rstrip("\r\n")
                    if line.startswith("event:"):
                        event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line.split(":", 1)[1].lstrip())
                    elif line == "" and event:
                        events.append(event)
                        if event == "state":
                            payload = json.loads("\n".join(data_lines))
                            state_ok = bool(payload.get("ok"))
                        elif event == "logs":
                            payload = json.loads("\n".join(data_lines))
                            logs_ok = isinstance(payload, list) and bool(payload)
                        event, data_lines = "", []
                assert state_ok, f"未收到 state：{events}"
                assert logs_ok, f"未收到 logs：{events}"
                return f"state + logs ({len(events)} events)"
            finally:
                conn.close()

        self.check("首页 / token / CSP", index)
        self.check("静态资源 / 路径穿越", static)
        self.check("状态快照", state)
        self.check("设置读取 / gen.codec", settings_get)
        self.check("设置写入 / token / 非法值", settings_auth)
        self.check("项目列表", projects)
        self.check("项目详情 / 资产", detail)
        self.check("资产库 / 抓取素材", assets)
        self.check("文件 Range / MIME", file_range)
        if self.movie_ok:
            self.check("缩略图 / 缓存头", thumb)
        else:
            self.skip("缩略图 / 缓存头", "没有可用的测试视频")
        self.check("爬取报告 / loss", crawl_loss)
        self.check("审阅空队列 409", review_empty)
        self.check("SSE state/logs", sse)

    def summary(self) -> int:
        passed = sum(1 for _, ok, _ in self.results if ok is True)
        failed = sum(1 for _, ok, _ in self.results if ok is False)
        skipped = sum(1 for _, ok, _ in self.results if ok is None)
        print(f"\nWeb 探针：{passed} 通过 · {failed} 失败 · {skipped} 跳过")
        if failed:
            print("服务日志末尾：")
            print("\n".join(self.server_log().splitlines()[-30:]))
            return 1
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nodus Web UI 端到端探针")
    ap.add_argument("--keep", action="store_true", help="保留临时目录")
    args = ap.parse_args(argv)
    probe = Probe(keep=args.keep)
    try:
        probe.setup()
        print(f"Web 探针 · {probe.base} · 临时目录 {probe.tmp}")
        probe.run_checks()
        return probe.summary()
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] 探针初始化失败：{type(e).__name__}: {e}")
        print("\n".join(probe.server_log().splitlines()[-40:]))
        return 1
    finally:
        probe.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
