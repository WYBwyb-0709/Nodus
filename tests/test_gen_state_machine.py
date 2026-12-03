"""tests/test_gen_state_machine.py — 生成状态机 P0 回归。

覆盖：
* 暂停不封装、不发 MOVIE_DONE，改发 GEN_PAUSED；
* 断点续生成从检查点帧推导段号，旧分段不覆盖且编号连续（缺段/断号报错）；
* 渲染循环里的停止请求能及时退出；
* 帧数不匹配时报错且不推进世界帧；
* Web UI 停止只发 abort（不与暂停混同）、非 force 有超时升级；
* 并发审阅回复不会清掉新到的 REVIEW_REQUEST。
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

import gen
import ipc
import webui
from gates import REPLY_KEY, REVIEW_STAGES


class FakeGates:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def check(self, stage, preview, artifact=None, on_retry=None):
        self.calls.append((stage, preview, artifact))
        return artifact


class FakeWorld:
    def __init__(self, frame: int = 0) -> None:
        self.frame = frame


def make_pipeline(tmp_path: Path, project: str = "p", shared=None,
                  gates=None) -> gen.GenerationPipeline:
    p = object.__new__(gen.GenerationPipeline)
    p.shared = shared if shared is not None else {}
    p.logq = queue.Queue()
    p.project_dir = tmp_path / project
    (p.project_dir / "output").mkdir(parents=True, exist_ok=True)
    (p.project_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    p.device = "cpu"
    p.paused = False
    p.aborted = False
    p.gates = gates or FakeGates()
    return p


def make_plan() -> SimpleNamespace:
    return SimpleNamespace(tier="1080p", render_res=(16, 9),
                           target_res=(16, 9), sr_stages=1)


def events_of(pipeline, kind: str) -> list:
    out = []
    while True:
        try:
            msg = pipeline.logq.get_nowait()
        except queue.Empty:
            break
        if msg.kind == kind:
            out.append(msg)
    return out


@pytest.fixture(autouse=True)
def _no_real_checkpoint(monkeypatch):
    """_render_loop 里的检查点落盘换成 no-op，测试不依赖 world 的 pickle 细节。"""
    import world
    monkeypatch.setattr(world, "save_world_checkpoint", lambda *a, **k: None)


# ---------------------------------------------------------------- 暂停语义


def test_pause_emits_gen_paused_without_render(tmp_path: Path) -> None:
    p = make_pipeline(tmp_path, shared={"gen_pause": True})
    world = FakeWorld(0)

    def render_one(*args) -> None:
        pytest.fail("暂停后不应继续渲染")

    out = p._render_loop(world, None, [make_plan()], 1, 10, 10,
                         p.project_dir / "checkpoints", 10, 10**9, 0, [],
                         render_one)
    assert out == []
    assert p.paused is True
    assert world.frame == 0
    paused = events_of(p, gen.GEN_PAUSED)
    assert paused and paused[0].payload["segments"] == 0
    assert paused[0].payload["frame"] == 0


def test_pause_run_skips_audio_concat_and_movie_done(tmp_path: Path,
                                                     monkeypatch) -> None:
    """P0：暂停后 run() 不能再做音频/concat，也不能发 MOVIE_DONE。"""
    seg = tmp_path / "p" / "output" / "seg_000.mp4"
    p = make_pipeline(tmp_path)
    p.cfg = SimpleNamespace(gen={"style": "写实"})
    p.shared["gen_resume_from"] = ""
    world = FakeWorld(0)

    p.optimize_script = lambda raw: {"scenes": []}
    p.generate_assets = lambda script: None
    p.build_world = lambda script: (world, None)

    def render_segments(w, memory, script):
        # 走真实的 _render_loop：进入循环即检测到暂停，写入 GEN_PAUSED
        def render_one(*args):
            pytest.fail("暂停后不应渲染")
        return p._render_loop(w, memory, [make_plan()], 1, 10, 10,
                              p.project_dir / "checkpoints", 10, 10**9, 0, [],
                              render_one)

    p.render_segments = render_segments
    p.synthesize_audio = lambda *a, **k: pytest.fail("暂停后不应合成音频")
    monkeypatch.setattr(gen, "concat_mp4", lambda *a, **k: pytest.fail(
        "暂停后不应封装成片"))
    p.shared["gen_pause"] = True

    out = p.run("剧本")
    assert out == p.project_dir / "output" / "movie.mp4"
    paused = events_of(p, gen.GEN_PAUSED)
    assert paused, "必须发出 GEN_PAUSED 事件"
    assert not events_of(p, ipc.Event.MOVIE_DONE.value), "暂停不得发送 MOVIE_DONE"
    assert not seg.exists()


# ---------------------------------------------------------------- 断点续生成


def test_resume_segment_index_from_world_frame() -> None:
    assert gen.GenerationPipeline._resume_segment_index(FakeWorld(0), 10) == 0
    assert gen.GenerationPipeline._resume_segment_index(FakeWorld(20), 10) == 2
    assert gen.GenerationPipeline._resume_segment_index(FakeWorld(25), 10) == 2
    with pytest.raises(ValueError):
        gen.GenerationPipeline._resume_segment_index(FakeWorld(1), 0)


def test_segment_prefix_rejects_missing_and_gap(tmp_path: Path) -> None:
    p = make_pipeline(tmp_path)
    out = p.project_dir / "output"
    (out / "seg_000.mp4").write_bytes(b"a")
    (out / "seg_002.mp4").write_bytes(b"c")
    with pytest.raises(RuntimeError) as ei:
        p._segment_prefix(3)
    assert "seg_001.mp4" in str(ei.value)

    empty = make_pipeline(tmp_path / "empty")
    with pytest.raises(RuntimeError):
        empty._segment_prefix(1)          # 完全没有任何分段却要恢复

    (out / "seg_001.mp4").write_bytes(b"b")
    assert [x.name for x in p._segment_prefix(3)] == [
        "seg_000.mp4", "seg_001.mp4", "seg_002.mp4"]


def test_resume_continues_numbering_without_overwriting(tmp_path: Path) -> None:
    p = make_pipeline(tmp_path)
    out = p.project_dir / "output"
    (out / "seg_000.mp4").write_bytes(b"old0")
    (out / "seg_001.mp4").write_bytes(b"old1")
    world = FakeWorld(20)
    start_idx = p._resume_segment_index(world, 10)
    segments = p._segment_prefix(start_idx)
    assert start_idx == 2

    def render_one(seg_path, start, end, plan, prw, prh, target_res) -> None:
        Path(seg_path).write_bytes(f"new{start_idx}".encode())

    res = p._render_loop(world, None, [make_plan()], 1, 10, 30,
                         p.project_dir / "checkpoints", 10, 10**9,
                         start_idx, list(segments), render_one)
    assert [x.name for x in res] == ["seg_000.mp4", "seg_001.mp4", "seg_002.mp4"]
    assert (out / "seg_000.mp4").read_bytes() == b"old0"
    assert (out / "seg_001.mp4").read_bytes() == b"old1"
    assert (out / "seg_002.mp4").read_bytes() == b"new2"
    assert world.frame == 30


def test_resume_gap_stops_before_render(tmp_path: Path) -> None:
    p = make_pipeline(tmp_path)
    out = p.project_dir / "output"
    (out / "seg_000.mp4").write_bytes(b"a")
    (out / "seg_002.mp4").write_bytes(b"c")
    world = FakeWorld(30)                    # 期望 3 个已完成分段

    # 生产路径：先由 world.frame 推导段号，再扫描已有分段；缺段在渲染前报错
    start_idx = p._resume_segment_index(world, 10)
    with pytest.raises(RuntimeError) as ei:
        p._segment_prefix(start_idx)
    assert "seg_001.mp4" in str(ei.value)
    assert not (out / "seg_003.mp4").exists()


# ---------------------------------------------------------------- 停止


def test_abort_exits_render_loop_before_segment(tmp_path: Path) -> None:
    p = make_pipeline(tmp_path, shared={"gen_abort": True})

    def render_one(*args) -> None:
        pytest.fail("停止后不应继续渲染")

    with pytest.raises(gen.GenerationAborted):
        p._render_loop(FakeWorld(0), None, [make_plan()], 1, 10, 10,
                       p.project_dir / "checkpoints", 10, 10**9, 0, [],
                       render_one)
    assert p.aborted is True


def test_abort_during_frame_stream_is_prompt(tmp_path: Path) -> None:
    shared = {"gen_abort": False}
    p = make_pipeline(tmp_path, shared=shared)
    consumed = {"n": 0}

    def frames():
        for i in range(1000):
            consumed["n"] += 1
            if i == 1:
                shared["gen_abort"] = True
            yield i

    with pytest.raises(gen.GenerationAborted):
        list(p._iter_with_abort(frames(), "渲染"))
    assert consumed["n"] < 5, "停止应在下一帧内生效，而不是等整段渲染完"


# ---------------------------------------------------------------- 帧数校验


def test_frame_count_mismatch_raises_and_keeps_world_frame(tmp_path: Path,
                                                          monkeypatch) -> None:
    p = make_pipeline(tmp_path)

    def fake_encode(frames, out_path, fps, size, crf, codec="h264") -> None:
        Path(out_path).write_bytes(b"partial")
        for _ in frames:
            pass

    monkeypatch.setattr(gen, "encode_frames_to_mp4", fake_encode)
    gcfg = {"crf": 18, "codec": "h264"}

    def render_one(seg_path, start, end, plan, prw, prh, target_res) -> None:
        frames = (iter([object() for _ in range(9)]))
        p._encode_segment(frames, seg_path, end - start, target_res, 10, gcfg)

    world = FakeWorld(0)
    with pytest.raises(RuntimeError) as ei:
        p._render_loop(world, None, [make_plan()], 1, 10, 10,
                       p.project_dir / "checkpoints", 10, 10**9, 0, [],
                       render_one)
    assert "帧数不匹配" in str(ei.value)
    assert world.frame == 0, "少产帧时不得推进世界帧"
    assert not (p.project_dir / "output" / "seg_000.mp4").exists()


def test_frame_count_exact_passes(tmp_path: Path, monkeypatch) -> None:
    p = make_pipeline(tmp_path)

    def fake_encode(frames, out_path, fps, size, crf, codec="h264") -> None:
        n = 0
        for _ in frames:
            n += 1
        Path(out_path).write_bytes(b"ok")
        assert n == 10

    monkeypatch.setattr(gen, "encode_frames_to_mp4", fake_encode)
    gcfg = {"crf": 18, "codec": "h264"}
    world = FakeWorld(0)

    def render_one(seg_path, start, end, plan, prw, prh, target_res) -> None:
        p._encode_segment(iter([object() for _ in range(10)]), seg_path,
                          end - start, target_res, 10, gcfg)

    p._render_loop(world, None, [make_plan()], 1, 10, 10,
                   p.project_dir / "checkpoints", 10, 10**9, 0, [], render_one)
    assert world.frame == 10
    assert (p.project_dir / "output" / "seg_000.mp4").exists()


def test_abort_mid_encode_discards_partial_segment(tmp_path: Path,
                                                  monkeypatch) -> None:
    shared = {"gen_abort": False}
    p = make_pipeline(tmp_path, shared=shared)

    def fake_encode(frames, out_path, fps, size, crf, codec="h264") -> None:
        Path(out_path).write_bytes(b"partial")
        for _ in frames:
            pass

    monkeypatch.setattr(gen, "encode_frames_to_mp4", fake_encode)

    def frames():
        yield object()
        shared["gen_abort"] = True
        yield object()

    seg = p.project_dir / "output" / "seg_000.mp4"
    with pytest.raises(gen.GenerationAborted):
        p._encode_segment(frames(), seg, 2, (16, 9), 10,
                          {"crf": 18, "codec": "h264"})
    assert p.aborted is True
    assert not seg.exists(), "停止时半成品分段应删除，已完成旧段保持不动"


# ---------------------------------------------------------------- Web UI 停止/暂停


def _fake_controller(**attrs) -> webui.WebController:
    ctl = object.__new__(webui.WebController)
    ctl.shared = {}
    ctl.logs = []
    ctl._lock = threading.RLock()
    ctl._proc_lock = threading.RLock()
    ctl.procs = {"train": None, "gen": None, "crawl": None}
    ctl.stopping = set()
    ctl._dirty = threading.Event()
    ctl.pending_review = None
    ctl.review_history = deque(maxlen=40)
    ctl.movie_path = ""
    ctl.movie_ts = 0.0
    ctl._append_log = lambda text, *a, **k: ctl.logs.append(str(text))
    ctl._shared_set = lambda key, value: ctl.shared.__setitem__(key, value)
    for k, v in attrs.items():
        setattr(ctl, k, v)
    return ctl


def test_stop_gen_only_sets_abort_not_pause() -> None:
    ctl = _fake_controller()
    res = webui.WebController._stop(ctl, "gen", False)
    assert res["ok"] is True
    assert ctl.shared.get("gen_abort") is True
    assert "gen_pause" not in ctl.shared, "停止不能同时发暂停（语义混同）"


class _AliveProc:
    def __init__(self) -> None:
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    def join(self, timeout=None) -> None:
        return None


def test_non_force_stop_schedules_escalation() -> None:
    ctl = _fake_controller()
    proc = _AliveProc()
    ctl.procs["gen"] = proc
    escalated: list = []
    ctl._escalate_stop = lambda kind, p: escalated.append((kind, p))
    webui.WebController._stop(ctl, "gen", False)
    for _ in range(50):
        if escalated:
            break
        time.sleep(0.01)
    assert escalated == [("gen", proc)], "非 force 停止必须有超时升级路径"


def test_gen_paused_event_does_not_mark_complete() -> None:
    ctl = _fake_controller()
    progress: list[float] = []
    ctl._shared_set = lambda key, value: (
        progress.append(float(value)) if key == "gen_progress" else None)
    webui.WebController._handle(
        ctl, ipc.Message(kind=gen.GEN_PAUSED,
                         payload={"frame": 50, "segments": 2}))
    assert progress == [], "暂停不得把进度置为 1.0"
    assert any("已暂停" in t for t in ctl.logs)
    assert ctl.pending_review is None


def test_movie_done_still_sets_progress_one() -> None:
    ctl = _fake_controller()
    progress: list[float] = []
    ctl._shared_set = lambda key, value: (
        progress.append(float(value)) if key == "gen_progress" else None)
    webui.WebController._handle(
        ctl, ipc.Message(kind=ipc.Event.MOVIE_DONE.value,
                         payload={"path": "movie.mp4"}))
    assert progress == [1.0]
    assert ctl.movie_path == "movie.mp4"


# ---------------------------------------------------------------- 并发审阅


def test_respond_review_keeps_newer_pending_request(monkeypatch) -> None:
    """写回复期间新到的 REVIEW_REQUEST 不能被旧回复的清理逻辑清掉。"""
    ctl = _fake_controller()
    ctl.pending_review = {"request_id": "r1", "stage": "script", "round": 1}
    injected: list[str] = []

    def fake_respond(shared, request_id, approved, edited=None, feedback=""):
        # 模拟生成进程在“写回复”与“清 pending”之间投递了下一轮请求
        ctl._handle(ipc.Message(
            kind=ipc.Event.REVIEW_REQUEST.value,
            payload={"request_id": "r2", "stage": "assets", "round": 1,
                     "preview": {"kind": "text", "text": "assets"}}))
        injected.append(request_id)
        shared[REPLY_KEY] = (str(request_id), bool(approved), edited, feedback or "")

    monkeypatch.setattr(webui.ReviewGate, "respond", staticmethod(fake_respond))

    res = webui.WebController.respond_review(ctl, "r1", "approve")
    assert res["ok"] is True
    assert injected == ["r1"]
    assert ctl.pending_review is not None
    assert ctl.pending_review["request_id"] == "r2", "新请求被错误清空"
    assert ctl.shared[REPLY_KEY][0] == "r1"


def test_respond_review_clears_matching_request(monkeypatch) -> None:
    ctl = _fake_controller()
    ctl.pending_review = {"request_id": "r1", "stage": "script", "round": 1}

    def fake_respond(shared, request_id, approved, edited=None, feedback=""):
        shared[REPLY_KEY] = (str(request_id), bool(approved), edited, feedback or "")

    monkeypatch.setattr(webui.ReviewGate, "respond", staticmethod(fake_respond))
    webui.WebController.respond_review(ctl, "r1", "approve")
    assert ctl.pending_review is None
    assert ctl.review_history[0]["stage"] == "script"
    assert ctl.review_history[0]["action"] == "approve"
    assert ctl.review_history[0]["label"] == REVIEW_STAGES["script"]
