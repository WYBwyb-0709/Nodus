"""tests/test_gates.py — 审阅门禁（C1–C3、E21、E22、J4、A11）。"""
from __future__ import annotations

import threading
import time

import pytest

from gates import (DEFAULT_REVIEW_STAGES, REPLY_KEY, REVIEW_STAGES, GateKeeper,
                   ReviewGate, is_known_stage, normalize_stages)


class FakeQ:
    def __init__(self) -> None:
        self.msgs: list = []

    def put(self, m) -> None:
        self.msgs.append(m)


def test_review_registry_complete() -> None:
    for key in ("script", "assets", "layout", "shots", "keyframes", "interp",
                "sr", "color", "audio", "segment", "final"):
        assert key in REVIEW_STAGES and is_known_stage(key)
    assert len(REVIEW_STAGES) >= 11
    assert DEFAULT_REVIEW_STAGES == ["script", "assets", "final"]


def test_normalize_stages() -> None:
    assert normalize_stages(["final", "bogus", "final", "script"]) == ["script", "final"]
    assert normalize_stages(None) == []


def test_stage_selection_semantics() -> None:
    # None -> 用 cfg；[] -> 全自动；列表 -> 用列表
    gk = GateKeeper(FakeQ(), {"review_stages": None, "gui_attached": True},
                    cfg_stages=["assets"])
    assert gk.enabled_stages == {"assets"}
    gk2 = GateKeeper(FakeQ(), {"review_stages": [], "gui_attached": True},
                     cfg_stages=["assets"])
    assert gk2.enabled_stages == set()
    gk3 = GateKeeper(FakeQ(), {"review_stages": ["sr", "nope"], "gui_attached": True})
    assert gk3.enabled_stages == {"sr"}


def test_disabled_stage_passes_through() -> None:
    gk = GateKeeper(FakeQ(), {"review_stages": ["script"], "gui_attached": True})
    assert gk.check("assets", {"kind": "text", "text": "x"}, artifact=42) == 42
    assert gk.claim_once("assets") is False
    assert gk.claim_once("script") is True
    assert gk.claim_once("script") is False


def test_unknown_stage_raises() -> None:
    gk = GateKeeper(FakeQ(), {"review_stages": ["script"], "gui_attached": True})
    with pytest.raises(KeyError):
        gk.gate("nope")


def test_headless_fallback_sets_timeout() -> None:
    """A11：无 GUI + 无限等待 = 死锁，必须自动降级为超时放行。"""
    shared = {"review_stages": ["script"], "review_timeout_s": 0.0,
              "gui_attached": False, "review_timeout_default": 7.0}
    q = FakeQ()
    GateKeeper(q, shared)
    assert shared["review_timeout_s"] == 7.0
    assert any("未检测到 GUI" in m.payload["text"] for m in q.msgs)


def test_gui_attached_no_forced_timeout() -> None:
    shared = {"review_stages": ["script"], "review_timeout_s": 0.0,
              "gui_attached": True}
    GateKeeper(FakeQ(), shared)
    assert shared["review_timeout_s"] == 0.0


def test_approve_and_reject_roundtrip(monkeypatch) -> None:
    shared = {"review_stages": ["script"], "review_timeout_s": 0.0,
              "gui_attached": True}
    gk = GateKeeper(FakeQ(), shared)
    retries: list[str] = []

    def user() -> None:
        for _ in range(200):                      # 等请求发布
            if shared.get("review_request_id"):
                break
            time.sleep(0.01)
        ReviewGate.respond(shared, shared["review_request_id"], False, feedback="重来")
        for _ in range(200):
            if shared.get("review_request_id") != shared.get("review_response_id"):
                break
            time.sleep(0.01)
        ReviewGate.respond(shared, shared["review_request_id"], True, edited={"v": 2})

    threading.Thread(target=user, daemon=True).start()
    out = gk.check("script", {"kind": "json", "text": "{}"}, artifact={"v": 1},
                   on_retry=lambda fb: (retries.append(fb), {"v": 9})[1])
    assert retries == ["重来"]
    assert out == {"v": 2}
    assert REPLY_KEY in shared                # 单键原子回复（C2/C3）


def test_timeout_auto_approve() -> None:
    shared = {"review_stages": ["segment"], "review_timeout_s": 0.2,
              "gui_attached": True}
    gk = GateKeeper(FakeQ(), shared)
    t0 = time.time()
    out = gk.check("segment", {"kind": "text", "text": ""}, artifact="keep")
    assert time.time() - t0 >= 0.15
    assert out == "keep"


def test_plain_dict_shared_without_lock() -> None:
    """t_gates 传的是普通 dict（没有 _lock），必须能正常工作。"""
    shared = {"review_stages": [], "review_timeout_s": 0.0}
    gk = GateKeeper(FakeQ(), shared)
    assert gk.check("final", {"kind": "text", "text": "x"}, artifact=1) == 1
