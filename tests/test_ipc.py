"""tests/test_ipc.py — IPC 队列排空：区分「队列空」与「坏消息」。"""
from __future__ import annotations

import logging
import queue

from ipc import Event, Message, drain_queue


def test_gen_paused_event_matches_legacy_string() -> None:
    """gen.py 曾用字符串常量 "gen_paused" 发送；枚举值必须与其保持兼容。"""
    assert Event.GEN_PAUSED.value == "gen_paused"
    assert Event.GEN_PAUSED == "gen_paused"          # str 枚举可直接比较
    assert Message(kind=Event.GEN_PAUSED.value).kind == "gen_paused"


class _FakeQueue:
    def __init__(self, items):
        self.items = list(items)

    def get_nowait(self):
        if not self.items:
            raise queue.Empty
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_drain_queue_stops_quietly_on_empty() -> None:
    assert drain_queue(_FakeQueue([])) == []


def test_drain_queue_skips_bad_message_and_logs(caplog) -> None:
    """回归：坏消息曾被当成「队列空」静默丢弃，其后的消息全部丢失。"""
    good1 = Message(kind="log", payload={"line": "a"})
    good2 = Message(kind="log", payload={"line": "b"})
    q = _FakeQueue([good1, ValueError("bad pickle"), good2])
    with caplog.at_level(logging.WARNING, logger="ipc"):
        out = drain_queue(q)
    assert out == [good1, good2]
    assert any("跳过" in r.getMessage() for r in caplog.records)


def test_drain_queue_respects_limit() -> None:
    q = _FakeQueue([Message(kind="log"), Message(kind="log")])
    assert len(drain_queue(q, limit=1)) == 1
