"""ipc.py — 进程间通信协议。

三进程架构（GUI / 训练 / 生成）通过 multiprocessing.Queue 传递
命令与日志，通过 multiprocessing.Manager 字典共享状态标志。
对应技术文档 §2.1。
"""
from __future__ import annotations

import logging
import queue
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

_log = logging.getLogger("ipc")
_MAX_BAD_STREAK = 5     # 连续坏消息上限，防止队列持续抛错时死循环


class Cmd(str, Enum):
    # GUI -> 训练进程
    START_TRAIN = "start_train"
    STOP_TRAIN = "stop_train"
    # GUI -> 生成进程
    START_GEN = "start_gen"
    PAUSE_GEN = "pause_gen"
    RESUME_GEN = "resume_gen"
    ABORT_GEN = "abort_gen"
    # 用户反馈（剧本优化 / 资产修改意见）
    SCRIPT_FEEDBACK = "script_feedback"
    ASSET_FEEDBACK = "asset_feedback"
    SHUTDOWN = "shutdown"


class Event(str, Enum):
    LOG = "log"                 # 普通日志行
    LOSS = "loss"               # 训练曲线点
    TRAIN_STATE = "train_state"  # 训练阶段切换
    GEN_PROGRESS = "gen_progress"
    GEN_PAUSED = "gen_paused"   # 生成暂停（保存检查点后退出）
    ASSET_READY = "asset_ready"  # 有新 STL 可预览
    SCRIPT_JSON = "script_json"  # 优化后的 JSON 剧本
    AWAIT_FEEDBACK = "await_feedback"  # 等待用户审阅
    REVIEW_REQUEST = "review_request"  # 环节审阅请求（gates.py，payload 含 stage/preview/request_id）
    MOVIE_DONE = "movie_done"
    ERROR = "error"


@dataclass
class Message:
    kind: str                    # Cmd.* 或 Event.*
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    mid: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @staticmethod
    def cmd(kind: Cmd, **payload) -> "Message":
        return Message(kind=kind.value, payload=payload)

    @staticmethod
    def event(kind: Event, **payload) -> "Message":
        return Message(kind=kind.value, payload=payload)


def make_shared_state(manager) -> dict:
    """创建跨进程共享状态字典（训练/生成标志、进度、当前模型）。"""
    return manager.dict(
        train_running=False,
        train_stop=False,       # 请求停止：当前 epoch 完成后保存退出
        current_model="",
        retrain=False,
        gen_running=False,
        gen_pause=False,        # 请求暂停：保存检查点后退出
        gen_resume_from="",     # 恢复时使用的检查点路径
        gen_progress=0.0,       # 0..1
        project="",             # 当前项目名
        style="写实",           # MoE 生成风格
        feedback="",            # 最新一条用户反馈文本
        feedback_seq=0,         # 反馈序号（用于去重）
        gen_abort=False,        # 生成中止（审阅门禁也会检查）
        review_stages=None,     # 用户预选审阅环节列表；None=用 cfg 默认，[]=全部关闭
        review_request_id="",   # 当前等待响应的审阅请求 id
        review_response="",     # approve / reject（兼容字段，权威值见 review_reply）
        review_response_id="",  # 响应对应的请求 id（兼容字段）
        review_edited=None,     # 用户编辑后的产物（文本类，兼容字段）
        review_feedback="",     # 打回时的修改意见（兼容字段）
        review_reply=None,      # (request_id, approved, edited, feedback) 单键原子回复
        review_timeout_s=0.0,   # 审阅超时（秒），0=无限等待
        review_timeout_default=0.0,  # 无 GUI 时的兜底超时（0=用环境变量/1800s）
        gui_attached=False,     # GUI 是否已接管审阅（无 GUI 时必须自动兜底）
        res_plan="",            # 自适应分辨率方案摘要（供 GUI 展示）
        _lock=manager.RLock(),  # 共享状态读-改-写用的进程间锁
    )


def set_flag(shared, key: str, value: Any) -> None:
    shared[key] = value


def push_feedback(shared, text: str) -> int:
    """写入用户反馈并递增序号，返回新序号。

    旧实现 `seq = shared["feedback_seq"] + 1` 再写回，两个进程并发时
    会丢更新（读-改-写不是原子的）；这里用共享锁把整个序列化。
    """
    lock = None
    try:
        lock = shared.get("_lock", None)
    except Exception:
        lock = None
    if lock is None:
        seq = int(shared.get("feedback_seq", 0)) + 1
        shared["feedback"] = text
        shared["feedback_seq"] = seq
        return seq
    with lock:
        seq = int(shared.get("feedback_seq", 0)) + 1
        shared["feedback"] = text
        shared["feedback_seq"] = seq
        return seq


def drain_queue(q, limit: int | None = None) -> list[Message]:
    """非阻塞地取空一个队列；limit 用于限制单次处理量，避免突发灌满内存。

    「队列已空」（queue.Empty）是正常结束；反序列化等异常说明取到了一条
    坏消息，必须记日志并继续，不能当成空队列把后续消息一起丢掉。
    """
    out: list[Message] = []
    bad_streak = 0
    while limit is None or len(out) < limit:
        try:
            item = q.get_nowait()
        except queue.Empty:
            break
        except Exception as e:                  # 坏消息：记录后跳过，不静默终止
            bad_streak += 1
            _log.warning("ipc：消息读取/反序列化失败（已跳过）：%s: %s",
                         type(e).__name__, e)
            if bad_streak >= _MAX_BAD_STREAK:
                _log.warning("ipc：连续 %d 条消息读取失败，停止本次排空", bad_streak)
                break
            continue
        bad_streak = 0
        out.append(item)
    return out
