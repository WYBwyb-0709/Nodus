"""gates.py — 全环节人工审阅门禁系统（Human-in-the-Loop Gates）。

生成管线的每一个环节（剧本 / 资产 / 布局 / 镜头 / 关键帧 / 插帧 /
超分 / 调色 / 音频 / 成片）都可以挂一个"门禁"：

- 用户在 GUI 或 cfg 中**预先勾选**要审阅的环节（review_stages）；
- 流程走到被勾选的环节时暂停，把预览产物（文本 / 图像 / STL /
  短视频路径）通过 REVIEW_REQUEST 事件发给 GUI；
- 用户在 GUI 审阅后选择：通过 / 打回（附修改意见重新生成该环节）/
  编辑（直接改文本类产物）；
- 未勾选的环节全自动通过，不阻塞。

对应 v15 需求：每个环节用户可确认、可提前选择审阅哪些环节。
"""
from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from ipc import Event, Message

# 进程内兜底锁（跨进程场景由 shared["_lock"] 提供 Manager 锁）
_LOCAL_LOCK = threading.RLock()


@contextlib.contextmanager
def _shared_lock(shared):
    """对共享状态做一次原子"读-改-写"。

    Manager dict 的单次赋值本身原子，但"清空 + 写 id"这类多步更新不是，
    需要用锁把整段包起来，否则 GUI 可能把上一轮的回复写成新请求的回复。
    """
    lock = None
    try:
        if hasattr(shared, "get"):
            lock = shared.get("_lock", None)
    except Exception:
        lock = None
    if lock is None:
        with _LOCAL_LOCK:
            yield
    else:
        with lock:
            yield

# ---------------------------------------------------------------- 环节注册表

REVIEW_STAGES: dict[str, str] = {
    "script":    "剧本确认（LLM 生成的 JSON 剧本）",
    "assets":    "资产确认（角色/场景 3D 高斯与 STL 预览）",
    "layout":    "布局确认（世界初始摆放）",
    "shots":     "镜头确认（ShotPlanner 关键帧机位）",
    "keyframes": "关键帧确认（渲染样张）",
    "interp":    "插帧确认（运动平滑预览）",
    "sr":        "超分确认（单帧放大画质抽检）",
    "color":     "调色确认（LUT 前后对比）",
    "audio":     "音频确认（配音/音效样段）",
    "segment":   "片段确认（每个 10 分钟分段成片）",
    "final":     "成片确认（最终合并前总检）",
}
DEFAULT_REVIEW_STAGES = ["script", "assets", "final"]

# 环节 -> IPC 事件（GUI 与生成进程共用同一张表，避免手写字符串拼错；见 J4）
STAGE_EVENTS: dict[str, Event] = {k: Event.REVIEW_REQUEST for k in REVIEW_STAGES}

# 共享状态中回复载荷的键：**单键原子写**（见 ReviewGate.respond / C2、C3）
REPLY_KEY = "review_reply"

# 未指定审阅环节时的语义（E21）：
#   shared 里 review_stages 为 None  → 用 cfg 的配置
#   shared 里 review_stages 为 []    → 用户一个都不选，全部自动通过
STAGES_USE_CFG = None


def is_known_stage(stage: str) -> bool:
    return stage in REVIEW_STAGES


def normalize_stages(stages) -> list[str]:
    """把用户选的环节列表规范化：去空白、去重、丢弃未知键，并按管线顺序排序。

    排序保证"勾选顺序"不影响结果，GUI/日志里的顺序也稳定。
    若传入单个字符串（如 ``"final"``）按一项处理，而不是逐字符迭代。
    """
    if isinstance(stages, str):
        stages = [stages]
    picked: set[str] = set()
    for s in stages or []:
        s = str(s).strip()
        if s in REVIEW_STAGES:
            picked.add(s)
    return [k for k in REVIEW_STAGES if k in picked]


@dataclass
class ReviewResult:
    """一次审阅的结论。"""
    approved: bool                       # 通过 / 打回
    stage: str = ""
    edited: Any = None                   # 用户编辑后的产物（文本类）
    feedback: str = ""                   # 打回时附带的修改意见


class ReviewGate:
    """单个审阅门禁。

    参数
    ----
    stage     : REVIEW_STAGES 中的环节键
    logq      : 生成进程 -> GUI 的事件队列
    shared    : 跨进程共享状态（GUI 写入 review_* 键）
    enabled   : 该环节是否被用户预选审阅
    timeout_s : 0 表示无限等待；>0 超时自动通过（避免无人值守卡死）
    poll_s    : 轮询间隔
    """

    def __init__(self, stage: str, logq, shared, enabled: bool = True,
                 timeout_s: float = 0.0, poll_s: float = 0.5):
        assert stage in REVIEW_STAGES, f"未知审阅环节: {stage}"
        self.stage = stage
        self.logq = logq
        self.shared = shared
        self.enabled = enabled
        self.timeout_s = timeout_s
        self.poll_s = poll_s

    # ------------------------------------------------------------ 阻塞审阅

    def check(self, preview: dict[str, Any],
              artifact: Any = None,
              on_retry: Callable[[str], Any] | None = None) -> Any:
        """提交预览并等待用户裁决。

        preview : 给 GUI 的预览负载（kind: text/image/stl/video, text/path...）
        artifact: 被审阅的产物本身；通过或编辑后返回
        on_retry: 打回时的重生回调，入参为用户意见，返回新 artifact
        返回：最终采用的 artifact（可能被用户编辑/重生替换）
        """
        if not self.enabled:
            return artifact

        round_no = 0
        while True:
            round_no += 1
            req_id = f"{self.stage}-{int(time.time() * 1000)}-{round_no}"
            # 清空上一轮回复并登记请求 id（顺序：先清回复，再写 id，最后投递事件）
            self._publish_request(req_id)
            self.logq.put(Message.event(
                STAGE_EVENTS.get(self.stage, Event.REVIEW_REQUEST),
                stage=self.stage, request_id=req_id,
                round=round_no, preview=preview))
            result = self._wait(req_id)

            if result.approved:
                # 注意用 is not None 判断：用户编辑成空字符串也要生效（E22）
                return result.edited if result.edited is not None else artifact
            # 打回：有重生回调则重生成，否则直接把意见当编辑结果返回
            if on_retry is not None:
                artifact = on_retry(result.feedback)
            else:
                return artifact

    def _publish_request(self, req_id: str) -> None:
        """登记待响应的请求（清空旧回复，避免读到上一轮）。"""
        with _shared_lock(self.shared):
            self.shared[REPLY_KEY] = None
            self.shared["review_request_id"] = req_id
            # 兼容旧字段：保持空字符串语义，便于外部观察者
            self.shared["review_response"] = ""
            self.shared["review_response_id"] = ""

    def _wait(self, req_id: str) -> ReviewResult:
        """轮询共享状态直到 GUI 写入响应或超时。"""
        t0 = time.time()
        while True:
            reply = self.shared.get(REPLY_KEY, None)
            if reply is not None and reply[0] == req_id:
                # (req_id, approved, edited, feedback) 单键读，天然一致
                _, approved, edited, feedback = reply
                return ReviewResult(approved=bool(approved), stage=self.stage,
                                    edited=edited, feedback=feedback or "")
            if self.timeout_s > 0 and time.time() - t0 > self.timeout_s:
                return ReviewResult(approved=True, stage=self.stage)  # 超时自动通过
            if self.shared.get("gen_abort", False):
                raise RuntimeError(f"用户在审阅环节 {self.stage} 中止了生成")
            time.sleep(self.poll_s)

    # ------------------------------------------------------------ GUI 侧

    @staticmethod
    def respond(shared, request_id: str, approved: bool,
                edited: Any = None, feedback: str = "") -> None:
        """GUI 调用：写入用户对某个 REVIEW_REQUEST 的裁决。

        单键写入 (request_id, approved, edited, feedback) 元组：
        Manager dict 的单次赋值是原子的，`_wait` 只读这一个键，因此不存在
        "id 已更新但 edited 还是上一轮"的中间态（旧实现分四次写四个键）。
        """
        with _shared_lock(shared):
            shared[REPLY_KEY] = (str(request_id), bool(approved), edited, feedback or "")
            # 兼容旧观察者（GUI 展示/外部监控可直接读这些字段）
            shared["review_edited"] = edited
            shared["review_feedback"] = feedback or ""
            shared["review_response"] = "approve" if approved else "reject"
            shared["review_response_id"] = str(request_id)


class GateKeeper:
    """生成进程侧的审阅门禁集合：按 cfg/shared 预选环节批量创建门禁。

    环节选择语义（E21）：
    - `shared["review_stages"] is None` → 用 cfg 里配置的 review_stages；
    - `shared["review_stages"] == []`   → 用户一个环节都不想看，全部自动通过；
    - 否则用该列表（未知键会被丢弃）。
    """

    def __init__(self, logq, shared, cfg_stages: list[str] | None = None,
                 headless: bool = False):
        self.logq = logq
        self.shared = shared
        sel = shared.get("review_stages", STAGES_USE_CFG)
        if sel is STAGES_USE_CFG or sel is None:
            sel = cfg_stages if cfg_stages is not None else DEFAULT_REVIEW_STAGES
            source = "cfg"
        else:
            source = "shared"
        self.enabled_stages = set(normalize_stages(sel))
        self.headless = headless
        # 线程安全：_gate_once 可能在渲染/增强两个线程里并发调用（A5/C1）
        self._claim_lock = threading.Lock()
        self._claimed: set[str] = set()
        # 无 GUI 消费者 + 无限等待 = 必然死锁（见 A11）。这里主动降级为"超时自动通过"。
        timeout = float(shared.get("review_timeout_s", 0.0) or 0.0)
        if self.enabled_stages and timeout <= 0 and not bool(shared.get("gui_attached", False)):
            timeout = float(shared.get("review_timeout_default", 0.0) or 0.0)
            if timeout <= 0:
                import os
                timeout = float(os.environ.get("NODUS_REVIEW_TIMEOUT", 1800.0))
            with _shared_lock(shared):
                shared["review_timeout_s"] = timeout
            self._log(f"未检测到 GUI 审阅端：审阅超时自动设为 {timeout:.0f}s，"
                      f"避免无限阻塞（设置 NODUS_REVIEW_TIMEOUT 可调整）")
        self._log(f"启用的审阅环节（来源 {source}）："
                  f"{sorted(self.enabled_stages) or '（无，全自动）'}")

    def _log(self, text: str) -> None:
        try:
            self.logq.put(Message.event(Event.LOG, text=f"[gates] {text}"))
        except Exception:
            pass

    def gate(self, stage: str) -> ReviewGate:
        if not is_known_stage(stage):
            raise KeyError(f"未知审阅环节 {stage!r}，合法值：{list(REVIEW_STAGES)}")
        timeout = float(self.shared.get("review_timeout_s", 0.0) or 0.0)
        return ReviewGate(stage, self.logq, self.shared,
                          enabled=stage in self.enabled_stages,
                          timeout_s=timeout)

    # 线程安全：_gate_once 可能在渲染/增强两个线程里并发调用（见 A5/C1）
    def claim_once(self, stage: str) -> bool:
        """原子地"取用"一次性抽检席位：返回 True 表示本次调用负责弹出门禁。

        旧实现是 `if stage in gated: return` 再 `gated.add(stage)` 的非原子
        读-改-写，两个线程可能同时通过检查，同一环节弹两次审阅。
        """
        if stage not in self.enabled_stages:
            return False
        with self._claim_lock:
            if stage in self._claimed:
                return False
            self._claimed.add(stage)
            return True

    def check(self, stage: str, preview: dict, artifact=None,
              on_retry=None):
        """便捷调用：等价于 self.gate(stage).check(...)。"""
        return self.gate(stage).check(preview, artifact, on_retry)
