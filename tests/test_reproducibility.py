"""tests/test_reproducibility.py — P1「结果可复现性」回归测试。

覆盖：
* 文本条件编码器（TextConditioner）保存 -> 加载后输出一致，且纳入 MODEL_ORDER；
* 旧权重目录缺少 text_cond.pth 时只告警、不崩溃；
* 生成入口使用固定种子（默认 42，可用 cfg.gen.seed 覆盖），随机初始化可复现；
* should_skip 比对配置指纹：一致跳过、不一致报错、retrain 时重训、旧权重无指纹告警；
* lm_ids.json 缓存携带指纹：hash 不匹配 / 旧格式自动重建，命中时不重新编码；
* strict=False 的显式替代：缺失必需/可选键、形状不匹配、多余键都要告警；
* AMP GradScaler 状态写入并可从 checkpoint 恢复。
"""
from __future__ import annotations

import json
import logging
import queue
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import gen
import train
import utils
from cfg import load_cfg


# ---------------------------------------------------------------- 测试辅助

@pytest.fixture
def cfg(tmp_path: Path):
    c = load_cfg()
    c.set("weights_dir", str(tmp_path / "weights"))
    c.set("logs_dir", str(tmp_path / "logs"))
    return c


@pytest.fixture
def logq() -> queue.Queue:
    return queue.Queue()


def drain(logq: queue.Queue) -> list[str]:
    """取出队列里的日志文本（只保留 Event.LOG）。"""
    from ipc import Event
    out: list[str] = []
    while True:
        try:
            msg = logq.get_nowait()
        except queue.Empty:
            break
        if msg.kind == Event.LOG.value:
            out.append(msg.payload.get("text", ""))
    return out


def tiny_text_cond(vocab_size: int = 64):
    from llm import TextConditioner
    return TextConditioner(vocab_size=vocab_size, d_model=32, n_head=4,
                           n_layer=2, max_len=16)


def tiny_tokenizer(vocab_size: int = 300):
    from tokenizer import BPETokenizer
    tk = BPETokenizer(vocab_size)
    tk.train(["角色李明站在门口。", "hello world 123", "场景 光影 对白"])
    return tk


class FakeScaler:
    """CPU 上 _make_grad_scaler 返回 None，用假对象验证存取往返。"""

    def __init__(self, scale: float = 1.0) -> None:
        self.st = {"scale": float(scale)}

    def state_dict(self) -> dict:
        return dict(self.st)

    def load_state_dict(self, sd: dict) -> None:
        self.st = dict(sd)


# ---------------------------------------------------------------- 1. 文本条件编码器

def test_text_cond_in_model_order_and_roundtrip(cfg, logq) -> None:
    assert "text_cond" in train.MODEL_ORDER, "text_cond.pth 必须在生成端加载顺序里"
    utils.set_seed(0)
    orig = tiny_text_cond()
    tr = train.Trainer("text_cond", cfg, logq, {}, torch.device("cpu"))

    assert train.save_text_cond(tr, orig) is True
    assert tr.weight_path.exists()

    # 换一个随机种子重新初始化，证明输出一致来自权重而不是初始化巧合
    utils.set_seed(12345)
    fresh = tiny_text_cond()
    assert train.restore_text_cond(tr, fresh) is True

    torch.manual_seed(7)
    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        assert torch.allclose(orig(ids), fresh(ids), atol=1e-6)


def test_restore_text_cond_missing_weight_warns_only(cfg, logq) -> None:
    """旧权重目录没有 text_cond.pth：只告警，训练仍可继续。"""
    tr = train.Trainer("text_cond", cfg, logq, {}, torch.device("cpu"))
    enc = tiny_text_cond()
    assert train.restore_text_cond(tr, enc) is False
    assert any("缺少 text_cond.pth" in t for t in drain(logq))


def test_restore_text_cond_retrain_reinitializes(cfg, logq) -> None:
    tr = train.Trainer("text_cond", cfg, logq, {}, torch.device("cpu"))
    train.save_text_cond(tr, tiny_text_cond())
    tr.shared = {"retrain": True}
    assert train.restore_text_cond(tr, tiny_text_cond()) is False
    assert any("retrain" in t for t in drain(logq))


# ---------------------------------------------------------------- 1b. 生成固定种子

def test_random_init_reproducible_with_seed() -> None:
    utils.set_seed(42)
    a = tiny_text_cond()
    utils.set_seed(42)
    b = tiny_text_cond()
    for (_, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(x, y)


def test_generation_entry_sets_seed(monkeypatch, tmp_path: Path) -> None:
    calls: list[int] = []
    monkeypatch.setattr(gen, "set_seed", lambda s: calls.append(s))
    monkeypatch.setattr(gen, "setup_logging",
                        lambda *a, **k: logging.getLogger("test-gen"))
    monkeypatch.setattr(gen.GenerationPipeline, "__init__",
                        lambda self, *a, **k: None)
    monkeypatch.setattr(gen.GenerationPipeline, "run", lambda self, raw: None)
    monkeypatch.setattr(gen.memguard, "install", lambda *a, **k: SimpleNamespace(
        level="low", max_tier=1, max_pixels=1.0))
    monkeypatch.setattr(gen.memguard, "tune_runtime", lambda: {})
    monkeypatch.setattr(gen.memguard, "stop_guard", lambda: None)
    monkeypatch.setattr(gen.memguard, "release_caches", lambda **k: None)

    c = load_cfg()
    c.set("weights_dir", str(tmp_path / "w"))
    c.set("logs_dir", str(tmp_path / "l"))
    c.set("projects_dir", str(tmp_path / "p"))
    monkeypatch.setattr(gen, "load_cfg", lambda p=None: c)

    gen.run_generation_process(None, "proj", "剧本", queue.Queue(), {})
    assert calls == [42], "生成入口默认必须固定到 42"

    c["gen"]["seed"] = 7
    gen.run_generation_process(None, "proj", "剧本", queue.Queue(), {})
    assert calls[-1] == 7, "cfg.gen.seed 必须可覆盖默认值"


# ---------------------------------------------------------------- 2. 配置指纹

def _write_weight(cfg, name: str, fingerprint: str | None) -> Path:
    meta: dict = {"model_version": train.MODEL_VERSION}
    if fingerprint is not None:
        meta["cfg_fingerprint"] = fingerprint
    path = cfg.path("weights_dir") / f"{name}.pth"
    utils.save_checkpoint({"model": {"w": torch.zeros(1)}, "meta": meta}, path)
    return path


def test_cfg_fingerprint_covers_model_config(cfg) -> None:
    before = train._cfg_fingerprint(cfg)
    cfg["model"]["llm"]["block_size"] = int(cfg["model"]["llm"]["block_size"]) + 8
    assert train._cfg_fingerprint(cfg) != before


def test_should_skip_matching_fingerprint(cfg, logq) -> None:
    _write_weight(cfg, "motion", train._cfg_fingerprint(cfg))
    tr = train.Trainer("motion", cfg, logq, {}, torch.device("cpu"))
    assert tr.should_skip() is True


def test_should_skip_fingerprint_mismatch_raises(cfg, logq) -> None:
    _write_weight(cfg, "motion", "stale0000")
    tr = train.Trainer("motion", cfg, logq, {}, torch.device("cpu"))
    with pytest.raises(RuntimeError) as ei:
        tr.should_skip()
    assert "配置指纹" in str(ei.value)


def test_should_skip_fingerprint_mismatch_retrains(cfg, logq) -> None:
    _write_weight(cfg, "motion", "stale0000")
    tr = train.Trainer("motion", cfg, logq, {"retrain": True}, torch.device("cpu"))
    assert tr.should_skip() is False


def test_should_skip_legacy_weight_without_fingerprint_warns(cfg, logq) -> None:
    _write_weight(cfg, "motion", None)          # 老权重目录结构：没有 meta 指纹
    tr = train.Trainer("motion", cfg, logq, {}, torch.device("cpu"))
    assert tr.should_skip() is True              # 兼容：不要求用户删权重
    assert any("缺少配置指纹" in t for t in drain(logq))


def test_should_skip_corrupt_meta_retrains(cfg, logq) -> None:
    bad = cfg.path("weights_dir") / "motion.pth"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("not a torch file", encoding="utf-8")
    tr = train.Trainer("motion", cfg, logq, {}, torch.device("cpu"))
    assert tr.should_skip() is False
    assert any("元数据读取失败" in t for t in drain(logq))


# ---------------------------------------------------------------- 3. lm_ids 缓存

def test_lm_ids_cache_rebuilds_on_hash_mismatch(tmp_path: Path) -> None:
    from data import corpus_fingerprint, load_corpus_ids
    tk = tiny_tokenizer()
    texts = ["角色李明站在门口。"]
    cache = tmp_path / "lm_ids.json"
    cache.write_text(json.dumps({"hash": "stale", "ids": [1, 2, 3]}),
                     encoding="utf-8")

    ids = load_corpus_ids(texts, tk, cache)
    assert ids == tk.encode(texts[0], add_eos=True)
    blob = json.loads(cache.read_text(encoding="utf-8"))
    assert blob["hash"] == corpus_fingerprint(texts, tk)
    assert blob["ids"] == ids


def test_lm_ids_cache_legacy_bare_list_rebuilt(tmp_path: Path) -> None:
    from data import load_corpus_ids
    tk = tiny_tokenizer()
    texts = ["hello world 123"]
    cache = tmp_path / "lm_ids.json"
    cache.write_text(json.dumps([7, 8, 9]), encoding="utf-8")

    ids = load_corpus_ids(texts, tk, cache)
    assert ids == tk.encode(texts[0], add_eos=True)
    blob = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(blob, dict) and blob["ids"] == ids


def test_lm_ids_cache_hit_skips_reencode(tmp_path: Path, monkeypatch) -> None:
    from data import load_corpus_ids
    tk = tiny_tokenizer()
    texts = ["场景 光影 对白"]
    cache = tmp_path / "lm_ids.json"
    first = load_corpus_ids(texts, tk, cache)

    def _boom(*_a, **_k):
        pytest.fail("指纹命中时不应重新编码语料")

    monkeypatch.setattr(tk, "encode", _boom)
    assert load_corpus_ids(texts, tk, cache) == first


def test_lm_ids_cache_invalidated_when_tokenizer_changes(tmp_path: Path) -> None:
    from data import corpus_fingerprint, load_corpus_ids
    tk = tiny_tokenizer()
    texts = ["角色李明站在门口。"]
    cache = tmp_path / "lm_ids.json"
    load_corpus_ids(texts, tk, cache)

    # 词表变化（模拟重新训练分词器/合并规则变化）：指纹必须随之改变并重建
    tk.merges.append((tk.tok2id[b"a"], tk.tok2id[b"b"]))
    new_fp = corpus_fingerprint(texts, tk)
    ids = load_corpus_ids(texts, tk, cache)
    blob = json.loads(cache.read_text(encoding="utf-8"))
    assert blob["hash"] == new_fp
    assert blob["ids"] == ids


# ---------------------------------------------------------------- 4. 键检查

class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 2)
        self.register_buffer("in_max", torch.zeros(1))     # 可选缓冲


def _pipeline(logq: queue.Queue):
    p = object.__new__(gen.GenerationPipeline)
    p.logq = logq
    return p


def test_state_compatible_reports_required_and_optional(logq) -> None:
    p = _pipeline(logq)
    net = _Net()
    own = net.state_dict()
    p._load_state_compatible(net, {"lin.weight": own["lin.weight"]}, "text2shape")
    texts = drain(logq)
    assert any("必需权重" in t and "lin.bias" in t for t in texts)
    assert any("可选权重" in t and "in_max" in t for t in texts)


def test_state_compatible_reports_shape_and_unexpected(logq) -> None:
    p = _pipeline(logq)
    net = _Net()
    state = dict(net.state_dict())
    state["lin.weight"] = torch.zeros(2, 5)             # 形状变化
    state["legacy.extra"] = torch.zeros(3)              # 旧结构多余键
    p._load_state_compatible(net, state, "motion")
    texts = drain(logq)
    assert any("形状不匹配" in t for t in texts)
    assert any("多余键" in t for t in texts)
    assert tuple(net.lin.weight.shape) == (2, 4), "形状不匹配的键不能被覆盖"


def test_state_compatible_optional_module_uses_hint_prefix(logq) -> None:
    p = _pipeline(logq)
    p._load_state_compatible(_Net(), {}, "edit", required=False)
    texts = drain(logq)
    assert any("提示：edit 缺少" in t for t in texts)
    assert not any("错误：edit" in t for t in texts)


def test_load_module_missing_weight_keeps_running(tmp_path: Path, logq) -> None:
    """生成端旧权重缺 text_cond.pth：返回 False + 告警，不抛异常。"""
    c = load_cfg()
    c.set("weights_dir", str(tmp_path / "weights"))
    p = _pipeline(logq)
    p.cfg = c
    p.device = torch.device("cpu")
    assert p._load_module("text_cond", tiny_text_cond()) is False
    assert any("text_cond.pth 不存在" in t for t in drain(logq))


# ---------------------------------------------------------------- 5. GradScaler

def test_gradscaler_state_roundtrip(cfg, logq) -> None:
    tr = train.Trainer("llm", cfg, logq, {}, torch.device("cpu"))
    model = nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    tr.save(model, opt, 0, None, scaler=FakeScaler(12345.0))

    ck = utils.load_checkpoint(tr.ckpt_path)
    assert ck["scaler"]["scale"] == 12345.0

    model2 = nn.Linear(4, 4)
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.1)
    scaler = FakeScaler(-1.0)
    assert tr.resume(model2, opt2, None, scaler) == 1
    assert scaler.st["scale"] == 12345.0
    assert any("GradScaler" in t for t in drain(logq))
