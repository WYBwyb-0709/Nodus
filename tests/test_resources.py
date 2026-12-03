"""资源与健壮性回归：抽帧 memmap、资产文件名清洗、世界检查点 schema。

覆盖：
* build_frame_clips 返回磁盘 memmap（不是常驻数组），数值/顺序与直接读盘一致；
* SRPairsDataset 在 memmap 与常驻数组下逐项输出完全一致（同索引逐元素比较）；
* 资产文件名清洗：`../`、`a/b`、`C:\\`、纯符号、超长名、重名去重；
* 世界检查点：schema 往返、旧格式兼容、未来版本/缺字段的明确错误（非裸 KeyError）；
* load_checkpoint 的 weights_only 收紧对非张量对象给出明确错误。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import gen
from cfg import load_cfg
from utils import (load_checkpoint, safe_filename, save_checkpoint,
                   save_rng_state, unique_filenames)
from world import (CharacterState, ConsistencyMemoryBank, WORLD_SCHEMA_VERSION,
                   WorldCheckpointError, WorldState, load_world_checkpoint,
                   save_world_checkpoint)


# ---------------------------------------------------------------- 抽帧 memmap

def _write_clip(root: Path, stem: str, frames: int = 6, size: int = 16,
                seed: int = 0) -> np.ndarray:
    """造一条假 raw 视频 + 对应抽帧缓存（raw 文件只需存在，缓存命中不再解码）。"""
    rng = np.random.default_rng(seed)
    clip = rng.integers(0, 256, size=(frames, size, size, 3), dtype=np.uint8)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    (root / "raw").mkdir(parents=True, exist_ok=True)
    np.save(root / "frames" / f"{stem}.npy", clip)
    (root / "raw" / f"{stem}.mp4").write_bytes(b"")
    return clip


def test_build_frame_clips_returns_readonly_memmap(tmp_path: Path) -> None:
    from train import build_frame_clips

    refs = [_write_clip(tmp_path, s, frames=6 + i, seed=i)
            for i, s in enumerate(("a", "b"))]
    cfg = load_cfg()
    cfg["data_dir"] = str(tmp_path)
    logs: list[str] = []
    clips = build_frame_clips(cfg, logs.append, lambda: False)

    assert len(clips) == 2
    for clip, ref in zip(clips, refs):
        assert isinstance(clip, np.memmap), "抽帧应常驻磁盘 memmap，而不是 RAM"
        assert clip.flags.writeable is False
        assert np.array_equal(np.asarray(clip), ref)
        assert clip.dtype == ref.dtype and clip.shape == ref.shape


def test_sr_pairs_dataset_memmap_matches_in_memory(tmp_path: Path) -> None:
    from data import SRPairsDataset

    clips, mem = [], []
    for i, s in enumerate(("a", "b", "c")):
        ref = _write_clip(tmp_path, s, frames=5 + 2 * i, seed=10 + i)
        clips.append(ref)
        mem.append(np.load(tmp_path / "frames" / f"{s}.npy", mmap_mode="r"))

    ds_mem = SRPairsDataset(mem, window=4, scale=2)
    ds_ram = SRPairsDataset(clips, window=4, scale=2)
    assert len(ds_mem) == len(ds_ram)
    for i in range(len(ds_ram)):
        hr_mem, lr_mem = ds_mem[i]
        hr_ram, lr_ram = ds_ram[i]
        assert torch.equal(hr_mem, hr_ram)
        assert torch.equal(lr_mem, lr_ram)


# ---------------------------------------------------------------- 文件名清洗

@pytest.mark.parametrize("raw", [
    "../etc/passwd", "a/b", "C:\\Users\\x", "..", ".", "",
    "///", "***", "★★★", "CON", "com1", "角色:1",
    "x" * 300, "../" + "y" * 200,
])
def test_safe_filename_blocks_traversal_and_invalid_chars(raw: str) -> None:
    out = safe_filename(raw, fallback="asset", max_len=64)
    assert out == Path(out).name, "结果必须是单段文件名，不能含路径分隔符"
    for ch in '<>:"/\\|?*':
        assert ch not in out
    assert ".." not in out
    assert not out.startswith(".")
    assert out and len(out) <= 64
    if raw in ("", ".", "..", "///", "***", "★★★"):
        assert out == "asset"
    if raw.casefold() in ("con", "com1"):
        assert out.startswith("_")


def test_unique_filenames_dedupes_case_insensitively() -> None:
    names = ["a/b", "a\\b", "A_B", "../x", "角色1", "角色1"]
    out = unique_filenames(names, fallback="asset")
    assert len(set(o.casefold() for o in out)) == len(names)
    assert out[0] == "a_b" and out[1] == "a_b_2"
    assert out[-1].startswith("角色1")


def test_asset_items_sanitize_llm_character_names(tmp_path: Path) -> None:
    script = {
        "characters": [
            {"name": "../逃逸", "description": "坏名字"},
            {"name": "a/b", "description": ""},
            {"name": "C:\\win", "description": ""},
            {"name": "???", "description": ""},
            {"name": "长" * 200, "description": ""},
        ],
        "scenes": [{"id": 0, "description": "场景"}],
    }
    items = gen.GenerationPipeline._asset_items(script)
    files = [fname for _kind, _orig, fname, _desc in items]
    assert len(files) == len(items) == 6
    for fname in files:
        assert fname == Path(fname).name
        assert ".." not in fname and len(fname) <= 64
    assert items[0][2] != "../逃逸" and "逃逸" in items[0][2]
    assert items[1][2] == "a_b" and items[2][2].count(":") == 0
    assert len({f.casefold() for f in files}) == len(files)


def test_build_world_reads_sanitized_asset(tmp_path: Path) -> None:
    """写入 assets/characters/<清洗名>.gauss.pt，build_world 必须能读回。"""
    from render import GaussianSet

    cfg = load_cfg()
    cfg["data_dir"] = str(tmp_path)
    cfg["gen"]["gaussian_merge"] = {}
    p = object.__new__(gen.GenerationPipeline)
    p.cfg = cfg
    p.device = "cpu"
    p.logq = __import__("queue").Queue()
    p.shared = {}
    p.gates = _FakeGates()
    p.project_dir = tmp_path / "proj"
    (p.project_dir / "assets" / "characters").mkdir(parents=True)
    (p.project_dir / "assets" / "scenes").mkdir(parents=True)

    script = {"characters": [{"name": "a/b", "description": ""}],
              "scenes": [{"id": 0, "description": ""}]}
    fname = gen.GenerationPipeline._asset_items(script)[0][2]
    g = GaussianSet(7)
    torch.save(g.state_dict(), p.project_dir / "assets" / "characters" / f"{fname}.gauss.pt")

    world, _memory = p.build_world(script)
    assert len(world.characters) == 1
    assert world.characters[0].gaussians is not None
    assert int(world.characters[0].gaussians.n) == 7     # 读到了上面写的资产


class _FakeGates:
    def check(self, stage, preview, artifact=None, on_retry=None):
        return artifact


# ---------------------------------------------------------------- 世界检查点

def _make_world() -> tuple[WorldState, ConsistencyMemoryBank]:
    chars = [CharacterState(f"c{i}", torch.full((3,), float(i)), torch.zeros(3),
                            torch.zeros(144), torch.arange(16, dtype=torch.float32), i)
             for i in range(2)]
    world = WorldState(chars, None, torch.zeros(9, 3), [], 1.5, 7)
    bank = ConsistencyMemoryBank(threshold=0.25)
    bank.update("c0.pos", torch.zeros(3))
    return world, bank


def test_world_checkpoint_roundtrip_keeps_values(tmp_path: Path) -> None:
    world, bank = _make_world()
    path = tmp_path / "w.ckpt"
    save_world_checkpoint(world, bank, path)

    raw = load_checkpoint(path)
    assert raw["schema"] == WORLD_SCHEMA_VERSION
    got, mem = load_world_checkpoint(path, "cpu")
    assert got.frame == world.frame and got.t == world.t
    for a, b in zip(got.characters, world.characters):
        assert a.name == b.name and a.cls_idx == b.cls_idx
        assert torch.equal(a.pos, b.pos) and torch.equal(a.pose6d, b.pose6d)
    assert mem.threshold == 0.25 and "c0.pos" in mem.memory


def test_world_checkpoint_accepts_legacy_without_schema(tmp_path: Path) -> None:
    world, bank = _make_world()
    old = world.to_dict()
    old.pop("schema", None)                    # v1：没有版本号
    path = tmp_path / "old.ckpt"
    save_checkpoint({"world": old, "memory": bank.state_dict(),
                     "rng": save_rng_state()}, path)
    got, _mem = load_world_checkpoint(path, "cpu")
    assert got.frame == world.frame


def test_world_checkpoint_migrates_missing_cls_idx(tmp_path: Path) -> None:
    world, bank = _make_world()
    old = world.to_dict()
    old.pop("schema", None)
    for c in old["characters"]:
        c.pop("cls_idx", None)                 # 旧格式没有该字段 → 按 0 迁移
    path = tmp_path / "old2.ckpt"
    save_checkpoint({"world": old, "memory": bank.state_dict()}, path)
    got, _mem = load_world_checkpoint(path, "cpu")
    assert [c.cls_idx for c in got.characters] == [0, 0]


def test_world_checkpoint_rejects_future_schema(tmp_path: Path) -> None:
    world, bank = _make_world()
    path = tmp_path / "future.ckpt"
    save_checkpoint({"schema": WORLD_SCHEMA_VERSION + 5, "world": world.to_dict(),
                     "memory": bank.state_dict()}, path)
    with pytest.raises(WorldCheckpointError, match="schema"):
        load_world_checkpoint(path, "cpu")


def test_world_checkpoint_missing_field_is_explicit_error(tmp_path: Path) -> None:
    world, bank = _make_world()
    broken = world.to_dict()
    del broken["characters"][1]["pos"]
    path = tmp_path / "broken.ckpt"
    save_checkpoint({"world": broken, "memory": bank.state_dict()}, path)
    with pytest.raises(WorldCheckpointError) as ei:
        load_world_checkpoint(path, "cpu")
    assert "pos" in str(ei.value) and not isinstance(ei.value.__cause__, KeyError)


def test_world_checkpoint_missing_world_and_memory(tmp_path: Path) -> None:
    world, bank = _make_world()
    p1 = tmp_path / "no_world.ckpt"
    save_checkpoint({"memory": bank.state_dict()}, p1)
    with pytest.raises(WorldCheckpointError, match="world"):
        load_world_checkpoint(p1, "cpu")

    p2 = tmp_path / "no_memory.ckpt"
    save_checkpoint({"world": world.to_dict()}, p2)
    with pytest.raises(WorldCheckpointError, match="memory"):
        load_world_checkpoint(p2, "cpu")


def test_world_from_dict_empty_is_not_keyerror() -> None:
    with pytest.raises(WorldCheckpointError):
        WorldState.from_dict({}, "cpu")


# ---------------------------------------------------------------- weights_only

def test_load_checkpoint_weights_only_rejects_non_tensor(tmp_path: Path) -> None:
    safe_path = tmp_path / "weights.ckpt"
    save_checkpoint({"model": {"w": torch.ones(2)}, "meta": {"epoch": 3}}, safe_path)
    ck = load_checkpoint(safe_path, weights_only=True)
    assert torch.equal(ck["model"]["w"], torch.ones(2))

    risky = tmp_path / "with_rng.ckpt"
    save_checkpoint({"rng": save_rng_state()}, risky)
    with pytest.raises(RuntimeError, match="weights_only"):
        load_checkpoint(risky, weights_only=True)
    # 本地产物默认行为不变：仍可读回非张量对象
    assert "rng" in load_checkpoint(risky)
