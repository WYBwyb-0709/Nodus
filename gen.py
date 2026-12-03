"""gen.py — 生成子系统（独立进程，按需启动，v14：流匹配 + MoE 风格 + 流水线并行）。

完整流水线：剧本 -> 优化(JSON) -> 3D 资产 -> 世界构建 -> 每帧模拟/渲染 ->
插帧 -> 级联超分 -> 调色 -> 编码；并行音频合成。支持：
- 长片（最长 4 小时）：10 分钟分段 + ffmpeg concat
- 检查点：每 1 分钟保存世界状态，可暂停/恢复
- 一致性记忆库：每 10 秒核对
- 流水线并行：渲染 / 插值+超分 / 调色+编码 三阶段线程级流水（v14）
- MoE 风格：全程使用同一风格 id（cfg.gen.style）

对应技术文档 §5。
"""
from __future__ import annotations

# cuBLAS 工作区固定（确定性矩阵乘）：必须在 import torch / 首次创建 cuBLAS 句柄
# 之前设置。只有 CUDA 路径会读取该变量，CPU-only 环境无副作用。
import os
if os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import json
import logging
import math
import queue
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import memguard
from cfg import Cfg, load_cfg
from flow import RectifiedFlow
from ipc import Event, Message
from moe import style_id as to_style_id
from utils import (apply_determinism, concat_mp4, encode_frames_to_mp4,
                   get_device, load_checkpoint, safe_filename, set_seed,
                   setup_logging, unique_filenames, write_json, write_png)

_SENTINEL = object()

# 暂停事件：ipc.Event 是静态枚举（本次不改 ipc.py），这里用等价字符串常量，
# 与 Web/Qt 端的处理分支保持同一份字面值。
GEN_PAUSED = "gen_paused"

_SEG_RE = re.compile(r"seg_(\d+)\.mp4")


class GenerationAborted(RuntimeError):
    """用户请求停止生成：终止本次进程，但保留已经产出的分段。"""


class GenerationPipeline:
    def __init__(self, cfg: Cfg, project: str, logq, shared):
        self.cfg = cfg
        self.logq = logq
        self.shared = shared
        self.device = get_device()
        style_name = shared.get("style", None) or cfg.gen.get("style", "写实")
        self.style = to_style_id(style_name)
        self.project_dir = cfg.path("projects_dir") / project
        self.project_dir.mkdir(parents=True, exist_ok=True)
        (self.project_dir / "assets" / "characters").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "assets" / "scenes").mkdir(parents=True, exist_ok=True)
        (self.project_dir / "checkpoints").mkdir(exist_ok=True)
        (self.project_dir / "output").mkdir(exist_ok=True)
        # v15：人工审阅门禁（用户在 GUI/cfg 预选要确认的环节）
        from gates import GateKeeper
        self.gates = GateKeeper(logq, shared, cfg.gen.get("review_stages"))
        # 一次性抽检席位由 GateKeeper 内部加锁管理（A5/C1）
        self._err_lock = threading.Lock()
        self._text_gen = None      # llm.TextGenerator（有权重时构建，供 LLM 决策路径使用）
        self.paused = False        # 本次渲染是否停在用户暂停点
        self.aborted = False       # 本次渲染是否因用户停止而中止

    # ---------------------------------------------------------- 工具

    def log(self, text: str) -> None:
        logging.getLogger("gen").info(text)      # H9：落盘 logs/gen.log
        self.logq.put(Message.event(Event.LOG, text=f"[gen] {text}"))

    def progress(self, frac: float) -> None:
        self.shared["gen_progress"] = float(frac)
        self.logq.put(Message.event(Event.GEN_PROGRESS, frac=float(frac)))

    # ------------------------------------------------------- 暂停/停止与分段

    def _flag(self, key: str) -> bool:
        try:
            return bool(self.shared.get(key, False))
        except Exception:
            return False

    def _check_abort(self, where: str) -> None:
        """停止请求：渲染/音频/封装各阶段都必须能及时退出，而不只审阅点。"""
        if self._flag("gen_abort"):
            self.aborted = True
            raise GenerationAborted(f"用户请求停止生成（{where}）")

    def _iter_with_abort(self, frames, where: str = "渲染"):
        """逐帧消费前检查停止标志：长片段渲染中也能及时退出。"""
        for frame in frames:
            self._check_abort(where)
            yield frame

    def _emit_paused(self, world, segments, ckpt: Path | None) -> None:
        self.paused = True
        payload = {"frame": int(getattr(world, "frame", 0)),
                   "segments": len(segments),
                   "checkpoint": str(ckpt) if ckpt else ""}
        self.logq.put(Message(kind=GEN_PAUSED, payload=payload))
        self.log(f"已暂停：保留 {len(segments)} 个分段、帧 {payload['frame']}，"
                 "未封装成片、未发送 MOVIE_DONE")

    @staticmethod
    def _resume_segment_index(world, seg_frames: int) -> int:
        """由检查点里的世界帧推导起始段号（每个分段固定 seg_frames 帧）。"""
        if seg_frames <= 0:
            raise ValueError(f"分段帧数必须为正，收到 {seg_frames}")
        return max(0, int(getattr(world, "frame", 0) or 0) // int(seg_frames))

    def _segment_prefix(self, start_idx: int) -> list[Path]:
        """扫描 output/seg_*.mp4，返回恢复点之前已完成的分段列表。

        编号必须从 0 连续到 start_idx-1；缺段/断号直接报错，绝不静默从 0
        重新覆盖旧分段（P0：断点续生成曾把已有成片冲掉）。
        """
        out_dir = self.project_dir / "output"
        found: dict[int, Path] = {}
        for p in out_dir.glob("seg_*.mp4"):
            m = _SEG_RE.fullmatch(p.name)
            if m:
                found[int(m.group(1))] = p
        missing = [i for i in range(start_idx) if i not in found]
        if missing:
            have = [f"seg_{i:03d}.mp4" for i in sorted(found)]
            want = [f"seg_{i:03d}.mp4" for i in missing]
            raise RuntimeError(
                f"断点续生成失败：已有分段不连续，恢复点之前缺少 {want}"
                f"（现有 {have or '无'}）。请换用更早的检查点或清理 output/ 后重跑，"
                "避免覆盖旧分段或拼出残缺成片")
        return [found[i] for i in range(start_idx)]

    def _load(self, name: str) -> dict | None:
        p = self.cfg.path("weights_dir") / f"{name}.pth"
        if p.exists():
            return load_checkpoint(p, map_location=self.device)
        self.log(f"警告：{name}.pth 不存在，使用该阶段的程序性回退")
        return None

    # 新旧结构差异里允许缺失的键（例如新增的非持久 buffer / 配置型常量）
    _OPTIONAL_STATE_HINTS = ("sinusoidal", "freqs", "in_max")

    def _load_module(self, name: str, module, required: bool = True) -> bool:
        """加载 <name>.pth 并检查键；文件缺失只告警，不阻断生成。"""
        ck = self._load(name)
        if not ck:
            return False
        self._load_state_compatible(module, ck.get("model", ck), name,
                                    required=required)
        return True

    def _load_state_compatible(self, module, state, label: str,
                               required: bool = True) -> None:
        """strict=False 的显式版本：报告缺失/多余/形状不匹配的键。

        不能因为 strict=False 就静默半随机初始化：必需键缺失会明确告警，
        可选键（历史/新增 buffer）单独归类；形状变化只跳过对应键并告警。
        """
        own = module.state_dict()
        state = dict(state or {})
        missing = [k for k in own if k not in state]
        unexpected = [k for k in state if k not in own]
        mismatched = [
            k for k in state
            if k in own and torch.is_tensor(state[k]) and torch.is_tensor(own[k])
            and tuple(state[k].shape) != tuple(own[k].shape)]
        good = {k: v for k, v in state.items()
                if k in own and k not in mismatched}
        module.load_state_dict(good, strict=False)

        def _optional(key: str) -> bool:
            return any(h in key for h in self._OPTIONAL_STATE_HINTS)

        if mismatched:
            self.log(f"警告：{label} 有 {len(mismatched)} 个权重形状不匹配，"
                     f"已跳过这些键（旧权重结构变化）：{mismatched[:6]}")
        req_missing = [k for k in missing if not _optional(k)]
        opt_missing = [k for k in missing if _optional(k)]
        if req_missing:
            prefix = "错误" if required else "提示"
            self.log(f"{prefix}：{label} 缺少 {len(req_missing)} 个必需权重，"
                     f"对应模块将保持随机初始化（结果不可复现）：{req_missing[:6]}")
        if opt_missing:
            self.log(f"提示：{label} 缺少 {len(opt_missing)} 个可选权重"
                     f"（按默认值运行）：{opt_missing[:6]}")
        if unexpected:
            self.log(f"提示：{label} 权重含 {len(unexpected)} 个多余键（旧结构），"
                     f"已忽略：{unexpected[:6]}")

    def _tokenizer(self):
        from tokenizer import BPETokenizer
        tok_path = self.cfg.path("data_dir") / "datasets" / "bpe.json"
        return BPETokenizer.load(tok_path) if tok_path.exists() else BPETokenizer()

    def _make_text_generator(self, tokenizer, lsrpmodel):
        """把 (model, tokenizer) 包成 prompt -> text 的通用生成器。

        供 LLM 决策路径（自适应分辨率 / 开放域图元分解）使用；
        旧代码里 openworld 调用的 `decoder.generate_text` 从未被定义过（B16/G14）。
        """
        try:
            from llm import TextGenerator
            return TextGenerator(lsrpmodel, tokenizer, self.device)
        except Exception as e:
            self.log(f"警告：无法构建文本生成器（{e}），LLM 决策路径回退启发式")
            return None

    # ---------------------------------------------------------- 1. 剧本优化

    def optimize_script(self, raw_text: str) -> dict:
        from llm import OptimizerConfig, SchemaJSONDecoder, ScriptOptimizer
        tokenizer = self._tokenizer()
        mcfg = dict(self.cfg.model["optimizer"])
        mcfg["vocab_size"] = max(mcfg["vocab_size"], tokenizer.real_vocab_size)
        model = ScriptOptimizer(OptimizerConfig(**mcfg)).to(self.device)
        ck = self._load_module("optimizer", model)

        def produce(feedback: str = "") -> dict:
            text = raw_text if not feedback else f"{raw_text}\n修改意见：{feedback}"
            ids = tokenizer.encode(text, add_bos=True)[:mcfg["block_size"]]
            src = torch.tensor([ids], device=self.device)
            if ck:
                decoder = SchemaJSONDecoder(tokenizer)
                out = decoder.generate_json(model, src, tokenizer.bos_id,
                                            tokenizer.eos_id)
                try:
                    s = json.loads(out)
                except json.JSONDecodeError as e:
                    # 约束解码 + extract_json 仍可能产出不合法 JSON（例如被截断）；
                    # 直接抛会把整条生成链断掉，这里降级为程序性结构化。
                    self.log(f"警告：LLM 剧本 JSON 解析失败（{e}），改用程序性结构化")
                    s = self._fallback_script(raw_text)
            else:
                s = self._fallback_script(raw_text)
            s = self._sanitize_script(s)
            write_json(s, self.project_dir / "script_optimized.json")
            self.logq.put(Message.event(Event.SCRIPT_JSON, script=s))
            return s

        script = produce()
        # v15 审阅门禁：仅当用户预选 script 环节时阻塞等待裁决
        script = self.gates.check(
            "script",
            {"kind": "json", "text": json.dumps(script, ensure_ascii=False, indent=2)},
            artifact=script,
            on_retry=lambda fb: produce(fb))
        # 用户可能在门禁里直接编辑了 JSON 文本
        if isinstance(script, str):
            try:
                script = json.loads(script)
            except json.JSONDecodeError as e:
                self.log(f"警告：用户编辑的剧本 JSON 非法（{e}），保留原剧本")
                script = self._fallback_script(raw_text)
        script = self._sanitize_script(script)
        # LLM 决策路径（自适应分辨率 / 开放域）需要文本生成器
        self._text_gen = self._make_text_generator(tokenizer, model) if ck else None
        return script

    @staticmethod
    def _sanitize_script(script: dict) -> dict:
        """保证剧本结构完整：缺 key 补空、类型不对就纠正。"""
        if not isinstance(script, dict):
            return {"title": "", "characters": [], "scenes": []}
        out = {
            "title": str(script.get("title", "") or ""),
            "characters": script.get("characters") or [],
            "scenes": script.get("scenes") or [],
        }
        if not isinstance(out["characters"], list):
            out["characters"] = []
        if not isinstance(out["scenes"], list):
            out["scenes"] = []
        out["characters"] = [c for c in out["characters"] if isinstance(c, dict)]
        out["scenes"] = [s for s in out["scenes"] if isinstance(s, dict)]
        return out

    @staticmethod
    def _fallback_script(raw_text: str) -> dict:
        """无权重时的程序性剧本结构化：按段落切场景。"""
        paras = [p.strip() for p in raw_text.split("\n") if p.strip()]
        return {
            "title": paras[0][:20] if paras else "未命名",
            "characters": [{"name": f"角色{i + 1}", "description": ""}
                           for i in range(min(3, max(1, len(paras) // 4)))],
            "scenes": [{"id": i, "description": p, "action": "", "dialogue": []}
                       for i, p in enumerate(paras[:50])],
        }

    # ---------------------------------------------------------- 2. 3D 资产

    @staticmethod
    def _asset_items(script: dict) -> list[tuple[str, str, str, str]]:
        """(资产类别, 原始名, 落盘文件名, 描述)；文件名统一清洗并去重。

        LLM 产出的角色名可能含 `/`、`\\`、`:`、`..`，直接当文件名会在
        Windows 上写失败，`../` 还能穿出 assets/ 目录。build_world 用
        同一套规则（同一顺序）重算，保证读写的就是同一份文件。
        """
        chars = script.get("characters") or []
        scenes = script.get("scenes") or []
        char_names = [str(c.get("name") or f"角色{i}") for i, c in enumerate(chars)]
        scene_names = [f"scene_{s.get('id', i)}" for i, s in enumerate(scenes)]
        char_files = unique_filenames(char_names, fallback="character")
        scene_files = unique_filenames(scene_names, fallback="scene")
        return ([("characters", char_names[i], char_files[i],
                  chars[i].get("description") or char_names[i])
                 for i in range(len(chars))] +
                [("scenes", scene_names[i], scene_files[i],
                  scenes[i].get("description", ""))
                 for i in range(len(scenes))])

    def generate_assets(self, script: dict) -> None:
        from llm import TextConditioner
        from shape import Text2ShapeLDM, sdf_to_mesh, simplify_mesh, write_stl
        from tokenizer import BPETokenizer
        tok_path = self.cfg.path("data_dir") / "datasets" / "bpe.json"
        tokenizer = BPETokenizer.load(tok_path) if tok_path.exists() else BPETokenizer()
        text_encoder = TextConditioner(tokenizer.real_vocab_size,
                                       self.cfg.model["text_cond_dim"]).to(self.device)
        if not self._load_module("text_cond", text_encoder):
            # 旧权重目录没有该文件：保持可运行，但明确告知条件编码不匹配
            self.log("警告：旧权重缺少 text_cond.pth：将使用固定种子的随机初始化，"
                     "与训练时的条件编码器不一致，建议设置 train.retrain=true 重训")
        mcfg = self.cfg.model["text2shape"]
        moe_kw = dict(self.cfg.model["moe"])
        model = Text2ShapeLDM(mcfg["latent_ch"], mcfg["base_ch"],
                              self.cfg.model["text_cond_dim"], moe_kw=moe_kw).to(self.device)
        self._load_module("text2shape", model)
        flow = RectifiedFlow(device=self.device)
        gcfg = self.cfg.gen
        style = torch.tensor([self.style], device=self.device)

        items = self._asset_items(script)

        # v15：开放域门控——已知分布走神经生成，未知概念走图元组合兜底
        from openworld import OpenDomainGate, compose_open_domain
        od_cfg = gcfg.get("open_domain", {})
        vocab_path = self.cfg.path("data_dir") / "datasets" / "shape_vocab.txt"
        known = (set(vocab_path.read_text(encoding="utf8").split())
                 if vocab_path.exists() else None)
        odg = OpenDomainGate(known, float(od_cfg.get("threshold", 0.35)))

        for kind, name, fname, desc in items:
            out_path = self.project_dir / "assets" / kind / f"{fname}.stl"
            gauss_path = self.project_dir / "assets" / kind / f"{fname}.gauss.pt"
            text = desc or name

            def produce(feedback: str = "", _text=text) -> dict:
                """返回 {"kind": "stl"|"gauss", "path": str}，供门禁预览选用正确类型。"""
                t = _text if not feedback else f"{_text}。修改意见：{feedback}"
                if odg.is_open_domain(t):
                    # 开放域：LLM 分解为几何图元 → 高斯簇资产（无 LLM 时用默认分解）
                    g = compose_open_domain(t, decoder=self._text_gen, gate=odg,
                                            n_per=int(od_cfg.get("n_per", 256)),
                                            device=self.device)
                    torch.save(g.state_dict(), gauss_path)
                    if out_path.exists():
                        out_path.unlink()   # 图元资产优先，清掉旧网格避免两套并存
                    self.log(f"资产[开放域图元组合]: {kind}/{name} ({g.n} 高斯)")
                    return {"kind": "gauss", "path": str(gauss_path)}
                ids = torch.tensor([tokenizer.encode(t)[:256]], device=self.device)
                with torch.no_grad():
                    cond = text_encoder(ids)
                    sdf = model.sample(cond, flow, mcfg["latent_res"],
                                       gcfg["flow_steps"], style=style)
                v, f = sdf_to_mesh(sdf[0, 0].cpu().numpy())
                v, f = simplify_mesh(v, f, gcfg["max_faces"])
                write_stl(v, f, out_path)
                if gauss_path.exists():
                    gauss_path.unlink()     # 神经生成优先，清掉旧图元资产
                self.log(f"资产[神经生成]: {kind}/{name} ({len(f)} 面)")
                return {"kind": "stl", "path": str(out_path)}

            art = produce()
            # v15 审阅门禁：仅当用户预选 assets 环节时阻塞等待
            art = self.gates.check(
                "assets",
                {"kind": art["kind"], "path": art["path"], "name": name,
                 "stage_kind": kind},
                artifact=art,
                on_retry=lambda fb: produce(fb))
            if isinstance(art, dict) and Path(str(art.get("path", ""))).exists():
                # 注意：payload 里的 "kind"（资产类别）与 Message.event(kind=...)
                # 形参同名，不能作为关键字参数传入，否则 TypeError。
                self._emit_asset_ready(kind, name, art["path"])

    def _emit_asset_ready(self, kind: str, name: str, path: str) -> None:
        """通知 GUI 有新资产可预览（payload 键名与 GUI 消费端一致）。"""
        self.logq.put(Message(Event.ASSET_READY.value,
                              {"kind": kind, "name": name, "path": str(path)}))

    # ---------------------------------------------------------- 3. 世界构建

    def build_world(self, script: dict) -> tuple:
        from render import GaussianSet
        from world import (ConsistencyMemoryBank, WorldState,
                           layout_from_script, load_anchors)
        # 自定义锚点表（data/datasets/anchors.json，可选）与内置表合并（G8）
        anchors = load_anchors(self.cfg.path("data_dir") / "datasets" / "anchors.json")
        chars = layout_from_script(script, self.device, anchors=anchors)
        mcfg = dict(self.cfg.gen.get("gaussian_merge", {}))
        from simplify import compact

        def load_or_sample(kind: str, fname: str, n: int) -> GaussianSet:
            """优先加载图元组合资产（.gauss.pt），否则从 STL 表面采样。"""
            gpt = self.project_dir / "assets" / kind / f"{fname}.gauss.pt"
            stl = self.project_dir / "assets" / kind / f"{fname}.stl"
            if gpt.exists():
                sd = torch.load(gpt, map_location=self.device)
                g = GaussianSet(sd["mu"].shape[0]).to(self.device)
                g.load_state_dict(sd)
                return g
            g = GaussianSet(n).to(self.device)
            if stl.exists():
                with torch.no_grad():
                    g.mu.copy_(self._sample_stl_points(stl, n))
            return g

        # 资产文件名与 generate_assets 用同一套清洗规则重算（同一顺序），
        # 保证这里读到的就是上一步写下的文件（LLM 名字可能带 / \ : ..）。
        items = self._asset_items(script)
        char_files: dict[str, str] = {}
        scene_files: dict[str, str] = {}
        for kind, orig, fname, _desc in items:
            if kind == "characters":
                char_files.setdefault(orig, fname)   # 重名角色取第一个资产
            else:
                scene_files.setdefault(orig, fname)

        # 从 STL / 图元资产初始化高斯，并做减面合并（相邻同色点 → 几何面元）
        for ch in chars:
            g = load_or_sample("characters",
                               char_files.get(ch.name) or safe_filename(ch.name),
                               5000)
            if mcfg:
                g, rep = compact(g, mcfg.get("voxel", 0.05),
                                 mcfg.get("color_thresh", 0.08),
                                 mcfg.get("planarize", True))
                self.log(f"高斯减面[{ch.name}]: {rep['before']} → {rep['after']}"
                         f"（{rep['ratio']:.0%}）")
            ch.gaussians = g
        scenes = script.get("scenes") or []
        if not scenes:
            self.log("警告：剧本不含任何场景，使用单场景 0 号资产兜底（A7）")
        scene_ids = [s.get("id", i) for i, s in enumerate(scenes)] or [0]
        first_scene_name = f"scene_{scene_ids[0]}"
        scene = load_or_sample("scenes",
                               scene_files.get(first_scene_name)
                               or safe_filename(first_scene_name, fallback="scene"),
                               min(self.cfg.gen["gaussians_per_scene"], 200_000))
        if mcfg:
            scene, rep = compact(scene, mcfg.get("voxel", 0.05),
                                 mcfg.get("color_thresh", 0.08),
                                 mcfg.get("planarize", True))
            self.log(f"高斯减面[场景]: {rep['before']} → {rep['after']}（{rep['ratio']:.0%}）")
        env_sh = torch.zeros(9, 3, device=self.device)
        env_sh[0] = 0.8  # 默认环境光
        world = WorldState(chars, scene, env_sh)

        # v15 审阅门禁：布局确认
        layout_txt = "\n".join(
            f"  {c.name}: pos=({c.pos[0]:.2f},{c.pos[1]:.2f},{c.pos[2]:.2f})"
            for c in chars) or "  （无角色）"
        self.gates.check("layout", {"kind": "text",
                                    "text": f"世界布局：\n{layout_txt}"},
                         artifact=world)
        return world, ConsistencyMemoryBank()

    @staticmethod
    def _sample_stl_points(path: Path, n: int) -> torch.Tensor:
        """从 STL 表面均匀采样 n 点（三角面积加权）。"""
        # 一次性读入并按 binary STL 记录结构解析（原实现逐三角形 3 次 read，
        # 20k 面时 Python/IO 小调用占主导，数学结果完全相同）。
        raw = Path(path).read_bytes()
        count = int(np.frombuffer(raw, dtype="<u4", count=1, offset=80)[0]) \
            if len(raw) >= 84 else 0
        if count <= 0 or n <= 0:
            return torch.zeros((max(0, int(n)), 3), dtype=torch.float32)
        rec = np.dtype([("normal", "<f4", (3,)),
                        ("verts", "<f4", (3, 3)),
                        ("attr", "<u2")])
        count = min(count, max(0, (len(raw) - 84) // rec.itemsize))
        if count <= 0:
            return torch.zeros((max(0, int(n)), 3), dtype=torch.float32)
        tris = np.frombuffer(raw, dtype=rec, count=count, offset=84)["verts"].astype(np.float32)
        areas = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0],
                                        tris[:, 2] - tris[:, 0]), axis=1) / 2
        probs = areas / max(areas.sum(), 1e-12)
        idx = np.random.choice(count, size=min(n, count * 4), p=probs, replace=True)[:n]
        r = np.random.rand(len(idx), 2).astype(np.float32)
        # 均匀三角采样：u=sqrt(r0)，权重 (1-u, u(1-r1), u·r1)。
        # 旧写法把 (k,1) 权重乘成 (k,1,3)，再 reshape 成 (k,3) 必然报错。
        u = np.sqrt(r[:, 0])                       # (k,)
        w0 = (1.0 - u)[:, None]
        w1 = (u * (1.0 - r[:, 1]))[:, None]
        w2 = (u * r[:, 1])[:, None]
        pts = w0 * tris[idx, 0] + w1 * tris[idx, 1] + w2 * tris[idx, 2]
        if len(pts) < n:
            pts = np.concatenate([pts, np.tile(pts, (n // len(pts) + 1, 1))[:n - len(pts)]])
        return torch.from_numpy(pts[:n].astype(np.float32))

    # ---------------------------------------------------------- 4. 主渲染循环

    def render_segments(self, world, memory, script: dict) -> list[Path]:
        from camera import ShotPlanner
        from enhance import CascadeSR, FlowInterpolator, LUTNet
        from motion import MotionDiffusion
        from physics import PhysicsGNN, PhysicsSimulator
        from render import GaussianRenderer

        gcfg = self.cfg.gen
        fps = gcfg["fps"]
        seg_frames = int(gcfg["segment_minutes"] * 60 * fps)
        total_frames = int(gcfg["max_hours"] * 3600 * fps)
        if not gcfg["long_mode"]:
            total_frames = min(total_frames, 120 * fps)  # 非长片模式限制 2 分钟
        rw, rh = gcfg["render_res"]

        # v15：自适应分辨率——逐镜头决定 1080p/2K/4K/8K/16K
        from adapt import (ResolutionPlanner, ShotPlan, plan_summary,
                           stage_count_from_scales)
        if gcfg.get("adaptive_resolution", True):
            res_planner = ResolutionPlanner(
                llm=self._text_gen, decoder=self._text_gen,
                max_tier=gcfg.get("max_tier", "8K"),
                budget=gcfg.get("res_budget"))
            scenes = script.get("scenes", [])
            plans = (res_planner.plan_script(scenes) if scenes else
                     [res_planner.plan_shot("")])
        else:
            w, h = gcfg["resolution"]
            # F1：sr_stages 配置是"每级放大倍率列表"，级数 = Σlog2(倍率)
            plans = [ShotPlan("custom", (w, h), (rw, rh),
                              stage_count_from_scales(gcfg["sr_stages"]), 1.0,
                              "固定分辨率")]
        summary = plan_summary(plans)
        self.shared["res_plan"] = summary
        self.log("自适应分辨率方案：\n" + summary)
        # 用户可在 shots 门禁中审阅/否决整套方案
        self.gates.check("shots", {"kind": "text", "text": summary}, artifact=plans)
        max_stages = max(p.sr_stages for p in plans)

        # 模型装载（缺权重时走程序性回退）
        moe_kw = dict(self.cfg.model["moe"])
        mcfg = self.cfg.model["motion"]
        motion = MotionDiffusion(mcfg["pose_dim"], mcfg["horizon"], mcfg["base_ch"],
                                 self.cfg.model["text_cond_dim"], moe_kw=moe_kw).to(self.device)
        self._load_module("motion", motion)
        pcfg = self.cfg.model["physics"]
        gnn = PhysicsGNN(pcfg["hidden"], pcfg["n_layers"]).to(self.device)
        self._load_module("physics", gnn)
        physics = PhysicsSimulator(gnn, dt=1.0 / fps)
        planner = ShotPlanner().to(self.device)
        renderer = GaussianRenderer().to(self.device)
        interp = FlowInterpolator(self.cfg.model["interp"]["base_ch"]).to(self.device)
        self._load_module("interp", interp)
        srcfg = self.cfg.model["sr"]
        sr = CascadeSR(srcfg["base_ch"], srcfg["window"],
                       max(max_stages, 1), moe_kw=moe_kw,
                       tile_mode=srcfg.get("tile_mode", "auto"),
                       tile_size=int(srcfg.get("tile_size", 0) or 0),
                       tile_overlap=int(srcfg.get("tile_overlap", 64) or 0),
                       tile_threshold=int(srcfg.get("tile_threshold", 4096) or 0)).to(self.device)
        lutnet = LUTNet(self.cfg.model["color"]["lut_size"],
                        in_max=float(self.cfg.model["color"].get("in_max", 0) or 0),
                        sample_size=int(self.cfg.model["color"].get("sample_size", 256) or 0)).to(self.device)
        self._load_module("color", lutnet)
        flow = RectifiedFlow(device=self.device)

        ckpt_dir = self.project_dir / "checkpoints"
        ckpt_interval = max(1, int(gcfg["checkpoint_interval"] * fps))
        # 检查点水位线：从恢复点之后的下一个整数倍开始（E24）
        next_ckpt = (world.frame // ckpt_interval + 1) * ckpt_interval
        # 分段 -> 场景按比例映射，避免取模回绕把第 11 段又当成第 1 个场景（E23）
        n_segments = max(1, math.ceil(max(0, total_frames - world.frame) / seg_frames))
        # 断点续生成：段号由检查点帧推导；已有分段必须连续且全部纳入成片列表，
        # 缺段/断号沿用旧行为会静默覆盖或拼出残缺成片，这里直接报错（P0）。
        start_idx = self._resume_segment_index(world, seg_frames)
        segments = self._segment_prefix(start_idx)
        if start_idx:
            self.log(f"断点续生成：检查点帧 {world.frame} -> 从第 {start_idx} 段继续，"
                     f"沿用已有 {len(segments)} 个分段")
        self.paused = False

        def render_one(seg_path, start, end, plan, prw, prh, target_res):
            frames = self._render_range(world, memory, script, planner, renderer,
                                        motion, physics, interp, sr, lutnet, flow,
                                        start, end, prw, prh, fps,
                                        sr_stages=plan.sr_stages,
                                        target_res=target_res)
            self._encode_segment(frames, seg_path, end - start, target_res, fps, gcfg)

        return self._render_loop(world, memory, plans, n_segments, seg_frames,
                                 total_frames, ckpt_dir, ckpt_interval, next_ckpt,
                                 start_idx, segments, render_one)

    def _render_loop(self, world, memory, plans, n_segments, seg_frames,
                     total_frames, ckpt_dir, ckpt_interval, next_ckpt,
                     start_idx, segments, render_one) -> list[Path]:
        """分段渲染主循环（暂停/停止/续段编号都在这里收口）。"""
        seg_idx = start_idx
        while world.frame < total_frames:
            # 停止优先于暂停：两者可由不同入口同时请求（P0：停止曾与暂停混同）
            self._check_abort("渲染片段")
            if self._flag("gen_pause"):
                from world import save_world_checkpoint
                ckpt = ckpt_dir / "latest.ckpt"
                save_world_checkpoint(world, memory, ckpt)
                self._emit_paused(world, segments, ckpt)
                return segments
            end = min(world.frame + seg_frames, total_frames)
            # 本片段的镜头分辨率方案（按恢复点之后的相对段号映射）
            rel_idx = seg_idx - start_idx
            plan = plans[min(int(rel_idx * len(plans) / n_segments), len(plans) - 1)]
            prw, prh = plan.render_res
            target_res = tuple(plan.target_res)
            # 内存管家：上一片段期间触发过内存压力 -> 后续片段只降不升
            if self.shared.get("mem_pressure"):
                b = memguard.current_budget()
                if b is not None:
                    nw, nh = memguard.cap_resolution(prw, prh, b.max_pixels)
                    tw, th = memguard.cap_resolution(target_res[0], target_res[1],
                                                     b.max_pixels)
                    if (nw, nh) != (prw, prh) or (tw, th) != target_res:
                        self.log(f"[mem] 内存压力：渲染 {prw}x{prh} → {nw}x{nh}，"
                                 f"输出 {target_res[0]}x{target_res[1]} → {tw}x{th}")
                        prw, prh, target_res = nw, nh, (tw, th)
            self.log(f"渲染片段 {seg_idx}: 帧 {world.frame}..{end}"
                     f"（{plan.tier} 档，渲染 {prw}x{prh}，超分 {plan.sr_stages} 级）")
            seg_path = self.project_dir / "output" / f"seg_{seg_idx:03d}.mp4"
            start = world.frame
            render_one(seg_path, start, end, plan, prw, prh, target_res)
            if not Path(seg_path).exists():
                raise RuntimeError(f"渲染未产出分段文件：{seg_path}")
            segments.append(Path(seg_path))
            # 只有帧数校验通过后才推进世界帧（_encode_segment 内部保证）
            world.frame = end
            seg_idx += 1
            memguard.release_caches()            # 每片段把临时缓冲还给系统
            # v15 审阅门禁：分段成片抽检
            self.gates.check("segment",
                             {"kind": "video", "path": str(seg_path),
                              "tier": plan.tier, "index": seg_idx - 1},
                             artifact=seg_path)
            if world.frame >= next_ckpt:
                from world import save_world_checkpoint
                save_world_checkpoint(world, memory, ckpt_dir / "latest.ckpt")
                self.log(f"检查点已保存（帧 {world.frame}）")
                next_ckpt = (world.frame // ckpt_interval + 1) * ckpt_interval
            self.progress(world.frame / total_frames)
        return segments

    def _encode_segment(self, frames, seg_path, expected: int,
                        target_res, fps: int, gcfg) -> None:
        """编码单个分段，并核对实际产出的帧数（P0：少产帧会静默截短）。"""
        count = 0

        def counted():
            nonlocal count
            for frame in frames:
                count += 1
                yield frame

        try:
            encode_frames_to_mp4(self._iter_with_abort(counted(), "渲染"),
                                 seg_path, fps, tuple(target_res), gcfg["crf"],
                                 codec=gcfg.get("codec", "h264"))
        except BaseException:
            if self.aborted:
                # 停止时丢弃本片段半成品，已完成的旧分段保持不动
                try:
                    Path(seg_path).unlink()
                except OSError:
                    pass
            raise
        if count != expected:
            try:
                Path(seg_path).unlink()
            except OSError:
                pass
            raise RuntimeError(
                f"片段帧数不匹配：期望 {expected} 帧，实际 {count} 帧"
                f"（{Path(seg_path).name}）。世界帧未推进，请检查渲染流水线")

    # ---------------------------------------------------------- 流水线并行渲染

    def _render_range(self, world, memory, script, planner, renderer, motion,
                      physics, interp, sr, lutnet, flow, start, end,
                      rw, rh, fps, sr_stages: int | None = None,
                      target_res: tuple[int, int] | None = None):
        """三阶段流水线并行的帧生成器：

        线程A（渲染）：物理/运动步进 + 高斯光栅化关键帧（30fps）
        线程B（增强）：帧插值(×2) + 级联超分(→8K)
        主线程（调色+产出）：LUT 调色（EMA 平滑）后逐帧 yield 给编码器
        队列深度受限（背压），显存占用有界。
        """
        from camera import interpolate_camera
        from enhance import apply_lut_streamed
        gcfg = self.cfg.gen
        color_stream = gcfg.get("stream_window", "auto")
        if target_res is None:
            target_res = tuple(gcfg["resolution"])
        style = torch.tensor([self.style], device=self.device)
        ratio = gcfg["interp_ratio"] if gcfg["use_interp"] else 1
        sr_window = self.cfg.model["sr"]["window"]

        scene_feat = torch.zeros(1, 8, 32, device=self.device)
        with torch.no_grad():
            keyframes = planner(scene_feat)[0]

        # 关键帧序列覆盖 [start, end]：末关键帧属于下一片段，只为插帧连续性渲染、不产出
        key_ids = list(range(start, end + 1, ratio))
        if key_ids[-1] != end:
            key_ids.append(end)
        total = end - start  # 本片段应产出的逻辑帧数（60fps）

        q_keys: queue.Queue = queue.Queue(maxsize=4)
        q_post: queue.Queue = queue.Queue(maxsize=2)
        err: list[BaseException] = []
        err_lock = threading.Lock()          # err 由两个线程写入（C4）
        stop = threading.Event()             # 主线程异常/中断时通知两个阶段退出（C5）

        def _fail(e: BaseException) -> None:
            with err_lock:
                err.append(e)
            stop.set()

        def stage_render():
            """线程A：世界步进 + 关键帧渲染。"""
            try:
                for fid in key_ids:
                    if stop.is_set():
                        break
                    self._check_abort("渲染关键帧")   # 停止请求在关键帧粒度生效
                    t = fid / fps
                    cam = interpolate_camera(keyframes, (fid - start) / max(end - start, 1),
                                             rw, rh, self.device)
                    self._step_world(world, memory, motion, physics, flow, t)
                    gauss = (world.characters[0].gaussians if world.characters
                             else world.scene_gaussians)
                    with torch.no_grad():
                        rgb, _ = renderer(gauss, cam, t=t)
                    rgb = rgb.clamp(0, 1)
                    self._gate_once("keyframes", rgb)   # v15：关键帧抽检门禁
                    q_keys.put(rgb)
                    if fid % (10 * fps) == 0:
                        self._memory_check(world, memory)
            except BaseException as e:
                _fail(e)
            finally:
                q_keys.put(_SENTINEL)

        def stage_enhance():
            """线程B：插帧 + 滑动窗口级联超分。

            窗口 stride = sr_window - 2（前 2 帧仅作时序上下文），只产出每窗口中
            尚未发射的逻辑帧，保证输出帧数恰好等于 total。
            """
            try:
                prev_key = None
                buf: list[torch.Tensor] = []
                base = 0      # buf[0] 对应的逻辑帧号
                emitted = 0   # 已产出的逻辑帧数
                stride = sr_window - 2

                def run_window():
                    nonlocal base, emitted, buf
                    pad = max(0, sr_window - len(buf))
                    window = torch.stack(buf + [buf[-1]] * pad)
                    with torch.no_grad():
                        hr = sr(window, flow, gcfg["flow_steps"], style=style,
                                n_stages=sr_stages)
                    self._gate_once("sr", hr[min(2, hr.shape[0] - 1)])  # v15：超分抽检
                    s = max(0, emitted - base)
                    take = min(min(len(buf), sr_window) - s, total - emitted)
                    if take > 0:
                        q_post.put(hr[s:s + take])
                        emitted += take
                    buf = buf[stride:]
                    base += stride

                while True:
                    item = q_keys.get()
                    if item is _SENTINEL or stop.is_set():
                        break
                    if prev_key is not None:
                        with torch.no_grad():
                            pair = torch.stack([prev_key, item])
                            seq = interp.interpolate_video(pair, ratio) if ratio > 1 else pair
                        self._gate_once("interp", seq[len(seq) // 2])  # v15：插帧抽检
                        buf.extend(seq[:-1].unbind(0))  # 末帧与下一段首帧重复，丢弃
                    prev_key = item
                    while len(buf) >= sr_window and emitted < total:
                        run_window()
                while buf and emitted < total and not stop.is_set():
                    run_window()
            except BaseException as e:
                _fail(e)
            finally:
                q_post.put(_SENTINEL)

        t_render = threading.Thread(target=stage_render, daemon=True)
        t_enhance = threading.Thread(target=stage_enhance, daemon=True)
        t_render.start()
        t_enhance.start()

        # 主线程：LUT 调色（EMA 平滑防闪烁）
        w = self.cfg.model["color"]["window"]
        ring: list[torch.Tensor] = []
        lut_prev: torch.Tensor | None = None
        try:
            while True:
                item = q_post.get()
                self._check_abort("调色输出")     # 逐批检查，避免停止要等整段
                if err:
                    raise RuntimeError(f"流水线阶段失败: {err[0]}")
                if item is _SENTINEL:
                    break
                for frame in item.unbind(0):
                    ring.append(frame)
                    if len(ring) > w:
                        ring.pop(0)
                    if len(ring) < w:
                        window = torch.stack([ring[0]] * (w - len(ring)) + ring)
                    else:
                        window = torch.stack(ring)
                    with torch.no_grad():
                        lut = lutnet(window.unsqueeze(0))
                        lut = lut if lut_prev is None else 0.7 * lut + 0.3 * lut_prev
                        lut_prev = lut
                        # 只需窗口中间帧产出；8K 下按行带流式，避免整帧 grid 峰值显存
                        mid = window[w // 2:w // 2 + 1].unsqueeze(0)
                        out = apply_lut_streamed(mid, lut, mode=color_stream)[:, 0]
                    tw, th = target_res  # SR 输出尺寸与目标不符时重采样到目标规格
                    if (out.shape[-1], out.shape[-2]) != (tw, th):
                        out = F.interpolate(out, size=(th, tw), mode="bilinear",
                                            align_corners=False)
                    self._gate_once("color", out[0])   # v15：调色抽检门禁
                    yield (out[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        finally:
            # 无论正常结束、异常还是消费方提前关闭生成器，都要收敛两个阶段线程（C5）：
            # 否则它们会永久阻塞在满队列的 put 上，世界状态也不会再前进。
            stop.set()
            deadline = time.time() + 10.0
            while time.time() < deadline and (t_render.is_alive() or t_enhance.is_alive()):
                for q in (q_keys, q_post):
                    while True:
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            break
                time.sleep(0.005)
            t_render.join(timeout=5.0)
            t_enhance.join(timeout=5.0)
        if err:
            raise RuntimeError(f"流水线阶段失败: {err[0]}")

    def _gate_once(self, stage: str, frame: torch.Tensor) -> None:
        """v15：首帧类抽检门禁——每个环节只阻塞一次，保存 PNG 预览给用户确认。

        并发安全由 GateKeeper.claim_once 保证（A5/C1）；预览写盘不再依赖
        cv2（D20/D21），失败时明确记录而不是静默跳过。
        """
        gates = getattr(self, "gates", None)
        if gates is None or stage not in gates.enabled_stages:
            return
        if not gates.claim_once(stage):
            return                      # 已有线程抢到该环节席位，直接放行
        path = self.project_dir / "output" / f"preview_{stage}.png"
        try:
            write_png(path, frame)
        except Exception as e:
            self.log(f"警告：{stage} 抽检预览图写入失败（{e}），跳过该环节门禁")
            return
        self.gates.check(stage, {"kind": "image", "path": str(path)}, artifact=path)

    def _step_world(self, world, memory, motion, physics, flow, t):
        if not world.characters:
            return world
        with torch.no_grad():  # 生成期不反传物理/运动，避免世界状态携带计算图
            pos = torch.stack([c.pos for c in world.characters])
            vel = torch.stack([c.vel for c in world.characters])
            latent = torch.stack([c.shape_latent for c in world.characters])
            cls = torch.tensor([c.cls_idx for c in world.characters], device=self.device)
            new_pos, new_vel = physics.step(pos, vel, latent, cls)
        for i, c in enumerate(world.characters):
            c.pos, c.vel = new_pos[i].detach(), new_vel[i].detach()
        # 每秒调用一次运动流匹配更新姿态
        if int(t * self.cfg.gen["fps"]) % self.cfg.gen["fps"] == 0:
            text_cond = torch.zeros(1, self.cfg.model["text_cond_dim"], device=self.device)
            state = torch.zeros(1, 6, device=self.device)
            style = torch.tensor([self.style], device=self.device)
            poses = motion.sample(text_cond, state, flow, self.cfg.gen["flow_steps"],
                                  style=style)
            for c in world.characters:
                c.pose6d = poses[0, -1].detach()
        world.t = t
        return world

    def _memory_check(self, world, memory):
        """每 10 秒核对一次一致性记忆库。

        测量量取角色高斯的**质心**（可微），而非直接拿 c.pos——后者与高斯
        参数之间没有计算图，`correct` 只能走白盒平移；用质心则能触发
        L-BFGS 微调（A4）。
        """
        for c in world.characters:
            key = f"{c.name}.pos"
            g = c.gaussians
            measure = g.mu.mean(0) if g is not None else c.pos
            dev = memory.check(key, measure)
            if dev > memory.threshold and g is not None:
                residual = memory.correct(key, lambda g=g: g.mu.mean(0),
                                          [g.mu], n_steps=10)
                self.log(f"一致性修正[{c.name}]: 偏差 {dev:.3f} → 残差 {residual:.3f}")
            memory.update(key, measure.detach())

    # ---------------------------------------------------------- 5. 音频与封装

    def synthesize_audio(self, script: dict, out_path: Path) -> Path | None:
        """按对白合成音轨并混音为 5.1 WAV。

        E25：没有台词的镜头不再合成固定 128 帧的零梅尔（那只会产出纯噪声），
        而是按台词长度估算时长后合成；整部戏没有任何台词时返回 None，
        由调用方跳过音频环节门禁。
        """
        from audio import MelVocoder
        sr = self.cfg.model["audio"]["sample_rate"]
        hop = int(self.cfg.model["audio"].get("hop", 256))
        n_mels = self.cfg.model["audio"]["n_mels"]
        n_spk = int(self.cfg.model["audio"].get("n_speakers", 32))
        flow = RectifiedFlow(device=self.device)
        voc = MelVocoder(n_mels, self.cfg.model["audio"]["vocoder_ch"]).to(self.device)
        if not self._load_module("vocoder", voc):
            self.log("无 vocoder 权重，跳过音频合成")
            return None
        gcfg = self.cfg.gen

        lines: list[tuple[str, int]] = []       # (台词, 说话人索引)
        for scene in script.get("scenes", []):
            for line in scene.get("dialogue", []):
                if isinstance(line, dict):
                    text = str(line.get("text", line.get("line", "")) or "").strip()
                    spk = int(line.get("speaker_id", 0) or 0)
                else:
                    text, spk = str(line).strip(), 0
                if text:
                    lines.append((text, spk))
        if not lines:
            self.log("剧本中没有对白，跳过音频合成")
            return None

        chars = [c.get("name") for c in script.get("characters", [])]
        tracks = []
        for text, spk in lines:
            # 语速约 5 字/秒；最短 0.4s，最长 20s，避免零长度或超长噪声段
            dur = min(20.0, max(0.4, len(text) / 5.0))
            n_frames = max(1, int(round(dur * sr / hop)))
            mel = torch.zeros(1, n_mels, n_frames, device=self.device)
            spk_id = torch.tensor([spk % max(1, n_spk)], dtype=torch.long, device=self.device)
            emo = torch.zeros(1, dtype=torch.long, device=self.device)
            with torch.no_grad():
                tracks.append(voc.synthesize(mel, spk_id, emo, flow, hop=hop,
                                             steps=gcfg["flow_steps"])[0])
        if not tracks:
            return None

        from audio import MixerGCN, apply_mix, build_mixer_adj, save_wav
        mixer = MixerGCN().to(self.device)
        self._load_module("mixer", mixer)
        # 轨道特征：说话人 one-hot 到前若干维 + 时长（不足 16 维补零）
        feat_dim = 16
        feats = torch.zeros(1, len(tracks), feat_dim, device=self.device)
        for i, (text, spk) in enumerate(lines):
            feats[0, i, spk % max(1, min(n_spk, feat_dim - 1))] = 1.0
            feats[0, i, -1] = min(1.0, len(text) / 60.0)
        adj = build_mixer_adj(len(tracks), self.device)
        with torch.no_grad():
            params = mixer(feats, adj)
            mixed = apply_mix(tracks, params, sr)
        save_wav(mixed, str(out_path), sr)
        self.log(f"音频合成完成：{len(tracks)} 条对白轨，角色 {len(chars)} 名 -> {out_path.name}")
        return out_path

    # ---------------------------------------------------------- 主入口

    def run(self, raw_script: str) -> Path:
        self.shared["gen_running"] = True
        try:
            self.log(f"阶段 1/5: 剧本优化（风格: {self.cfg.gen.get('style', '写实')}）")
            script = self.optimize_script(raw_script)
            self.log("阶段 2/5: 3D 资产生成")
            self.generate_assets(script)
            self.log("阶段 3/5: 世界构建")
            world, memory = self.build_world(script)
            ckpt = self.project_dir / "checkpoints" / "latest.ckpt"
            if ckpt.exists() and self.shared.get("gen_resume_from"):
                from world import load_world_checkpoint
                world, memory = load_world_checkpoint(ckpt, self.device)
                self.log(f"从检查点恢复（帧 {world.frame}）")
            self.log("阶段 4/5: 渲染（流水线并行）")
            segments = self.render_segments(world, memory, script)
            if self.paused:
                # 暂停：保留分段与世界检查点，不做音频/封装，也不发 MOVIE_DONE
                return self.project_dir / "output" / "movie.mp4"
            self._check_abort("音频合成前")
            if self._flag("gen_pause"):
                # 渲染结束后才收到暂停请求：同样不封装成片
                self._emit_paused(world, segments, ckpt)
                return self.project_dir / "output" / "movie.mp4"
            self.log("阶段 5/5: 音频合成与封装")
            audio = self.synthesize_audio(script, self.project_dir / "output" / "audio.wav")
            self._check_abort("音频合成后")
            if self._flag("gen_pause"):
                # 音频期间收到暂停：同样停在封装之前，保留分段与检查点
                self._emit_paused(world, segments, ckpt)
                return self.project_dir / "output" / "movie.mp4"
            if audio is not None and Path(audio).exists():
                self.gates.check("audio", {"kind": "audio", "path": str(audio)},
                                 artifact=audio)
            if not segments:
                # 空分段列表（例如用户在首段前暂停）——不要硬走 concat（A8）
                self.log("警告：没有产出任何视频分段，跳过成片合成"
                         "（可设置 gen_resume_from 从检查点继续）")
                self.logq.put(Message.event(Event.ERROR,
                                            text="[gen] 无视频分段产出，未生成成片"))
                return self.project_dir / "output" / "movie.mp4"
            self._check_abort("成片封装前")
            final = self.project_dir / "output" / "movie.mp4"
            concat_mp4(segments, final)
            self._check_abort("成片封装后")
            # v15：成片总检门禁（仅当成片确实存在）
            if final.exists():
                self.gates.check("final", {"kind": "video", "path": str(final),
                                           "segments": len(segments)},
                                 artifact=final)
            else:
                self.log("警告：成片文件未生成，跳过成片总检门禁")
            self.logq.put(Message.event(Event.MOVIE_DONE, path=str(final)))
            self.log(f"完成: {final}")
            return final
        finally:
            self.shared["gen_running"] = False


def run_generation_process(cfg_path: str | None, project: str, raw_script: str,
                           logq, shared) -> None:
    cfg = load_cfg(cfg_path)
    logger = setup_logging("gen", cfg.path("logs_dir", create=True))

    def log(text: str) -> None:
        logger.info(text)
        logq.put(Message.event(Event.LOG, text=text))

    # P1：生成入口固定种子。旧实现从不 set_seed，导致未加载权重的模块
    # （尤其 text_cond）每次随机初始化，同一剧本产出悄悄不同。可用
    # cfg.gen.seed（或 shared["gen_seed"]）覆盖，默认 42。
    seed = shared.get("gen_seed", None)
    if seed is None:
        seed = cfg.gen.get("seed", 42)
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        log(f"警告：生成种子 {seed!r} 不可解析为整数，回退 42")
        seed = 42
    set_seed(seed)
    log(f"[gen] 固定随机种子 seed={seed}")
    det = bool(cfg.get("deterministic", True))
    apply_determinism(det)
    log(f"[gen] deterministic={det}（cudnn.deterministic / warn_only）")

    # 内存管家：按可用内存压低分辨率档位/固定分辨率、限制 torch 线程数。
    # 3GB 机器上 8K float32 单帧就要 ~100MB，必须在这里拦下来。
    budget = memguard.install(cfg, log=log, shared=shared)
    tuned = memguard.tune_runtime()
    if tuned.get("threads"):
        log(f"[mem] torch 线程数限制为 {tuned['threads']}（低内存机器）")
    log(f"[gen] 内存预算 {budget.level}：最高档位 {budget.max_tier}，"
        f"单帧上限 {budget.max_pixels / 1e6:.1f}MP")

    try:
        GenerationPipeline(cfg, project, logq, shared).run(raw_script)
    except Exception as e:
        logger.exception("[gen] 异常")
        logq.put(Message.event(Event.ERROR, text=f"[gen] 异常: {e}"))
        raise
    finally:
        memguard.stop_guard()
        memguard.release_caches(aggressive=True)
