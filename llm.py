"""llm.py — 文本模型族（v14：KV cache + MoE 风格化 + JSON Schema 约束解码）。

1. GPT：仅解码器 Transformer（默认 12 层 / 768 维 / 12 头 / 词表 32768），
   用于按主题生成原始剧本。支持 KV cache 增量采样（复杂度 O(T) 而非 O(T²)），
   FFN 可切换为 MoE（top-2 路由 + 风格嵌入，不同文风走不同专家）。
2. ScriptOptimizer：编码器-解码器 Transformer（6 层 / 512 维 / 8 头），
   将非结构化剧本转为固定结构 JSON，支持用户反馈迭代。
3. SchemaJSONDecoder：JSON Schema 状态机约束解码（v14 升级：不仅保证语法合法，
   还按 Schema 约束键名与值类型），保证输出可直接入库；解码走 KV cache 增量路径。
4. TextGenerator：把 (语言模型, 分词器) 包成 prompt -> text / JSON 的统一入口。
5. TextConditioner：轻量文本编码器，为下游扩散/GNN 模型提供 256 维条件嵌入。

对应技术文档 §4.3、§6.1、§10.2 伪代码 1。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe import MoEFeedForward


# ---------------------------------------------------------------- 基础组件

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_model = d_model
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = dropout

    def forward(self, x: torch.Tensor, kv: torch.Tensor | None = None,
                past: tuple | None = None, is_causal: bool = True,
                use_cache: bool = False, kv_proj: tuple | None = None):
        """自注意力（kv=None）或交叉注意力（kv=encoder memory）。

        past/use_cache：自注意力增量解码时的 KV cache。
        kv_proj       ：交叉注意力的 K/V 预投影缓存（memory 不变时可只算一次，D9）。
        返回 (out, present)；不启用 cache 时 present 为 None。
        """
        B, T, C = x.shape
        hs = C // self.n_head
        if kv is None:
            qkv = self.qkv(x)
            q, k, v = qkv.split(C, dim=2)
            if past is not None:      # past 以 (B, S, C) 未分头形式存储
                pk, pv = past
                k = torch.cat([pk, k], dim=1)
                v = torch.cat([pv, v], dim=1)
            S = k.shape[1]
            present = (k, v) if use_cache else None
        else:
            q = self.qkv(x)[..., :C]
            if kv_proj is not None:
                k, v = kv_proj
                present = None
            else:
                proj = self.qkv(kv)
                k, v = proj[..., C:2 * C], proj[..., 2 * C:]
                present = (k, v) if use_cache else None
            S = k.shape[1]
        q = q.reshape(B, T, self.n_head, hs).transpose(1, 2)
        k = k.reshape(B, S, self.n_head, hs).transpose(1, 2)
        v = v.reshape(B, S, self.n_head, hs).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop if self.training else 0.0,
            is_causal=is_causal and kv is None and past is None and T > 1)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C)), present


class Block(nn.Module):
    """Pre-norm Transformer block。cross=True 带交叉注意力；use_moe=True 换 MoE FFN。"""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0,
                 cross: bool = False, use_moe: bool = False,
                 moe_kw: dict | None = None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, dropout)
        self.cross = cross
        if cross:
            self.ln_x = nn.LayerNorm(d_model)
            self.xattn = CausalSelfAttention(d_model, n_head, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.use_moe = use_moe
        if use_moe:
            self.mlp = MoEFeedForward(d_model, 4 * d_model, dropout=dropout,
                                      **(moe_kw or {}))
        else:
            self.mlp = nn.Sequential(
                nn.Linear(d_model, 4 * d_model), nn.GELU(),
                nn.Linear(4 * d_model, d_model), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None,
                past=None, use_cache: bool = False, style=None, xpast=None):
        """返回 (x, present, aux_loss, xpresent)。

        present / xpresent 为自注意力 / 交叉注意力的 KV cache（未启用时为 None）。
        """
        h, present = self.attn(self.ln1(x), past=past, use_cache=use_cache)
        x = x + h
        xpresent = None
        if self.cross and memory is not None:
            h, xpresent = self.xattn(self.ln_x(x), kv=memory, is_causal=False,
                                     use_cache=use_cache, kv_proj=xpast)
            x = x + h
        aux = x.new_zeros(())
        if self.use_moe:
            m, aux = self.mlp(self.ln2(x), style=style)
            x = x + m
        else:
            x = x + self.mlp(self.ln2(x))
        return x, present, aux, xpresent


# ---------------------------------------------------------------- 1. GPT 剧本生成

@dataclass
class GPTConfig:
    vocab_size: int = 32768
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    dropout: float = 0.1
    use_moe: bool = False
    moe_kw: dict = field(default_factory=dict)


class GPT(nn.Module):
    """仅解码器 Transformer（GPT 风格），自回归语言建模，支持 KV cache 与 MoE。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            Block(cfg.d_model, cfg.n_head, cfg.dropout,
                  use_moe=cfg.use_moe, moe_kw=cfg.moe_kw)
            for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # 权重共享
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                past: list | None = None, use_cache: bool = False,
                style: torch.Tensor | int | None = None):
        """返回 (logits, loss, presents, aux_loss)。past 为各层 (k,v) 列表。"""
        B, T = idx.shape
        offset = 0 if past is None else past[0][0].shape[1]  # past 为 (B, S, C)
        pos = torch.arange(offset, offset + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        presents: list = []
        aux = x.new_zeros(())
        for i, blk in enumerate(self.blocks):
            p = past[i] if past is not None else None
            x, present, a, _ = blk(x, past=p, use_cache=use_cache, style=style)
            presents.append(present)
            aux = aux + a
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-100)
        return logits, loss, presents if use_cache else None, aux

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new: int, temperature: float = 0.9,
                 top_k: int = 50, top_p: float = 0.95, eos_id: int | None = None,
                 style: torch.Tensor | int | None = None) -> torch.Tensor:
        """top-k + nucleus 采样，KV cache 增量解码（每步只算新 token）。"""
        self.eval()
        past = None
        cur = idx[:, -self.cfg.block_size:]
        for _ in range(max_new):
            logits, _, past, _ = self(cur, past=past, use_cache=True, style=style)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            if top_p < 1.0:
                s_logits, s_idx = torch.sort(logits, descending=True)
                cum = torch.cumsum(F.softmax(s_logits, dim=-1), dim=-1)
                remove = cum > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                logits = logits.scatter(1, s_idx, s_logits.masked_fill(remove, float("-inf")))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
            cur = nxt  # 增量：下一步只喂新 token
            if eos_id is not None and (nxt == eos_id).all():
                break
        return idx


# ---------------------------------------------------------------- 2. 剧本优化 Transformer

@dataclass
class OptimizerConfig:
    vocab_size: int = 32768
    block_size: int = 1024
    n_layer: int = 6
    n_head: int = 8
    d_model: int = 512
    dropout: float = 0.1


class ScriptOptimizer(nn.Module):
    """编码器-解码器 Transformer：原始剧本文本 -> 结构化 JSON 字符串。"""

    def __init__(self, cfg: OptimizerConfig):
        super().__init__()
        self.cfg = cfg
        self.src_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.tgt_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.encoder = nn.ModuleList(
            Block(cfg.d_model, cfg.n_head, cfg.dropout) for _ in range(cfg.n_layer))
        self.decoder = nn.ModuleList(
            Block(cfg.d_model, cfg.n_head, cfg.dropout, cross=True) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(GPT._init)

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(src.shape[1], device=src.device)
        h = self.src_emb(src) + self.pos_emb(pos)
        for blk in self.encoder:
            h, _, _, _ = blk(h)
        return h

    def decode_step(self, tgt: torch.Tensor, memory: torch.Tensor,
                    past: list | None = None, use_cache: bool = False,
                    xpast: list | None = None):
        """解码一步（支持增量）：返回 (logits, presents, xpresents)。

        D9：旧实现每个解码步都对**整段前缀**重做一次全量前向，且交叉注意力
        每步重新投影整段 memory（O(T²) 复杂度）。这里支持
        - 自注意力 KV cache（past）
        - 交叉注意力 K/V 预投影缓存（xpast，memory 不变时只算一次）
        首步传 past=None/xpast=None 即可，缓存由返回值带出。
        """
        offset = 0 if past is None else past[0][0].shape[1]
        pos = torch.arange(offset, offset + tgt.shape[1], device=tgt.device)
        h = self.tgt_emb(tgt) + self.pos_emb(pos)
        presents: list = []
        xpresents: list = []
        for i, blk in enumerate(self.decoder):
            p = past[i] if past is not None else None
            xp = xpast[i] if xpast is not None else None
            h, present, _, xpresent = blk(h, memory, past=p, use_cache=use_cache, xpast=xp)
            presents.append(present)
            xpresents.append(xpresent)
        return self.head(self.ln_f(h)), presents, xpresents

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor, tgt_out: torch.Tensor):
        memory = self.encode(src)
        logits, _, _ = self.decode_step(tgt_in, memory)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                               ignore_index=-100)
        return logits, loss


# ---------------------------------------------------------------- 3. JSON Schema 约束解码

# 剧本 JSON Schema（键约束 + 值类型约束）
SCRIPT_SCHEMA: dict = {
    "title": "str",
    "characters": [{"name": "str", "description": "str"}],
    "scenes": [{"id": "int", "description": "str", "action": "str",
                "dialogue": [{"character": "str", "line": "str",
                              "emotion": "str"}]}],
}


class _Ctx:
    """解析上下文：容器类型 + 对象内期望（键 / 冒号 / 值 / 逗号）。

    `last_key` 显式记录"最近一个已完成的键名"：旧实现用
    `list(used_keys)[-1]` 取 set 的最后一个元素——set 无序，取到哪个键
    完全看哈希，嵌套对象的 Schema 会随机错配（A3）。
    """

    __slots__ = ("kind", "expect", "allowed_keys", "value_schema", "used_keys",
                 "last_key")

    def __init__(self, kind: str, schema):
        self.kind = kind            # "obj" | "arr"
        self.expect = "key" if kind == "obj" else "value"
        self.value_schema = schema
        if kind == "obj":
            self.allowed_keys = list(schema.keys())
            self.used_keys: set[str] = set()
        else:
            self.allowed_keys = []
            self.used_keys = set()
        self.last_key: str | None = None


class SchemaJSONDecoder:
    """JSON Schema 状态机约束解码（文档 §10.2 伪代码 1 的 v14 升级版）。

    相对括号级状态机的增强：
    - 对象内只允许 Schema 声明的键名（按前缀匹配 token）
    - 值位置按 Schema 类型约束（字符串/数字/对象/数组）
    """

    def __init__(self, tokenizer, schema: dict | None = None):
        self.tok = tokenizer
        self.schema = schema or SCRIPT_SCHEMA
        # D8：直接从分词器词表构建 id->文本（旧实现逐 id 调 decode()，
        # 每次都要重建特殊 token 集合、走一遍 UTF-8 解码，O(V) 次开销巨大）
        specials = getattr(tokenizer, "SPECIAL_BYTES", None)
        id2tok = getattr(tokenizer, "id2tok", None)
        self._id_text: dict[int, str] = {}
        if id2tok is not None:
            for i, raw in id2tok.items():
                if specials and raw in specials:
                    continue
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue          # 半个多字节字符：留待后续 token 补齐
                if text:
                    self._id_text[int(i)] = text
        else:   # 兼容非 BPETokenizer 的实现
            for i in range(tokenizer.real_vocab_size):
                t = tokenizer.decode([i])
                if t:
                    self._id_text[i] = t

    # ---------------------------------------------------------- 状态解析

    def _parse(self, text: str) -> tuple[list[_Ctx], bool, str]:
        """解析已生成文本，返回 (上下文栈, 是否在字符串中, 当前未完成 token 文本)。"""
        stack: list[_Ctx] = []
        in_str = esc = False
        pending = ""           # 当前字符串 token 的已生成部分
        for ch in text:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                    if stack and stack[-1].kind == "obj" and stack[-1].expect == "key":
                        stack[-1].used_keys.add(pending)
                        stack[-1].last_key = pending      # A3：显式记录键名
                        stack[-1].expect = "colon"
                    elif stack:
                        stack[-1].expect = "comma"
                    pending = ""
                else:
                    pending += ch
                continue
            if ch.isspace():
                continue
            if ch == '"':
                in_str = True
                pending = ""
            elif ch == "{":
                schema = self._child_schema(stack)
                stack.append(_Ctx("obj", schema if isinstance(schema, dict) else {}))
            elif ch == "[":
                schema = self._child_schema(stack)
                item = schema[0] if isinstance(schema, list) and schema else "any"
                stack.append(_Ctx("arr", item))
            elif ch in "}]":
                if stack:
                    stack.pop()
                if stack:
                    stack[-1].expect = "comma"
            elif ch == ":":
                if stack:
                    stack[-1].expect = "value"
            elif ch == ",":
                if stack:
                    stack[-1].expect = "key" if stack[-1].kind == "obj" else "value"
            else:  # 数字 / true / false / null
                if stack:
                    stack[-1].expect = "comma"
        return stack, in_str, pending

    def _child_schema(self, stack: list[_Ctx]):
        if not stack:
            return self.schema
        top = stack[-1]
        if top.kind == "obj" and top.expect == "value":
            # 用显式记录的键名查 schema（A3：不再依赖 set 的任意顺序）
            key = top.last_key
            return top.value_schema.get(key, "any") if isinstance(top.value_schema, dict) \
                else "any"
        if top.kind == "arr":
            return top.value_schema
        return "any"

    # ---------------------------------------------------------- 掩码生成

    def allowed_mask(self, prefix_text: str, vocab_size: int,
                     device: torch.device) -> torch.Tensor:
        stack, in_str, pending = self._parse(prefix_text)
        mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        if in_str:
            if stack and stack[-1].kind == "obj" and stack[-1].expect == "key":
                # 键名约束：只能续写 allowed_keys 的前缀
                remaining = [k for k in stack[-1].allowed_keys
                             if k not in stack[-1].used_keys]
                allowed_ids = self._key_prefix_ids(remaining, pending)
                if allowed_ids:
                    mask[torch.tensor([i for i in allowed_ids if i < vocab_size],
                                      device=device)] = True
                    return mask
            mask[:] = True    # 字符串值内部不限制
            return mask
        if not stack:
            allowed = set('{')
        else:
            top = stack[-1]
            if top.expect == "key":
                remaining = [k for k in top.allowed_keys if k not in top.used_keys]
                if not remaining:
                    allowed = {"}"}
                else:
                    allowed = {'"', "}"}
            elif top.expect == "colon":
                allowed = {":"}
            elif top.expect == "value":
                schema = top.value_schema if top.kind == "obj" else top.value_schema
                allowed = self._value_start_chars(schema)
            else:  # comma
                allowed = {"}", "]"} if top.kind == "arr" else {",", "}"}
                if top.kind == "arr":
                    allowed.add(",")
        ids = [i for i, t in self._id_text.items()
               if t and t[0] in allowed and i < vocab_size]
        if ids:
            mask[torch.tensor(ids, device=device)] = True
        else:
            mask[:] = True
        return mask

    @staticmethod
    def _value_start_chars(schema) -> set[str]:
        if isinstance(schema, dict):
            return {"{"}
        if isinstance(schema, list):
            return {"["}
        if schema == "str":
            return {'"'}
        if schema == "int" or schema == "float":
            return set("-0123456789")
        return set('{["-0123456789tfn')

    def _key_prefix_ids(self, keys: list[str], pending: str) -> list[int]:
        """能把当前 pending 续写成某个合法键的 token id。"""
        out = []
        for tid, text in self._id_text.items():
            cand = pending + text
            if any(k.startswith(cand) or cand.startswith(k) for k in keys) or \
               any(k.startswith(cand.rstrip('"')) for k in keys):
                out.append(tid)
            elif text.startswith('"') or text.endswith('"'):
                # 引号 token：pending 为空允许开始引号；pending 匹配某键允许结束引号
                if (not pending and text.startswith('"')) or \
                   (any(k == pending for k in keys) and text.endswith('"')):
                    out.append(tid)
        return out

    # ---------------------------------------------------------- 解码

    @torch.no_grad()
    def _decode_loop(self, model: ScriptOptimizer, src: torch.Tensor, bos_id: int,
                     eos_id: int, max_len: int, mask_fn=None) -> bytearray:
        """增量贪婪解码公共循环：KV cache + 逐 token 字节累积（D9）。

        mask_fn(text, vocab_size, device) -> BoolMask；None 表示不约束。
        """
        model.eval()
        memory = model.encode(src)
        ys = [bos_id]
        past = xpast = None
        buf = bytearray()
        specials = getattr(self.tok, "SPECIAL_BYTES", None)
        id2tok = getattr(self.tok, "id2tok", None)
        for _ in range(max_len):
            cur = torch.tensor([[ys[-1]]], device=src.device)
            logits, past, xpast = model.decode_step(cur, memory, past=past,
                                                   use_cache=True, xpast=xpast)
            step = logits[:, -1]
            if mask_fn is not None:
                text = buf.decode("utf-8", errors="replace")
                mask = mask_fn(text, step.size(-1), step.device)
                if mask is not None:
                    step = step.masked_fill(~mask, float("-inf"))
            nxt = int(step.argmax(-1))
            ys.append(nxt)
            if nxt == eos_id:
                break
            if id2tok is not None:
                raw = id2tok.get(nxt)
                if raw is not None and (specials is None or raw not in specials):
                    buf.extend(raw)
            else:
                buf.extend(self.tok.decode([nxt]).encode("utf-8"))
        return buf

    @torch.no_grad()
    def generate_json(self, model: ScriptOptimizer, src: torch.Tensor,
                      bos_id: int, eos_id: int, max_len: int = 2048,
                      schema: dict | None = None) -> str:
        """约束贪婪解码：每步在 Schema 合法 token 中取 argmax，最后提取 JSON。"""
        prev = self.schema
        if schema is not None:
            self.schema = schema
        try:
            buf = self._decode_loop(model, src, bos_id, eos_id, max_len,
                                    mask_fn=self.allowed_mask)
        finally:
            self.schema = prev
        return extract_json(buf.decode("utf-8", errors="replace"))

    @torch.no_grad()
    def generate_free(self, model: ScriptOptimizer, src: torch.Tensor,
                      bos_id: int, eos_id: int, max_len: int = 256) -> str:
        """无 Schema 约束的自由文本生成（供 TextGenerator.generate_text 使用）。"""
        buf = self._decode_loop(model, src, bos_id, eos_id, max_len, mask_fn=None)
        return buf.decode("utf-8", errors="replace")


def extract_json(text: str) -> str:
    """从模型输出中提取第一个完整 JSON 对象；失败时返回最小合法骨架。"""
    start = text.find("{")
    if start < 0:
        return json.dumps({"title": "", "scenes": [], "characters": []},
                          ensure_ascii=False)
    depth = 0
    in_str = esc = False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    break
    return json.dumps({"title": "", "scenes": [], "characters": []}, ensure_ascii=False)


# ---------------------------------------------------------------- 4. 文本生成入口

class TextGenerator:
    """把 (编码器-解码器语言模型, 分词器) 包成统一的 prompt -> 文本 生成器。

    上游（开放域图元分解 / 自适应分辨率决策）一直调用 `decoder.generate_text`
    和 `decoder.generate_json`，但这两个方法在旧代码里**任何类上都不存在**
    （B16/G14）：调用点被 try/except 吞掉，LLM 决策路径永远静默退化成启发式。
    本类补齐这一入口。
    """

    def __init__(self, model: ScriptOptimizer, tokenizer, device=None,
                 max_prompt: int = 512):
        self.model = model
        self.tok = tokenizer
        self.device = torch.device(device) if device is not None else next(
            model.parameters()).device
        self.max_prompt = max_prompt
        self.decoder = SchemaJSONDecoder(tokenizer)

    def _src(self, prompt: str) -> torch.Tensor:
        block = int(getattr(getattr(self.model, "cfg", None), "block_size", 1024) or 1024)
        limit = max(8, min(self.max_prompt, block - 8))
        ids = self.tok.encode(str(prompt), add_bos=True)[:limit]
        return torch.tensor([ids], device=self.device)

    @torch.no_grad()
    def generate_json(self, prompt: str, schema: dict | None = None,
                      max_new: int = 256) -> str:
        """按（可选）Schema 约束生成 JSON 文本。"""
        return self.decoder.generate_json(
            self.model, self._src(prompt), self.tok.bos_id, self.tok.eos_id,
            max_len=max_new, schema=schema)

    @torch.no_grad()
    def generate_text(self, prompt: str, max_new: int = 256) -> str:
        """自由文本生成（提示词里要求 JSON 时，模型会输出 JSON 片段）。"""
        return self.decoder.generate_free(
            self.model, self._src(prompt), self.tok.bos_id, self.tok.eos_id,
            max_len=max_new)


# ---------------------------------------------------------------- 5. 文本条件编码器

class TextConditioner(nn.Module):
    """轻量 Transformer 编码器：文本 -> 条件嵌入（供扩散/GNN 模型使用）。"""

    def __init__(self, vocab_size: int = 32768, d_model: int = 256,
                 n_head: int = 4, n_layer: int = 4, max_len: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_head) for _ in range(n_layer))
        self.ln = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.shape[1], device=ids.device)
        h = self.emb(ids) + self.pos(pos)
        for blk in self.blocks:
            h, _, _, _ = blk(h)
        return self.ln(h).mean(dim=1)  # (B, d_model)


# 向后兼容别名（v13 名称）
ConstrainedJSONDecoder = SchemaJSONDecoder
