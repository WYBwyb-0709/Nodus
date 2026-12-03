"""tokenizer.py — 从零实现的字节级 BPE 分词器。

- 训练：统计相邻字节对合并（GPT 风格 pre-tokenization 正则）
- 词表：256 个字节 + 合并 token + 特殊 token，目标大小 32768
- 支持增量语料、保存/加载（JSON）
对应技术文档 §4.3（词表 32768，BPE）。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# GPT 风格分段：单词、数字、空白、标点、其它（对中文按单字/连续 CJK 处理）
PRE_TOKEN_RE = re.compile(
    r"\d+|[A-Za-z]+|[^\S\n]+|\n|[\u4e00-\u9fff]|[^\dA-Za-z\s\u4e00-\u9fff]",
    re.UNICODE,
)

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
# 特殊 token 的字节形式常量集：decode 热路径上不再每次重建生成器（B19）
SPECIAL_BYTES = frozenset(s.encode() for s in SPECIALS)


class BPETokenizer:
    def __init__(self, vocab_size: int = 32768):
        self.vocab_size = vocab_size
        self.merges: list[tuple[int, int]] = []   # 按优先级排列
        self.id2tok: dict[int, bytes] = {}
        self.tok2id: dict[bytes, int] = {}
        self._reset_base()

    # ---------------------------------------------------------- 内部

    def _reset_base(self):
        self.merges = []
        self.id2tok = {}
        self.tok2id = {}
        for i, s in enumerate(SPECIALS):
            self._add(s.encode())
        for b in range(256):
            self._add(bytes([b]))

    def _add(self, tok: bytes) -> int:
        if tok in self.tok2id:
            return self.tok2id[tok]
        idx = len(self.id2tok)
        self.id2tok[idx] = tok
        self.tok2id[tok] = idx
        return idx

    @staticmethod
    def _pre_tokenize(text: str) -> list[bytes]:
        return [m.group(0).encode("utf-8") for m in PRE_TOKEN_RE.finditer(text)]

    def _encode_word(self, word: bytes) -> list[int]:
        # D7：单个字节缺失时回退 <unk>，不要 KeyError 打断整条编码
        unk = self.tok2id[SPECIALS[3].encode()]
        ids = [self.tok2id.get(bytes([b]), unk) for b in word]
        for a, b in self.merges:
            merged = self.id2tok[a] + self.id2tok[b]
            if merged not in self.tok2id:
                continue
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    out.append(self.tok2id[merged])
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
            if len(ids) == 1:
                break
        return ids

    # ---------------------------------------------------------- 训练

    def train(self, texts: list[str], verbose: bool = False) -> None:
        """在语料上训练 BPE 合并规则，直到达到目标词表大小。

        L6：合并只在**含该字节对**的词上重扫描（旧实现对全部词重扫，
        每步 O(语料) × 步数，长语料上是平方级）。
        """
        self._reset_base()
        word_counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for w in self._pre_tokenize(text):
                ids = tuple(self.tok2id[bytes([b])] for b in w)
                word_counts[ids] += 1

        # 字节对 -> 计数 / 包含该对的词（增量维护）
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[tuple[int, ...]]] = {}
        for ids, cnt in word_counts.items():
            for i in range(len(ids) - 1):
                p = (ids[i], ids[i + 1])
                pair_counts[p] += cnt
                pair_words.setdefault(p, set()).add(ids)

        target_merges = self.vocab_size - len(self.id2tok)
        for step in range(max(0, target_merges)):
            if not pair_counts:
                break
            (a, b), _ = pair_counts.most_common(1)[0]
            merged_tok = self.id2tok[a] + self.id2tok[b]
            if merged_tok in self.tok2id:      # 已存在：丢弃该对，避免死循环
                pair_counts.pop((a, b), None)
                continue
            new_id = self._add(merged_tok)
            self.merges.append((a, b))

            for old in list(pair_words.get((a, b), ())):
                cnt = word_counts.get(old, 0)
                if not cnt:
                    continue
                out, i = [], 0
                while i < len(old):
                    if i + 1 < len(old) and old[i] == a and old[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(old[i])
                        i += 1
                new = tuple(out)
                if new == old:
                    continue
                # 旧词：撤销所有相邻对计数；新词：登记所有相邻对计数
                for i in range(len(old) - 1):
                    p = (old[i], old[i + 1])
                    pair_counts[p] -= cnt
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    pair_words.get(p, set()).discard(old)
                for i in range(len(new) - 1):
                    p = (new[i], new[i + 1])
                    pair_counts[p] += cnt
                    pair_words.setdefault(p, set()).add(new)
                del word_counts[old]
                word_counts[new] += cnt
            pair_counts.pop((a, b), None)
            pair_words.pop((a, b), None)
            if verbose and (step + 1) % 1000 == 0:
                print(f"[bpe] merges={step + 1}, vocab={len(self.id2tok)}")

    # ---------------------------------------------------------- 编解码

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2

    @property
    def unk_id(self) -> int:
        return 3

    @property
    def real_vocab_size(self) -> int:
        return len(self.id2tok)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for w in self._pre_tokenize(text):
            ids.extend(self._encode_word(w))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode_bytes(self, ids: list[int]) -> bytes:
        """id 序列 -> 原始字节（增量解码用，避免 utf-8 中途替换字符）。"""
        buf = bytearray()
        for i in ids:
            tok = self.id2tok.get(int(i))
            if tok is None or tok in SPECIAL_BYTES:
                continue
            buf.extend(tok)
        return bytes(buf)

    def decode(self, ids: list[int]) -> str:
        # D6：整段拼接后统一 utf-8 解码，落单的多字节字符用 replace（不抛异常）
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ---------------------------------------------------------- 持久化

    def save(self, path: str | Path) -> None:
        data = {
            "vocab_size": self.vocab_size,
            "tokens": [self.id2tok[i].hex() for i in range(len(self.id2tok))],
            "merges": self.merges,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(vocab_size=data["vocab_size"])
        tok.id2tok = {i: bytes.fromhex(h) for i, h in enumerate(data["tokens"])}
        tok.tok2id = {v: k for k, v in tok.id2tok.items()}
        tok.merges = [tuple(m) for m in data["merges"]]
        return tok
