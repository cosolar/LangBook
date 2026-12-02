"""离线可用的确定性向量实现。

用「字符 n-gram + 哈希 + L2 归一化」模拟"词面相近 → 向量相近"。
它不是语义模型，只用于没有 API Key 时把 RAG 流程完整跑通；
在线环境请走 common.llm.get_embeddings() 返回的真实 embedding 模型。

对应章节：第 08 章 向量嵌入与检索、第 15 章 综合实战。
"""

from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

# 英文按词切，中文逐字切（中文没有空格，逐字 + 双字组合比整句哈希更稳）
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


class HashingEmbeddings(Embeddings):
    """固定维度、无网络、结果可复现的向量器。"""

    def __init__(self, dim: int = 256) -> None:
        if dim < 8:
            raise ValueError("dim 至少为 8")
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        grams = tokens + [f"{a}{b}" for a, b in zip(tokens, tokens[1:])]
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
