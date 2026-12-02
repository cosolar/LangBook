"""01 · 文档与切分：把长文变成可检索的块。

对应章节：第 07 章 数据与文档处理（Document 体系）。

运行：
    python 02_core/01_documents_splitter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.config import DATA_DIR
from common.utils import banner, kv, preview, step


def load_documents() -> list[Document]:
    """读取 data/ 下的 Markdown，每个文件一个 Document，文件名写进 metadata。"""
    documents: list[Document] = []
    for path in sorted(DATA_DIR.glob("*.md")):
        documents.append(
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={"source": path.name, "type": "markdown"},
            )
        )
    if not documents:
        raise SystemExit(f"没找到语料：{DATA_DIR}")
    return documents


def main() -> None:
    banner("01 · 文档切分")

    documents = load_documents()
    kv("文件数", len(documents))
    for document in documents:
        kv(document.metadata["source"], f"{len(document.page_content)} 字")

    step("切分参数怎么定")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,          # 块最大长度（按字符，中文大致等于字）
        chunk_overlap=60,        # 相邻块重叠，避免一句话被切断后两边都不完整
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],  # 中文要自己补标点
        add_start_index=True,    # 记录块在原文的起点，便于溯源
    )
    chunks = splitter.split_documents(documents)

    kv("块数", len(chunks))
    kv("平均长度", f"{sum(len(c.page_content) for c in chunks) / len(chunks):.0f} 字")

    step("块长什么样子")
    for chunk in chunks[:3]:
        meta = chunk.metadata
        print(f"  [{meta['source']} @{meta.get('start_index')}] {preview(chunk.page_content, 110)}")

    step("对照：切太碎会丢上下文")
    small = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=0).split_documents(documents)
    kv("chunk_size=80", f"{len(small)} 块，平均 {sum(len(c.page_content) for c in small) / len(small):.0f} 字")
    kv("块数膨胀", f"{len(small) / len(chunks):.1f}x")


if __name__ == "__main__":
    main()
