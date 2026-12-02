"""项目一 · 可运行的 RAG 助手（命令行版）

对应章节：第 15 章 综合实战、第 41 章 企业知识库问答系统。

和 02_core/02_rag_pipeline.py 的区别：
    那个用来讲机制，这个按项目组织：索引构建、检索、答案、引用、评测入口都分开，
    并且每个回答都能追到「哪一段、来自哪个文件、相似度多少」。

运行：
    python 06_projects/01_rag_service.py
    python 06_projects/01_rag_service.py --question "发票怎么开？"
    LANGBOOK_OFFLINE=1 python 06_projects/01_rag_service.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.config import DATA_DIR, settings
from common.llm import get_chat_model, get_embeddings
from common.utils import banner, kv, preview, step

SYSTEM = """你是星尘科技的知识库助手。规则：
1. 只依据「检索片段」回答，片段里没有的信息一律说"资料中没有提到"；
2. 每个结论后面用 [序号] 标注来源，序号与片段编号一致；
3. 回答控制在 200 字内，先给结论再给依据。"""


@dataclass
class AskResult:
    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)


def build_store(chunk_size: int = 320, overlap: int = 60) -> InMemoryVectorStore:
    """离线也能建索引：没有密钥时用本地哈希向量。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    documents = [
        Document(id=path.stem, page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})
        for path in sorted(DATA_DIR.glob("*.md"))
    ]
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{chunk.metadata['source']}#{index}"

    store = InMemoryVectorStore(embedding=get_embeddings())
    store.add_documents(chunks)
    return store


def ask(store: InMemoryVectorStore, question: str, k: int = 4) -> AskResult:
    hits = store.similarity_search_with_score(question, k=k)
    if not hits:
        return AskResult(question, "知识库里没有找到相关内容。", [])

    context = "\n\n".join(
        f"[{index}]（{doc.metadata['source']}）\n{doc.page_content.strip()}"
        for index, (doc, _) in enumerate(hits, 1)
    )
    sources = [
        {
            "index": index,
            "source": doc.metadata["source"],
            "chunk_id": doc.metadata.get("chunk_id"),
            "score": round(float(score), 4),
            "preview": preview(doc.page_content, 80),
        }
        for index, (doc, score) in enumerate(hits, 1)
    ]

    if settings.offline or not settings.has_key:
        return AskResult(question, "（离线模式：只返回检索结果，未调用模型生成）", sources)

    reply = get_chat_model(temperature=0).invoke(
        [SystemMessage(content=SYSTEM), HumanMessage(content=f"检索片段：\n{context}\n\n问题：{question}")]
    )
    return AskResult(question, reply.text.strip(), sources)


def format_answer(result: AskResult) -> str:
    lines = [f"Q: {result.question}", f"A: {result.answer}", "", "来源："]
    for source in result.sources:
        lines.append(f"  [{source['index']}] {source['source']} / {source['chunk_id']} / score={source['score']}")
        lines.append(f"      {source['preview']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="LangBook RAG 示例")
    parser.add_argument("--question", default="退款超期还能退吗？发票怎么开？")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    banner("项目一 · RAG 知识库助手")
    kv("config", f"{settings.model} | offline={settings.offline or not settings.has_key}")

    store = build_store()
    step(f"索引就绪，问题：{args.question}")
    result = ask(store, args.question, k=args.k)
    print(format_answer(result))

    step("可以接着做的事")
    print("  · 换 pgvector / Milvus 做持久化（第 08、37 章）")
    print("  · 加 rerank 与混合检索（第 09 章）")
    print("  · 把这套逻辑挂到 FastAPI（07_engineering/app.py）")


if __name__ == "__main__":
    main()
