"""02 · 一个完整的 RAG 流水线：切分 → 向量化 → 检索 → 带引用回答。

对应章节：第 09 章 RAG 检索增强生成、第 15 章 综合实战。

运行：
    python 02_core/02_rag_pipeline.py
    LANGBOOK_OFFLINE=1 python 02_core/02_rag_pipeline.py   # 只跑检索，不调模型
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.config import DATA_DIR, settings
from common.llm import get_chat_model, get_embeddings
from common.utils import banner, kv, preview, step

QUESTION = "出差住宿超标了怎么报销？年假没休完能留到明年吗？"

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是公司制度助手。只依据给定的资料回答；资料里没有的，直说没有查到。\n"
            "引用资料时用 [序号] 标注，例如：住宿超标需特批[2]。",
        ),
        ("human", "资料：\n{context}\n\n问题：{question}"),
    ]
)


def load_chunks(chunk_size: int = 300, overlap: int = 60) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    documents = [
        Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
        for p in sorted(DATA_DIR.glob("*.md"))
    ]
    return splitter.split_documents(documents)


def format_context(docs: list[Document]) -> str:
    """把检索结果拼成带编号的上下文，编号要和回答里的 [n] 对得上。"""
    lines = []
    for index, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        lines.append(f"[{index}]（来源：{source}）\n{doc.page_content.strip()}")
    return "\n\n".join(lines)


def main() -> None:
    banner("02 · RAG 全流程")

    chunks = load_chunks()
    kv("语料块数", len(chunks))

    embeddings = get_embeddings()
    kv("向量器", type(embeddings).__name__)

    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(chunks)
    retriever = store.as_retriever(search_kwargs={"k": 3})

    step("检索（带相似度分数）")
    hits = store.similarity_search_with_score(QUESTION, k=3)
    for doc, score in hits:
        print(f"  score={score:.4f}  {doc.metadata.get('source')}  {preview(doc.page_content, 90)}")

    if settings.offline or not settings.has_key:
        step("离线模式：跳过生成")
        print("  检索链路已验证。配好密钥后重跑即可看到带引用的回答。")
        return

    step("生成")
    chain = PROMPT | get_chat_model(temperature=0) | StrOutputParser()
    answer = chain.invoke({"context": format_context(retriever.invoke(QUESTION)), "question": QUESTION})
    print(f"  {answer.strip()}")

    step("这一条链的可改进点")
    print("  · 召回差 → 加混合检索 / rerank（第 09 章）")
    print("  · 答案飘 → 提高检索 k 并在提示词里要求逐条引用（第 15 章）")


if __name__ == "__main__":
    main()
