"""工程化 · 把示例包成 HTTP 服务（FastAPI）

对应章节：第 50 章 接口封装与服务化、第 53 章 容器化与云平台部署。

运行：
    uvicorn 07_engineering.app:app --reload --port 8000
    # 或
    python 07_engineering/app.py

接口：
    GET  /health         健康检查（含模型与运行模式）
    POST /chat           对话
    POST /rag            知识库问答（带来源）
    POST /chat/stream    流式对话（text/event-stream）
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from common.config import DATA_DIR, settings
from common.llm import get_chat_model, get_embeddings
from common.utils import preview

SYSTEM = "你是星尘科技的知识库助手。只依据给定资料回答，无法回答就直说没有查到。"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)


class RagRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    index: int
    source: str
    score: float
    preview: str


class RagResponse(BaseModel):
    answer: str
    sources: list[Source]


class ChatResponse(BaseModel):
    answer: str


state: dict = {}


def build_store() -> InMemoryVectorStore:
    splitter = RecursiveCharacterTextSplitter(chunk_size=320, chunk_overlap=60, separators=["\n\n", "\n", "。", "；", ""])
    documents = [
        Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})
        for path in sorted(DATA_DIR.glob("*.md"))
    ]
    store = InMemoryVectorStore(embedding=get_embeddings())
    store.add_documents(splitter.split_documents(documents))
    return store


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时建索引，别把第一次请求拖成 10 秒
    state["store"] = build_store()
    state["model"] = get_chat_model(temperature=0)
    yield
    state.clear()


app = FastAPI(title="LangBook RAG Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": settings.model,
        "offline": settings.offline or not settings.has_key,
        "chunks": len(getattr(state.get("store"), "store", {}) or {}),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if "model" not in state:
        raise HTTPException(status_code=503, detail="服务未就绪")
    model = get_chat_model(temperature=request.temperature)
    reply = model.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=request.message)])
    return ChatResponse(answer=reply.text.strip())


@app.post("/rag", response_model=RagResponse)
def rag(request: RagRequest) -> RagResponse:
    store: InMemoryVectorStore | None = state.get("store")
    if store is None:
        raise HTTPException(status_code=503, detail="索引未就绪")

    hits = store.similarity_search_with_score(request.question, k=request.k)
    context = "\n\n".join(f"[{i}]（{doc.metadata['source']}）\n{doc.page_content}" for i, (doc, _) in enumerate(hits, 1))
    reply = get_chat_model(temperature=0).invoke(
        [
            SystemMessage(content=SYSTEM + "引用资料时标注 [序号]。"),
            HumanMessage(content=f"资料：\n{context}\n\n问题：{request.question}"),
        ]
    )
    sources = [
        Source(index=i, source=doc.metadata["source"], score=round(float(score), 4), preview=preview(doc.page_content, 80))
        for i, (doc, score) in enumerate(hits, 1)
    ]
    return RagResponse(answer=reply.text.strip(), sources=sources)


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """SSE：前端用 EventSource 或 fetch + ReadableStream 消费。"""

    def event_source():
        model = get_chat_model(temperature=request.temperature)
        for chunk in model.stream([SystemMessage(content=SYSTEM), HumanMessage(content=request.message)]):
            if chunk.text:
                yield f"data: {json.dumps({'delta': chunk.text}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    # 直接传对象，避免 `07_engineering` 这种带数字前缀的目录名无法作为模块导入
    uvicorn.run(app, host="0.0.0.0", port=8000)
