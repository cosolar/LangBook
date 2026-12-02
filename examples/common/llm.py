"""模型工厂：一处设置超时、重试、base_url，示例正文不再重复。

对应章节：第 05 章 Model I/O、第 03 章 环境搭建。
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from common.config import require_api_key, settings


def get_chat_model(
    *,
    temperature: float | None = None,
    model: str | None = None,
    **kwargs,
) -> ChatOpenAI:
    """返回一个走 OpenAI 兼容协议的聊天模型。

    换厂商只改 .env 里的 OPENAI_BASE_URL 与 OPENAI_MODEL；
    温度默认取配置值（默认 0），需要创作型输出时显式传 temperature=0.8。
    """
    init_kwargs: dict = {
        "model": model or settings.model,
        "temperature": settings.temperature if temperature is None else temperature,
        "api_key": require_api_key(),
        "timeout": 60,
        "max_retries": 2,
    }
    if settings.base_url:
        init_kwargs["base_url"] = settings.base_url
    init_kwargs.update(kwargs)
    return ChatOpenAI(**init_kwargs)


def get_embeddings():
    """有密钥用真实 embedding，没有则退回本地哈希向量，保证 RAG 示例离线可跑。"""
    from langchain_openai import OpenAIEmbeddings

    from common.embeddings import HashingEmbeddings

    if settings.offline or not settings.has_key:
        return HashingEmbeddings()

    kwargs: dict = {"model": settings.embedding_model, "api_key": settings.api_key}
    if settings.base_url:
        kwargs["base_url"] = settings.base_url
    return OpenAIEmbeddings(**kwargs)
