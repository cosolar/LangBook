"""02 · 提示词模板：变量、历史占位符与部分绑定。

对应章节：第 06 章 提示词工程。

运行：
    python 01_basics/02_prompt_template.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from common.llm import get_chat_model
from common.utils import banner, preview, step


def build_prompt() -> ChatPromptTemplate:
    """把提示词拆成「固定角色 + 可变历史 + 本轮问题」三段。

    MessagesPlaceholder 是模板里唯一能塞"消息列表"的占位符；
    对话历史不适合拼成字符串，拼了会丢掉角色信息。
    """
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是一名{role}，面向{audience}写答案。"
                "风格要求：{style}。只输出答案本身，不要复述问题。",
            ),
            MessagesPlaceholder("history", optional=True),
            ("human", "{question}"),
        ]
    )


def main() -> None:
    banner("02 · 提示词模板与 LCEL 串联")

    prompt = build_prompt()
    # partial 把不常变的变量固定下来，调用时只传问题
    prompt = prompt.partial(role="资深 Python 工程师", audience="刚接触大模型的开发者", style="先结论后理由，不超过 120 字")

    step("模板渲染结果（不调模型也能看）")
    rendered = prompt.format_messages(question="RAG 和微调该怎么选？")
    for message in rendered:
        print(f"  [{message.type}] {preview(message.content, 160)}")

    model = get_chat_model(temperature=0)
    chain = prompt | model | StrOutputParser()

    step("调用链：prompt | model | StrOutputParser")
    answer = chain.invoke({"question": "RAG 和微调该怎么选？"})
    print(f"  {preview(answer, 300)}")

    step("带上历史再问一次")
    history = [
        ("human", "我们公司文档每月更新一次。"),
        ("ai", "了解，文档更新频率会影响检索策略和索引重建方案。"),
    ]
    answer2 = chain.invoke({"question": "那还需要微调吗？", "history": history})
    print(f"  {preview(answer2, 300)}")


if __name__ == "__main__":
    main()
