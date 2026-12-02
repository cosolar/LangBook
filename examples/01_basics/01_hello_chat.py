"""01 · 第一次调用：消息、角色与多轮对话。

对应章节：第 05 章 Model I/O（5.1 消息体系）。

运行：
    python 01_basics/01_hello_chat.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from common.config import summary
from common.llm import get_chat_model
from common.utils import banner, kv, preview, show_usage, step


def main() -> None:
    banner("01 · 一次最小可用的模型调用")
    kv("config", summary())

    model = get_chat_model(temperature=0.3)

    # 三条消息构成一次请求：system 定角色，human 提问题。
    messages = [
        SystemMessage(content="你是一位只讲干货的技术讲师，回答不超过 80 字。"),
        HumanMessage(content="用一句话解释 LangChain 里的 Runnable 是什么。"),
    ]

    step("第 1 轮")
    reply = model.invoke(messages)
    print(f"  {preview(reply.content)}")
    show_usage(reply)

    # 多轮对话的关键：把上一轮的回答塞回消息列表，模型才有上下文。
    messages += [
        AIMessage(content=reply.content),
        HumanMessage(content="那它和普通函数调用最大的区别是什么？"),
    ]

    step("第 2 轮（带上文）")
    reply2 = model.invoke(messages)
    print(f"  {preview(reply2.content)}")

    step("消息列表")
    for message in messages + [reply2]:
        print(f"  - {type(message).__name__}: {preview(message.content, 60)}")


if __name__ == "__main__":
    main()
