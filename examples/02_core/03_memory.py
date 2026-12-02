"""03 · 对话记忆：手动维护历史 + 按预算裁剪。

对应章节：第 11 章 Memory：记忆与状态管理。

为什么不用 RunnableWithMessageHistory？
    1.x 里短期记忆的推荐落点是 LangGraph 的 checkpointer（见 04_langgraph/04_checkpointing.py）；
    这里先把"历史就是消息列表"这件事讲透，再看框架封装就不会迷糊。

运行：
    python 02_core/03_memory.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

SYSTEM = SystemMessage(content="你是差旅报销助手，回答简短，涉及金额时给出出处。")
MAX_CHARS = 1200  # 历史预算：按字符粗暴估计，生产环境应按 token 计

SCRIPTED = [
    "我上个月去上海出差，住宿 800 一晚，能报吗？",
    "那次是几号来着？我忘了。",
    "那超标的部分我需要自己出多少？",
]


def trim(messages: list[BaseMessage], budget: int = MAX_CHARS) -> list[BaseMessage]:
    """保留 system + 最近的若干轮，直到预算用完。

    必须成对保留 human/ai，否则会出现"只有回答没有提问"的怪历史。
    """
    kept: list[BaseMessage] = []
    used = 0
    for message in reversed(messages):
        cost = len(str(message.content))
        if used + cost > budget and kept:
            break
        kept.append(message)
        used += cost
    kept.reverse()
    return kept


def main() -> None:
    banner("03 · 对话记忆与裁剪")

    model = get_chat_model(temperature=0)
    history: list[BaseMessage] = []

    for turn, question in enumerate(SCRIPTED, 1):
        step(f"第 {turn} 轮：{question}")
        window = [SYSTEM] + trim(history) + [HumanMessage(content=question)]
        reply = model.invoke(window)

        history += [HumanMessage(content=question), AIMessage(content=reply.content)]

        kv("历史消息数", len(history))
        kv("历史字符数", sum(len(str(m.content)) for m in history))
        kv("本轮窗口", len(window))
        print(f"  AI: {preview(reply.content, 220)}")

    step("裁剪效果")
    kv("完整历史", f"{len(history)} 条 / {sum(len(str(m.content)) for m in history)} 字")
    trimmed = trim(history)
    kv("裁剪后", f"{len(trimmed)} 条 / {sum(len(str(m.content)) for m in trimmed)} 字")
    print("  被丢掉的旧消息不再进入上下文——这就是『模型怎么突然忘了』的根源。")


if __name__ == "__main__":
    main()
