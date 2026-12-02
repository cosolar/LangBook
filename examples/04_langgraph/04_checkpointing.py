"""04 · 检查点：多轮记忆、断点续跑、时间旅行。

对应章节：第 23 章 LangGraph 高阶（持久化与检查点）、第 11 章 Memory。

运行：
    python 04_langgraph/04_checkpointing.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    turns: int


def chat(state: State) -> dict:
    model = get_chat_model(temperature=0.3)
    reply = model.invoke(state["messages"])
    return {"messages": [reply], "turns": state.get("turns", 0) + 1}


def build_graph():
    builder = StateGraph(State)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    # 检查点在每次节点执行后保存一份状态快照
    return builder.compile(checkpointer=InMemorySaver())


def main() -> None:
    banner("04 · 检查点与多轮记忆")

    graph = build_graph()
    # thread_id 就是会话 id：不同用户、不同会话靠它隔离
    config = {"configurable": {"thread_id": "user-42"}}

    step("第 1 轮")
    r1 = graph.invoke({"messages": [("human", "我叫小林，在做客服系统。")]}, config)
    kv("turns", r1["turns"])
    kv("reply", preview(r1["messages"][-1].content, 120))

    step("第 2 轮（只传新消息，历史自动带上）")
    r2 = graph.invoke({"messages": [("human", "我叫什么？在做什么项目？")]}, config)
    kv("turns", r2["turns"])
    kv("reply", preview(r2["messages"][-1].content, 160))

    step("读当前快照")
    snapshot = graph.get_state(config)
    kv("checkpoint_id", snapshot.config["configurable"].get("checkpoint_id"))
    kv("消息条数", len(snapshot.values["messages"]))
    kv("下一步", snapshot.next or "(已结束)")

    step("时间旅行：历史上每个检查点都能回到")
    history = list(graph.get_state_history(config))
    kv("快照数", len(history))
    for item in history[:4]:
        kv(item.config["configurable"].get("checkpoint_id", "")[-12:], f"turns={item.values.get('turns')} step={item.metadata.get('step')}")

    print("\n  换 thread_id 就是换会话；把 InMemorySaver 换成 SqliteSaver/PostgresSaver，")
    print("  进程重启后历史仍在——第 52 章部署时这一步是必选项。")


if __name__ == "__main__":
    main()
