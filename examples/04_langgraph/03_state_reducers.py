"""03 · 状态合并规则：reducer、并行扇出、消息列表。

对应章节：第 21 章 LangGraph 基础（状态与 reducer）、第 22 章 并行分支。

运行：
    python 04_langgraph/03_state_reducers.py
"""

from __future__ import annotations

import operator
import sys
from pathlib import Path
from typing import Annotated, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from common.utils import banner, kv, step


class State(TypedDict):
    question: str
    # Annotated[..., operator.add]：节点返回列表时是「追加」而不是「覆盖」
    findings: Annotated[list[str], operator.add]
    messages: Annotated[list[BaseMessage], add_messages]


def make_worker(name: str, note: str):
    def worker(state: State) -> dict:
        return {
            "findings": [f"{name}: {note}"],
            "messages": [AIMessage(content=f"{name} 已完成分析")],
        }

    worker.__name__ = f"worker_{name}"
    return worker


def summarize(state: State) -> dict:
    bullets = "\n".join(f"- {item}" for item in state["findings"])
    return {"messages": [AIMessage(content=f"汇总：\n{bullets}")]}


def build_graph():
    builder = StateGraph(State)
    builder.add_node("cost", make_worker("成本", "向量库存储成本随块数线性增长"))
    builder.add_node("quality", make_worker("质量", "块太碎会丢上下文，召回率反而下降"))
    builder.add_node("latency", make_worker("延迟", "重排 rerank 会增加 200~400ms"))
    builder.add_node("summarize", summarize)

    # 一个入口连三条边：三个节点并行执行，结果按 reducer 合并
    for node in ("cost", "quality", "latency"):
        builder.add_edge(START, node)
        builder.add_edge(node, "summarize")
    builder.add_edge("summarize", END)
    return builder.compile()


def main() -> None:
    banner("03 · Reducer 与并行扇出")

    graph = build_graph()
    result = graph.invoke({"question": "RAG 索引方案怎么权衡？", "findings": [], "messages": [HumanMessage(content="开始")]})

    step("并行结果合并（顺序不保证，取决于调度）")
    for item in result["findings"]:
        print(f"  · {item}")

    step("消息列表由 add_messages 维护")
    for message in result["messages"]:
        kv(type(message).__name__, str(message.content).replace("\n", " ")[:70])

    kv("消息总数", len(result["messages"]))
    print("\n  去掉 Annotated[..., operator.add] 会怎样？三人并行写同一字段，最后只剩一个结果。")
    print("  add_messages 额外做了按 id 去重与更新，专门伺候对话历史。")


if __name__ == "__main__":
    main()
