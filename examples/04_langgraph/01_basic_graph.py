"""01 · 第一个状态图：节点、边、编译、执行。

对应章节：第 20 章 LangGraph 架构、第 21 章 LangGraph 基础。

运行：
    python 04_langgraph/01_basic_graph.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

QUESTIONS = {
    "报销": "费用发生后 30 天内提交，财务每月 15 日、30 日集中付款。",
    "年假": "满 1 年 5 天、满 3 年 10 天，未休完可顺延至次年 3 月 31 日。",
}


class State(TypedDict):
    """图的共享状态：每个节点读它、返回增量，框架负责合并。"""

    question: str
    context: str
    answer: str


def retrieve(state: State) -> dict:
    """① 检索节点：从知识里找相关片段（这里用关键词模拟）。"""
    hits = [text for key, text in QUESTIONS.items() if key in state["question"]]
    return {"context": "\n".join(hits) or "没有找到相关资料"}


def answer(state: State) -> dict:
    """② 生成节点：只依据检索到的内容回答。"""
    model = get_chat_model(temperature=0)
    messages = [
        SystemMessage(content="只依据资料回答；资料没有就说没查到，不要编。"),
        HumanMessage(content=f"资料：{state['context']}\n\n问题：{state['question']}"),
    ]
    return {"answer": model.invoke(messages).text}


def build_graph():
    builder = StateGraph(State)
    builder.add_node("retrieve", retrieve)
    builder.add_node("answer", answer)
    builder.add_edge(START, "retrieve")       # 入口
    builder.add_edge("retrieve", "answer")    # 顺序边
    builder.add_edge("answer", END)           # 出口
    return builder.compile()


def main() -> None:
    banner("01 · 最小状态图")

    graph = build_graph()

    step("图结构（可直接贴进 Markdown 渲染）")
    print("\n".join(graph.get_graph().draw_mermaid().splitlines()[:14]))

    step("执行")
    result = graph.invoke({"question": "年假没休完怎么办？"})
    kv("question", result["question"])
    kv("context", preview(result["context"], 80))
    kv("answer", preview(result["answer"], 200))

    print("\n  注意：节点返回的是「增量」，不是整份 state；")
    print("  没有 reducer 的字段会被后写的值覆盖——这是新手最常见的状态丢失原因。")


if __name__ == "__main__":
    main()
