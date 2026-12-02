"""02 · 条件边：让流程按状态分叉。

对应章节：第 22 章 LangGraph 进阶（条件边与路由）。

运行：
    python 04_langgraph/02_conditional_routing.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.graph import END, START, StateGraph

from common.utils import banner, kv, step

Route = Literal["billing", "technical", "sales", "fallback"]


class State(TypedDict):
    question: str
    route: Route
    answer: str


def classify(state: State) -> dict:
    """分类节点：真实项目用模型做意图识别，这里用关键词把机制讲清楚。"""
    question = state["question"]
    if any(word in question for word in ("钱", "发票", "退款", "价格")):
        route: Route = "billing"
    elif any(word in question for word in ("报错", "接口", "部署", "模型")):
        route = "technical"
    elif any(word in question for word in ("采购", "合同", "试用", "席位")):
        route = "sales"
    else:
        route = "fallback"
    return {"route": route}


def make_handler(route: Route, reply: str):
    def handler(state: State) -> dict:
        return {"answer": reply}

    handler.__name__ = f"handle_{route}"
    return handler


def pick_route(state: State) -> Route:
    """条件边函数：只读状态、返回下一个节点的名字。"""
    return state["route"]


def build_graph():
    builder = StateGraph(State)
    builder.add_node("classify", classify)
    builder.add_node("billing", make_handler("billing", "转账单组：退款 7 天内全退，超期按剩余天数比例退。"))
    builder.add_node("technical", make_handler("technical", "转技术支持：请提供报错栈与版本号（langgraph --version）。"))
    builder.add_node("sales", make_handler("sales", "转销售：企业版 20 席起，年付 8 折。"))
    builder.add_node("fallback", make_handler("fallback", "没听懂，能换个说法吗？"))

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        pick_route,
        {  # 显式声明映射：图才能被可视化，也避免路由名写错时静默失败
            "billing": "billing",
            "technical": "technical",
            "sales": "sales",
            "fallback": "fallback",
        },
    )
    for node in ("billing", "technical", "sales", "fallback"):
        builder.add_edge(node, END)
    return builder.compile()


def main() -> None:
    banner("02 · 条件路由")

    graph = build_graph()
    questions = [
        "专业版多少钱一年？能开发票吗？",
        "部署时报 connect timeout 怎么排查？",
        "我们要采购 50 个席位，有折扣吗？",
        "今天天气不错",
    ]

    for question in questions:
        step(question)
        result = graph.invoke({"question": question})
        kv("route", result["route"])
        kv("answer", result["answer"])

    print("\n  三个易错点：")
    print("  · 条件边函数必须返回已声明的分支名，返回 None 会以 INVALID_GRAPH 报错")
    print("  · 每个分支都要自己连到 END 或下一节点，否则图无法编译")
    print("  · 路由逻辑要可测：像 classify 这样纯函数化，才能单测覆盖")


if __name__ == "__main__":
    main()
