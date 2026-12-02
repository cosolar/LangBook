"""06 · Map-Reduce：Send 动态扇出，把 n 个子任务并行跑完再汇总。

对应章节：第 22 章 LangGraph 进阶（Send API）、第 24 章 12 种工作流模式。

和固定并行（03 号示例）的区别：
    固定并行在编译期就知道有几条边；
    Send 在运行期由状态决定扇出几条，适合「一批文档」「一批工单」这种数量不定的场景。

运行：
    python 04_langgraph/06_map_reduce.py
"""

from __future__ import annotations

import operator
import sys
from pathlib import Path
from typing import Annotated, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

COMPETITORS = ["LangChain", "LangGraph", "LlamaIndex"]


class State(TypedDict):
    topic: str
    items: list[str]
    findings: Annotated[list[str], operator.add]
    summary: str


def plan(state: State) -> dict:
    """拆解任务：这里固定成三个竞品，真实场景可让模型从需求里拆。"""
    return {"items": COMPETITORS}


def fan_out(state: State) -> list[Send]:
    """返回 Send 列表 → 每个元素触发一次 worker 节点，参数各自独立。"""
    return [Send("worker", {"item": item, "topic": state["topic"]}) for item in state["items"]]


def worker(payload: dict) -> dict:
    """一次只处理一个对象，失败互不影响，也方便单独重试。"""
    model = get_chat_model(temperature=0.2)
    reply = model.invoke(
        [HumanMessage(content=f"用一句话说明 {payload['item']} 在「{payload['topic']}」场景的适用性，不超过 40 字。")]
    )
    return {"findings": [f"{payload['item']}：{reply.text.strip()}"]}


def reduce_findings(state: State) -> dict:
    model = get_chat_model(temperature=0)
    joined = "\n".join(state["findings"])
    reply = model.invoke([HumanMessage(content=f"基于以下调研，给出一句话结论：\n{joined}")])
    return {"summary": reply.text.strip()}


def build_graph():
    builder = StateGraph(State)
    builder.add_node("plan", plan)
    builder.add_node("worker", worker)
    builder.add_node("reduce", reduce_findings)

    builder.add_edge(START, "plan")
    # 条件边的返回值是 Send 列表时，LangGraph 会按列表长度动态展开并行分支
    builder.add_conditional_edges("plan", fan_out, ["worker"])
    builder.add_edge("worker", "reduce")
    builder.add_edge("reduce", END)
    return builder.compile()


def main() -> None:
    banner("06 · Send 动态扇出")

    graph = build_graph()
    result = graph.invoke({"topic": "构建企业知识库问答", "items": [], "findings": [], "summary": ""})

    step("并行结果")
    for item in result["findings"]:
        print(f"  · {item}")

    step("汇总")
    kv("结论", preview(result["summary"], 220))

    print("\n  生产注意：扇出数量要设上限（比如每批 20 个），否则一次请求打爆限流；")
    print("  扇出越多单点失败概率越高，worker 内部要能重试或降级。")


if __name__ == "__main__":
    main()
