"""05 · 人工介入：interrupt 暂停、人来拍板、Command 恢复。

对应章节：第 23 章 LangGraph 高阶（Human-in-the-Loop）、第 44 章 多角色协作。

运行：
    python 04_langgraph/05_human_in_the_loop.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from common.utils import banner, kv, step

REFUND_LIMIT = 500


class State(TypedDict):
    order_id: str
    amount: int
    approved: bool
    status: str


def check_amount(state: State) -> dict:
    """金额超过阈值就标记为需要人工审批。"""
    return {"status": "待审批" if state["amount"] > REFUND_LIMIT else "自动通过"}


def request_approval(state: State) -> dict:
    """关键：interrupt() 会挂起整个图，把 payload 抛出给调用方。

    注意它不是异常，恢复后这一行会「重新执行」，返回值是 resume 传进来的数据。
    所以 interrupt 之前不要放有副作用的操作（发短信、扣款）。
    """
    decision = interrupt(
        {
            "question": "是否同意这笔退款？",
            "order_id": state["order_id"],
            "amount": state["amount"],
        }
    )
    return {"approved": str(decision).lower() in {"approve", "yes", "通过", "同意"}, "status": "已审批"}


def finalize(state: State) -> dict:
    return {"status": "退款已提交" if state["approved"] else "已驳回"}


def route_after_check(state: State) -> str:
    return "approve" if state["amount"] > REFUND_LIMIT else "finalize"


def build_graph():
    builder = StateGraph(State)
    builder.add_node("check", check_amount)
    builder.add_node("approve", request_approval)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "check")
    builder.add_conditional_edges("check", route_after_check, {"approve": "approve", "finalize": "finalize"})
    builder.add_edge("approve", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=InMemorySaver())


def main() -> None:
    banner("05 · 人工审批")

    graph = build_graph()
    config = {"configurable": {"thread_id": "refund-1001"}}

    step("① 提交一笔 1200 元退款")
    paused = graph.invoke({"order_id": "A1001", "amount": 1200, "approved": False, "status": "新建"}, config)

    interrupts = paused.get("__interrupt__") or ()
    if not interrupts:
        print("  没有触发中断，检查金额是否高于 REFUND_LIMIT。")
        return

    kv("状态", paused["status"])
    kv("待审批", interrupts[0].value)

    # 真实系统里这一步是等前端回调 / 审批系统 webhook；示例里直接模拟人工点「同意」
    step("② 人工同意后恢复执行")
    resumed = graph.invoke(Command(resume="approve"), config)
    kv("approved", resumed["approved"])
    kv("最终状态", resumed["status"])

    step("③ 小额单子不打断流程")
    small = graph.invoke({"order_id": "A1002", "amount": 200, "approved": False, "status": "新建"},
                         {"configurable": {"thread_id": "refund-1002"}})
    kv("状态", small["status"])

    print("\n  生产要点：")
    print("  · 审批结果要落库，不能只存在图状态里（重启会丢）")
    print("  · 超时未审批要有人兜底（第 55 章容灾）")


if __name__ == "__main__":
    main()
