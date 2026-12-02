"""项目二 · 智能客服：意图分流 + 制度问答 + 订单查询 + 人工升级

对应章节：第 42 章 实战二 智能客服系统、第 47 章 工作流自动化平台。

结构：
    triage(意图识别) ─┬─ faq   → 知识库检索回答
                      ├─ order → 订单查询（工具）
                      ├─ refund→ 退款（大额走人工审批 interrupt）
                      └─ human → 转人工（标记 + 固定话术）

运行：
    python 06_projects/02_customer_service_graph.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Literal, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from common.config import DATA_DIR
from common.llm import get_chat_model, get_embeddings
from common.utils import banner, kv, preview, step

Intent = Literal["faq", "order", "refund", "human"]

ORDERS = {
    "A1001": {"status": "已发货", "amount": 1299, "product": "专业版年付"},
    "A1002": {"status": "待付款", "amount": 99, "product": "专业版月付"},
}
REFUND_AUTO_LIMIT = 500


class State(TypedDict):
    message: str
    intent: Intent
    reply: str
    order_id: str | None
    escalated: bool


def triage(state: State) -> dict:
    """意图识别：先用关键词兜底，命中不了再让模型判。"""
    text = state["message"]
    order_match = re.search(r"A\d{4}", text, flags=re.IGNORECASE)
    if order_match:
        return {"intent": "order", "order_id": order_match.group(0).upper()}
    if any(word in text for word in ("退款", "退钱", "退订")):
        return {"intent": "refund"}
    if any(word in text for word in ("人工", "投诉", "找你们领导")):
        return {"intent": "human"}
    if any(word in text for word in ("发票", "价格", "多少钱", "年假", "报销")):
        return {"intent": "faq"}

    model = get_chat_model(temperature=0)
    verdict = model.invoke(
        [
            SystemMessage(content="判断用户问题属于哪类，只输出 faq/order/refund/human 之一。"),
            HumanMessage(content=text),
        ]
    ).text.strip().lower()
    intent: Intent = verdict if verdict in {"faq", "order", "refund", "human"} else "faq"
    return {"intent": intent}


def answer_faq(state: State) -> dict:
    splitter = RecursiveCharacterTextSplitter(chunk_size=320, chunk_overlap=60, separators=["\n\n", "\n", "。", ""])
    docs = [Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name}) for p in DATA_DIR.glob("*.md")]
    store = InMemoryVectorStore(embedding=get_embeddings())
    store.add_documents(splitter.split_documents(docs))
    hits = store.similarity_search(state["message"], k=3)
    context = "\n".join(f"[{i}] {doc.page_content}" for i, doc in enumerate(hits, 1))
    reply = get_chat_model(temperature=0).invoke(
        [
            SystemMessage(content="只依据资料回答，标 [序号] 引用；资料没有就说没查到。"),
            HumanMessage(content=f"资料：\n{context}\n\n问题：{state['message']}"),
        ]
    )
    return {"reply": reply.text.strip()}


def lookup_order(state: State) -> dict:
    order = ORDERS.get(state.get("order_id") or "")
    if not order:
        return {"reply": "没查到该订单，请核对订单号（形如 A1001）。"}
    return {"reply": f"订单 {state['order_id']}：{order['product']}，状态 {order['status']}，金额 {order['amount']} 元。"}


def handle_refund(state: State) -> dict:
    """大额退款要人工点头：interrupt 会挂起图，resume 后继续。"""
    amount = 1299  # 演示用大额订单；真实系统从订单服务取
    if amount <= REFUND_AUTO_LIMIT:
        return {"reply": f"已为你提交退款（{amount} 元），1–7 个工作日到账。"}

    decision = interrupt({"type": "refund_approval", "amount": amount, "message": state["message"]})
    approved = str(decision).lower() in {"approve", "yes", "同意"}
    return {"reply": "人工已同意，退款已提交。" if approved else "人工驳回，退款未通过，已通知用户。"}


def escalate(state: State) -> dict:
    return {"reply": "已为你转人工客服，工作时间 9:30–18:30，稍后会有人联系你。", "escalated": True}


def route(state: State) -> Intent:
    return state["intent"]


def build_graph():
    builder = StateGraph(State)
    builder.add_node("triage", triage)
    builder.add_node("faq", answer_faq)
    builder.add_node("order", lookup_order)
    builder.add_node("refund", handle_refund)
    builder.add_node("human", escalate)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage",
        route,
        {"faq": "faq", "order": "order", "refund": "refund", "human": "human"},
    )
    for node in ("faq", "order", "refund", "human"):
        builder.add_edge(node, END)
    return builder.compile(checkpointer=InMemorySaver())


def main() -> None:
    banner("项目二 · 智能客服")

    graph = build_graph()
    cases = [
        ("A1001 到哪了？", "order"),
        ("发票能开专票吗？", "faq"),
        ("我要退款", "refund"),
        ("我要投诉，找你们领导", "human"),
    ]

    for index, (message, _) in enumerate(cases, 1):
        config = {"configurable": {"thread_id": f"case-{index}"}}
        step(f"用户：{message}")
        result = graph.invoke({"message": message, "intent": "faq", "reply": "", "order_id": None, "escalated": False}, config)

        if "__interrupt__" in result:
            kv("挂起", result["__interrupt__"][0].value)
            result = graph.invoke(Command(resume="approve"), config)

        kv("意图", result["intent"])
        kv("回复", preview(result["reply"], 160))
        if result.get("escalated"):
            kv("升级", "是")

    print("\n  生产化清单：意图用分类模型 + 阈值兜底、订单查真实服务、升级走工单系统（第 42 章）。")


if __name__ == "__main__":
    main()
