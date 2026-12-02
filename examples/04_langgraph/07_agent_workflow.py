"""07 · 用状态图手搓一个 Agent 循环：model → tools → model。

对应章节：第 23 章 LangGraph 高阶（智能体工作流）、第 24 章 工作流模式。

为什么不用 create_agent？
    能跑只是最低要求。要加审批、加预算上限、加人工接管、加多轮反思，就得自己控图。
    这个示例把 create_agent 内部那圈循环摊开给你看。

运行：
    python 04_langgraph/07_agent_workflow.py
"""

from __future__ import annotations

import ast
import operator
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


@tool
def calculator(expression: str) -> str:
    """计算四则运算，expression 只允许数字与 + - * / ( )。"""

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("表达式不受支持")

    try:
        return str(evaluate(ast.parse(expression, mode="eval").body))
    except Exception as exc:
        return f"计算失败：{exc}"


@tool
def search_faq(query: str) -> str:
    """检索公司常见问题，query 传关键词。"""
    faq = {
        "退款": "订阅 7 天内全额退，超期按剩余天数比例退。",
        "发票": "满 100 元可开票，账单页自助申请，1 个工作日送达。",
    }
    return "\n".join(text for key, text in faq.items() if key in query) or "没有相关 FAQ"


TOOLS = [calculator, search_faq]


def build_graph(max_tool_calls: int = 3):
    model = get_chat_model(temperature=0).bind_tools(TOOLS)

    def agent(state: MessagesState) -> dict:
        """模型节点：带上工具 schema 调一次，可能返回 tool_calls。"""
        # 预算控制：工具消息太多就断开工具，逼模型直接作答
        tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        if len(tool_messages) >= max_tool_calls:
            plain = get_chat_model(temperature=0)
            return {"messages": [plain.invoke(state["messages"])]}
        return {"messages": [model.invoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))          # 自动执行 tool_calls 并回填 ToolMessage

    builder.add_edge(START, "agent")
    # tools_condition：有 tool_calls 去 tools，否则去 END
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")                   # 循环回模型
    return builder.compile(checkpointer=InMemorySaver())


def main() -> None:
    banner("07 · 手搓 Agent 循环")

    graph = build_graph()
    config = {"configurable": {"thread_id": "agent-demo"}}

    question = "我买了专业版 99 元，用了 3 天后想退款，按规则能退多少？"
    step(f"问：{question}")

    result = graph.invoke({"messages": [("human", question)]}, config)

    step("轨迹")
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            kv("调用", f"{call['name']}({call['args']})")
        if isinstance(message, ToolMessage):
            kv(f"{message.name} 返回", preview(message.content, 70))

    step("回答")
    print(f"  {preview(result['messages'][-1].content, 300)}")

    step("图结构")
    print("\n".join(graph.get_graph().draw_mermaid().splitlines()[:16]))
    print("\n  在 agent 节点前后插入 approve / budget / log 节点，就是生产版的加固路径。")


if __name__ == "__main__":
    main()
