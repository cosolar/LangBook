"""01 · ReAct 智能体：模型自己决定调哪个工具、调几次。

对应章节：第 16 章 Agent 基础、第 17 章 Agent 高级模式。

运行：
    python 03_agents/01_react_agent.py
"""

from __future__ import annotations

import ast
import operator
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
_WEATHER = {"北京": "晴，12~21℃，北风 3 级", "上海": "小雨，18~24℃，东南风 2 级", "深圳": "多云，24~30℃"}


@tool
def calculator(expression: str) -> str:
    """计算只含数字与 + - * / ** ( ) 的算式。"""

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
def get_weather(city: str) -> str:
    """查询城市天气，city 传中文城市名。"""
    return _WEATHER.get(city.strip(), f"暂无 {city} 的数据")


@tool
def search_policy(keyword: str) -> str:
    """在公司制度里做关键词检索，返回命中的片段。"""
    corpus = {
        "差旅": "一线城市住宿 600 元/晚，超标需部门负责人特批。",
        "年假": "满 1 年 5 天、满 3 年 10 天，未休完可顺延至次年 3 月 31 日。",
        "报销": "费用发生后 30 天内提交，财务每月 15 日、30 日集中付款。",
    }
    hits = [text for key, text in corpus.items() if key in keyword]
    return "\n".join(hits) or "没有匹配的制度条款"


def main() -> None:
    banner("01 · ReAct 智能体")

    model = get_chat_model(temperature=0)
    # create_agent 内部完成：绑定工具 → 调用模型 → 执行工具 → 回填 → 再调用，直到不再要工具
    agent = create_agent(
        model=model,
        tools=[calculator, get_weather, search_policy],
        system_prompt="你是行政助手。能用工具算的不要心算；不确定就查制度，别编。",
    )

    question = "我下周去上海出差 3 晚，按一线城市标准住宿能报多少？顺便看看上海天气。"
    step(f"提问：{question}")

    result = agent.invoke({"messages": [("human", question)]})

    step("执行轨迹")
    for message in result["messages"]:
        if isinstance(message, ToolMessage):
            kv(f"工具 {message.name}", preview(message.content, 100))
        elif getattr(message, "tool_calls", None):
            for call in message.tool_calls:
                kv("决定调用", f"{call['name']}({call['args']})")

    step("最终回答")
    print(f"  {preview(result['messages'][-1].content, 400)}")


if __name__ == "__main__":
    main()
