"""05 · 工具：定义、绑定、解析、回填——把工具调用协议走一遍。

对应章节：第 13 章 Tools 与 Toolkits、第 17 章 Agent 高级模式。

运行：
    python 02_core/05_tools.py
"""

from __future__ import annotations

import ast
import operator
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


class CalculatorInput(BaseModel):
    expression: str = Field(description="只含数字与 + - * / ** ( ) 的算式，例如 (1200-600)*3")


@tool("calculator", args_schema=CalculatorInput)
def calculator(expression: str) -> str:
    """计算四则运算表达式，用于任何需要精确数字的场景。"""

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](evaluate(node.operand))
        raise ValueError(f"不支持的表达式片段：{ast.dump(node)}")

    try:
        return str(evaluate(ast.parse(expression, mode="eval").body))
    except Exception as exc:  # 工具要把错误变成可读文本返回给模型，而不是直接崩
        return f"计算失败：{exc}"


@tool
def word_count(text: str) -> int:
    """统计中文字符与英文单词的总数。"""
    return sum(1 for char in text if "\u4e00" <= char <= "\u9fff") + len(text.split())


def main() -> None:
    banner("05 · 工具调用协议")

    tools = [calculator, word_count]
    tool_map = {t.name: t for t in tools}

    step("① 工具本身就是 Runnable，可直接 invoke")
    kv("calculator", calculator.invoke({"expression": "(1200-600)*3"}))
    kv("word_count", word_count.invoke({"text": "LangGraph 让流程可控"}))

    step("② schema 由类型注解和 docstring 自动生成")
    for item in tools:
        kv(item.name, str(item.args_schema.model_json_schema().get("properties").keys()))

    model = get_chat_model(temperature=0).bind_tools(tools)
    messages = [HumanMessage(content="北京到上海高铁 4.5 小时，票价 553 元，往返两人一共多少钱？")]

    step("③ 模型返回的是 tool_calls，不是答案")
    first = model.invoke(messages)
    for call in first.tool_calls:
        kv("调用", f"{call['name']}({call['args']})")

    if not first.tool_calls:
        print("  模型这次没调工具，直接回答了：", preview(first.content, 120))
        return

    step("④ 执行工具，把结果作为 ToolMessage 回填")
    messages.append(first)
    for call in first.tool_calls:
        output = tool_map[call["name"]].invoke(call["args"])
        print(f"  {call['name']} -> {output}")
        messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))

    step("⑤ 模型基于工具结果生成最终答案")
    final = model.invoke(messages)
    print(f"  {preview(final.content, 240)}")


if __name__ == "__main__":
    main()
