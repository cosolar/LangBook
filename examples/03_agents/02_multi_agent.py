"""02 · 多智能体协作：主管（supervisor）分派，专家各自干活。

对应章节：第 18 章 多智能体协作、第 44 章 多角色协作 AI 智能体。

思路：把「专家智能体」包装成「主管可调用的工具」。
主管只负责判断该找谁，专业能力封在各自子智能体的 system prompt 里。

运行：
    python 03_agents/02_multi_agent.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.agents import create_agent
from langchain_core.tools import tool

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step


def main() -> None:
    banner("02 · 主管 + 专家 多智能体")

    model = get_chat_model(temperature=0)

    researcher = create_agent(
        model=model,
        tools=[],
        system_prompt="你是资料研究员。只做信息梳理，输出要点清单，不做技术判断。",
    )
    engineer = create_agent(
        model=model,
        tools=[],
        system_prompt="你是资深后端工程师。评估方案可行性，给出风险与替代方案，观点要具体。",
    )

    @tool
    def ask_researcher(topic: str) -> str:
        """让资料研究员梳理某个主题的背景与现状，输入是要研究的主题。"""
        reply = researcher.invoke({"messages": [("human", topic)]})
        return reply["messages"][-1].content

    @tool
    def ask_engineer(plan: str) -> str:
        """让后端工程师评审一个技术方案，输入是待评审的方案描述。"""
        reply = engineer.invoke({"messages": [("human", plan)]})
        return reply["messages"][-1].content

    supervisor = create_agent(
        model=model,
        tools=[ask_researcher, ask_engineer],
        system_prompt=(
            "你是项目主管。先判断问题需要哪些角色参与，再调用对应工具；"
            "多个角色都必要时逐个调用，最后把意见合成一份结论。不要自己臆造专业细节。"
        ),
    )

    question = "我们要给客服系统加 RAG，检索层用 pgvector 还是 Elasticsearch？给个结论。"
    step(f"任务：{question}")

    result = supervisor.invoke({"messages": [("human", question)]})

    step("主管的调度记录")
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            kv("→", f"{call['name']}({preview(call['args'], 60)})")

    step("最终结论")
    print(f"  {preview(result['messages'][-1].content, 500)}")

    print("\n  代价：一次任务触发多轮子调用，token 与延迟成倍增长（第 31 章）；")
    print("  能用单个 Agent + 好工具解决的，不要上多智能体。")


if __name__ == "__main__":
    main()
