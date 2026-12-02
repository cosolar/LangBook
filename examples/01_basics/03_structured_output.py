"""03 · 结构化输出：让模型直接吐出可校验的对象。

对应章节：第 10 章 结构化数据提取与信息抽取。

运行：
    python 01_basics/03_structured_output.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field

from common.llm import get_chat_model
from common.utils import banner, kv, step

MEETING_NOTE = """
今天上午的产品评审会，张伟主持。
1. 确认 12 月 10 日前上线检索溯源功能，负责人李娜，风险是向量库扩容。
2. 移动端改版推迟到明年 1 月，因为设计稿还没定稿，王强跟进。
3. 决定下周开始灰度 5% 用户，观察一周再全量。
"""


class ActionItem(BaseModel):
    """一条待办。字段名和描述都会进入模型的工具 schema，写得越具体抽取越稳。"""

    task: str = Field(description="要做的事，一句话")
    owner: str | None = Field(default=None, description="负责人姓名，没提到就留空")
    deadline: str | None = Field(default=None, description="截止时间，原文没有就留空")
    risk: str | None = Field(default=None, description="提到的风险，没有就留空")


class MeetingNotes(BaseModel):
    topic: str = Field(description="会议主题")
    decisions: list[str] = Field(default_factory=list, description="会上明确做出的决定")
    actions: list[ActionItem] = Field(default_factory=list, description="待办事项")


def main() -> None:
    banner("03 · 结构化输出（Pydantic schema）")

    model = get_chat_model(temperature=0)
    # with_structured_output 会先把 schema 转成工具定义，再把模型返回的参数解析成对象
    extractor = model.with_structured_output(MeetingNotes)

    step("抽取会议纪要")
    notes = extractor.invoke(
        f"从下面的会议记录里抽取主题、决定和待办：\n\n{MEETING_NOTE}"
    )

    kv("主题", notes.topic)
    kv("决定数", len(notes.decisions))
    kv("待办数", len(notes.actions))
    for index, item in enumerate(notes.actions, 1):
        print(f"    {index}. {item.task} | 负责人={item.owner} | 截止={item.deadline} | 风险={item.risk}")

    step("直接当对象用（已通过 Pydantic 校验）")
    overdue = [item.task for item in notes.actions if item.risk]
    print(f"  有风险的待办：{overdue}")
    print(f"  序列化：{notes.model_dump_json(indent=2)[:220]}…")


if __name__ == "__main__":
    main()
