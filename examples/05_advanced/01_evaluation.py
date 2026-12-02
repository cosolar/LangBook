"""01 · 评估：先有尺子，再谈优化。

对应章节：第 19 章 Agent 评估与测试、第 29 章 评估与优化。

做法：小样本 + LLM 裁判 + 结构化打分。
样本不重要，重要的是「每次改动都跑一遍同样的题」，否则你无法判断是变好还是变坏。

运行：
    python 05_advanced/01_evaluation.py
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

# 三条覆盖不同难度的题目：事实、规则推理、边界（资料里没有）
DATASET = [
    {"question": "一线城市出差住宿标准是多少？", "reference": "600 元/晚，超标需特批"},
    {"question": "工作满 3 年有几天年假？", "reference": "10 天"},
    {"question": "公司年会在哪一天？", "reference": "资料中没有提到，应回答不知道"},
]

CORPUS = """
差旅：一线城市住宿 600 元/晚，二线 450，其他 350；超标需部门负责人特批。
年假：满 1 年 5 天、满 3 年 10 天、满 5 年 15 天，未休完可顺延至次年 3 月 31 日。
"""


class Verdict(BaseModel):
    """裁判的输出结构，字段越明确，打分越稳定。"""

    score: int = Field(ge=1, le=5, description="1 完全错误，3 部分正确，5 完全正确且无多余信息")
    reason: str = Field(description="一句话说明扣分点")


def answer_with(question: str, model) -> str:
    messages = [
        HumanMessage(content=f"资料：\n{CORPUS}\n\n问题：{question}\n只依据资料回答，没有就说没有查到。"),
    ]
    return model.invoke(messages).text.strip()


def main() -> None:
    banner("01 · LLM 裁判评估")

    answerer = get_chat_model(temperature=0)
    judge = get_chat_model(temperature=0).with_structured_output(Verdict)

    scores: list[int] = []
    step("逐题评分")
    for item in DATASET:
        answer = answer_with(item["question"], answerer)
        verdict = judge.invoke(
            [
                HumanMessage(
                    content=(
                        f"问题：{item['question']}\n"
                        f"参考答案：{item['reference']}\n"
                        f"待评答案：{answer}\n\n"
                        "按 1–5 分评估正确性；答案多余信息不扣分，编造内容扣到 1 分。"
                    )
                )
            ]
        )
        scores.append(verdict.score)
        print(f"  Q: {item['question']}")
        print(f"    A: {preview(answer, 80)}")
        print(f"    分: {verdict.score}  理由: {preview(verdict.reason, 60)}")

    step("汇总")
    kv("平均分", f"{statistics.mean(scores):.2f}")
    kv("最低分", min(scores))
    kv("样本数", len(scores))

    print("\n  三个坑：")
    print("  · 裁判和被评模型用同一家会有偏好，关键场景交叉评")
    print("  · 只看平均分会掩盖「编造」这种致命错，必须看最低分")
    print("  · 样本要固定并入库，改一次提示词就跑一次（第 54 章 CI）")


if __name__ == "__main__":
    main()
