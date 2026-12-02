"""04 · LCEL 组合：并行、注入、分支、后处理。

对应章节：第 12 章 Chains：链式编排与 LCEL。

运行：
    python 02_core/04_lcel_composition.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableParallel, RunnablePassthrough

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

TOPIC = "向量数据库"


def clean(text: str) -> str:
    """后处理：去掉模型爱加的 Markdown 装饰。"""
    return text.replace("**", "").replace("##", "").strip()


def main() -> None:
    banner("04 · LCEL 的四种组合方式")

    model = get_chat_model(temperature=0.2)
    parser = StrOutputParser()

    step("① RunnableParallel：一次输入，三路并发")
    parallel = RunnableParallel(
        definition=ChatPromptTemplate.from_template("用 30 字定义{topic}") | model | parser,
        pitfall=ChatPromptTemplate.from_template("用 {topic} 时最容易踩的一个坑，20 字内") | model | parser,
        compare=ChatPromptTemplate.from_template("{topic} 和传统数据库的区别，30 字内") | model | parser,
    )
    result = parallel.invoke({"topic": TOPIC})
    for key, value in result.items():
        kv(key, preview(value, 90))

    step("② RunnablePassthrough.assign：往数据流里补字段")
    enrich = (
        RunnablePassthrough.assign(topic=lambda _: TOPIC)
        | RunnablePassthrough.assign(
            summary=ChatPromptTemplate.from_template("一句话总结{topic}的用途：{topic}") | model | parser
        )
    )
    payload = enrich.invoke({})
    kv("字段", sorted(payload.keys()))
    kv("summary", preview(payload["summary"], 90))

    step("③ RunnableBranch：按条件走不同分支")
    router = RunnableBranch(
        (lambda data: any(word in data["question"] for word in ("代码", "示例", "怎么写")),
         ChatPromptTemplate.from_template("给出可运行的 Python 代码示例，只输出代码块：{question}") | model | parser),
        (lambda data: "为什么" in data["question"],
         ChatPromptTemplate.from_template("用因果链解释：{question}") | model | parser),
        ChatPromptTemplate.from_template("简短回答：{question}") | model | parser,
    )
    for question in ("LangGraph 状态更新的代码怎么写", "为什么要用检查点"):
        answer = router.invoke({"question": question})
        kv(question[:14], preview(answer, 100))

    step("④ RunnableLambda：把普通函数塞进链里")
    pipeline = (
        ChatPromptTemplate.from_template("写一句关于{topic}的 slogan，不要引号") | model | parser | RunnableLambda(clean)
    )
    kv("清洗后", preview(pipeline.invoke({"topic": TOPIC}), 80))


if __name__ == "__main__":
    main()
