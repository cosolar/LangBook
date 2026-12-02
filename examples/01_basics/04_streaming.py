"""04 · 流式输出与批量调用：首字延迟与吞吐。

对应章节：第 05 章 Model I/O（5.4 流式与批处理）。

运行：
    python 01_basics/04_streaming.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage

from common.llm import get_chat_model
from common.utils import banner, kv, step

PROMPT = "用 120 字介绍 LangGraph 的状态图模型。"


def main() -> None:
    banner("04 · 流式与批量")

    model = get_chat_model(temperature=0.2)

    step("stream：逐块打印，统计首字延迟")
    start = time.perf_counter()
    first_token_at: float | None = None
    chunks = 0
    for chunk in model.stream([HumanMessage(content=PROMPT)]):
        if chunk.text:
            if first_token_at is None:
                first_token_at = time.perf_counter() - start
            chunks += 1
            print(chunk.text, end="", flush=True)
    total = time.perf_counter() - start

    print()
    kv("首字延迟", f"{first_token_at or 0:.2f}s")
    kv("总耗时", f"{total:.2f}s")
    kv("数据块数", chunks)

    step("batch：并发发多条，返回顺序与输入一致")
    prompts = ["一句话解释 RAG", "一句话解释 Agent", "一句话解释 LangGraph"]
    answers = model.batch([HumanMessage(content=p) for p in prompts], config={"max_concurrency": 3})
    for prompt, answer in zip(prompts, answers):
        print(f"  {prompt} -> {answer.text.strip()[:60]}")


if __name__ == "__main__":
    main()
