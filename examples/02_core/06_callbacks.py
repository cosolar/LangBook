"""06 · 回调与可观测性：不用改业务代码，统计耗时与 token。

对应章节：第 14 章 Callbacks 与可观测性、第 31 章 成本工程。

运行：
    python 02_core/06_callbacks.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate

from common.config import settings
from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

# 价格只用来演示算法：单位是「元 / 百万 token」，换模型时替换这张表即可
PRICE_PER_MILLION = {"input": 18.0, "output": 72.0}


class UsageTracker(BaseCallbackHandler):
    """挂在 config 上就能拿到每次调用的耗时与 token。"""

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.latencies: list[float] = []
        self._started_at: float | None = None

    def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        self._started_at = time.perf_counter()

    def on_llm_end(self, response, **kwargs) -> None:
        self.calls += 1
        if self._started_at is not None:
            self.latencies.append(time.perf_counter() - self._started_at)

        usage = (response.llm_output or {}).get("token_usage") or {}
        self.input_tokens += usage.get("prompt_tokens") or 0
        self.output_tokens += usage.get("completion_tokens") or 0

        # 部分厂商不回 llm_output，退而从消息的 usage_metadata 里取
        if not usage:
            for generation in response.generations:
                message = getattr(generation[0], "message", None)
                meta = getattr(message, "usage_metadata", None) or {}
                self.input_tokens += meta.get("input_tokens") or 0
                self.output_tokens += meta.get("output_tokens") or 0

    def on_llm_error(self, error, **kwargs) -> None:
        print(f"  ! LLM 调用失败：{type(error).__name__}")

    @property
    def cost(self) -> float:
        return (
            self.input_tokens / 1_000_000 * PRICE_PER_MILLION["input"]
            + self.output_tokens / 1_000_000 * PRICE_PER_MILLION["output"]
        )

    def report(self) -> None:
        kv("调用次数", self.calls)
        kv("input tokens", self.input_tokens)
        kv("output tokens", self.output_tokens)
        if self.latencies:
            kv("平均延迟", f"{sum(self.latencies) / len(self.latencies):.2f}s")
        kv("估算成本", f"{self.cost:.4f} 元")


def main() -> None:
    banner("06 · 回调统计")
    kv("model", settings.model)

    tracker = UsageTracker()
    chain = ChatPromptTemplate.from_template("用 60 字解释{concept}") | get_chat_model(temperature=0)

    for concept in ("Runnable 协议", "检查点", "条件边"):
        step(f"提问：{concept}")
        answer = chain.invoke({"concept": concept}, config={"callbacks": [tracker]})
        print(f"  {preview(answer.content, 140)}")

    step("汇总（不改一行业务代码，靠 config 注入）")
    tracker.report()

    print("\n  成本视角：同样的 3 次调用，换更贵的模型单价可能差 10 倍；")
    print("  先量出 token，再谈优化——切片、缓存、降级都以此为基准。")


if __name__ == "__main__":
    main()
