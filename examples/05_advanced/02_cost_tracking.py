"""02 · 成本工程：先量 token，再谈省钱。

对应章节：第 31 章 成本工程、第 14 章 Callbacks。

运行：
    python 05_advanced/02_cost_tracking.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage

from common.llm import get_chat_model
from common.utils import banner, kv, preview, step

# 单价示意（元 / 百万 token），按你实际采购价替换
PRICING = {
    "旗舰模型": {"input": 18.0, "output": 72.0},
    "轻量模型": {"input": 1.0, "output": 4.0},
}

LONG_CONTEXT = """
星尘科技员工手册：标准工时 9:30-18:30，弹性上班最晚 10:30，每月可申请 8 天远程办公；
年假满 1 年 5 天、满 3 年 10 天、满 5 年 15 天；住宿一线 600、二线 450、其他 350；
报销 30 天内提交，财务每月 15 日、30 日付款；每人每年 5000 元学习预算。
""" * 6


class TokenMeter(BaseCallbackHandler):
    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self._t0 = time.perf_counter()

    def on_llm_end(self, response, **kwargs) -> None:
        usage = (response.llm_output or {}).get("token_usage") or {}
        self.input_tokens += usage.get("prompt_tokens") or 0
        self.output_tokens += usage.get("completion_tokens") or 0

    def cost(self, tier: str) -> float:
        price = PRICING[tier]
        return self.input_tokens / 1e6 * price["input"] + self.output_tokens / 1e6 * price["output"]

    def elapsed(self) -> float:
        return time.perf_counter() - self._t0


def run_case(label: str, prompt: str) -> TokenMeter:
    meter = TokenMeter()
    model = get_chat_model(temperature=0)
    reply = model.invoke([HumanMessage(content=prompt)], config={"callbacks": [meter]})
    kv(f"{label} 回答", preview(reply.text, 70))
    return meter


def main() -> None:
    banner("02 · 一次调用的真实成本")

    step("场景 A：把整本手册塞进上下文")
    full = run_case("A", f"资料：{LONG_CONTEXT}\n\n问：住宿超标怎么办？30 字内。")
    kv("in/out tokens", f"{full.input_tokens}/{full.output_tokens}")
    kv("耗时", f"{full.elapsed():.2f}s")

    step("场景 B：只给相关一段")
    short = run_case("B", "资料：住宿一线 600 元/晚，超标需部门负责人特批。\n\n问：住宿超标怎么办？30 字内。")
    kv("in/out tokens", f"{short.input_tokens}/{short.output_tokens}")
    kv("耗时", f"{short.elapsed():.2f}s")

    step("同一份 token，不同档位花多少钱")
    for tier in PRICING:
        kv(tier, f"A={full.cost(tier):.5f} 元 / B={short.cost(tier):.5f} 元")

    if full.input_tokens and short.input_tokens:
        step("结论")
        kv("上下文压缩比", f"{full.input_tokens / max(short.input_tokens, 1):.1f}x")
        kv("单次可省", f"{full.cost('旗舰模型') - short.cost('旗舰模型'):.5f} 元")
        print("\n  按日均 10 万次调用算，这点差就是真金白银；先做检索精准，再想着换便宜模型。")
    else:
        print("\n  当前厂商没有返回 token 用量，接入真实计费口径后再看这张表。")


if __name__ == "__main__":
    main()
