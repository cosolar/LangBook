"""打印与计时工具：让示例输出读起来像一次实验记录，而不是一坨 repr。"""

from __future__ import annotations

import time
from collections.abc import Iterable
from contextlib import contextmanager

WIDTH = 74


def rule(char: str = "─") -> str:
    return char * WIDTH


def banner(title: str) -> None:
    print(f"\n{rule('=')}\n{title}\n{rule('=')}")


def step(title: str) -> None:
    print(f"\n▶ {title}")


def kv(label: str, value: object) -> None:
    print(f"  {label:<14}{value}")


def preview(text: object, limit: int = 200) -> str:
    """压成一行并截断，避免长文本把终端刷屏。"""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


@contextmanager
def timed(label: str = "耗时"):
    start = time.perf_counter()
    yield
    print(f"  {label}: {time.perf_counter() - start:.2f}s")


def show_messages(messages: Iterable) -> None:
    """按消息类型打印一轮对话，便于观察 Agent / 图执行留下的轨迹。"""
    for message in messages:
        kind = getattr(message, "type", type(message).__name__)
        print(f"  [{kind}] {preview(getattr(message, 'content', ''))}")


def show_usage(message) -> None:
    """打印 token 用量：不同厂商字段可能缺失，缺了就跳过。"""
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        return
    kv("tokens", f"in={usage.get('input_tokens')} out={usage.get('output_tokens')} total={usage.get('total_tokens')}")
