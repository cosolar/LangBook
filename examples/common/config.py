"""全局配置：所有示例共用一份环境变量读取逻辑。

优先级：真实环境变量 > examples/.env。

示例不写死任何密钥，也不假设你用哪家厂商：
只要接口兼容 OpenAI 协议（OpenAI / DeepSeek / 通义 / Moonshot / 本地 vLLM 均可），
填好 OPENAI_BASE_URL 与 OPENAI_API_KEY 就能跑。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

EXAMPLES_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = EXAMPLES_ROOT / "data"

# override=False：命令行里显式 export 的变量优先于 .env 文件
load_dotenv(EXAMPLES_ROOT / ".env", override=False)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


@dataclass(frozen=True)
class Settings:
    """一次运行期间不变的配置。"""

    api_key: str | None
    base_url: str | None
    model: str
    embedding_model: str
    temperature: float
    offline: bool

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)


settings = Settings(
    api_key=_env("OPENAI_API_KEY"),
    base_url=_env("OPENAI_BASE_URL"),
    model=_env("OPENAI_MODEL", "gpt-4o-mini"),
    embedding_model=_env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    temperature=float(_env("OPENAI_TEMPERATURE", "0")),
    offline=_env("LANGBOOK_OFFLINE", "0") == "1",
)


def require_api_key() -> str:
    """缺密钥时给出可执行的提示，而不是抛一堆 pydantic 校验错误。"""
    if not settings.api_key:
        raise SystemExit(
            "未找到 OPENAI_API_KEY。\n"
            "  1) 复制 examples/.env.example 为 examples/.env\n"
            "  2) 填入 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL\n"
            "  3) 重新运行；只想看检索流程可设 LANGBOOK_OFFLINE=1"
        )
    return settings.api_key


def summary() -> str:
    """一行描述当前配置，便于排查"为什么调不通"。"""
    return (
        f"model={settings.model} | "
        f"base_url={settings.base_url or 'default(OpenAI)'} | "
        f"offline={settings.offline} | "
        f"key={'已配置' if settings.has_key else '未配置'}"
    )
