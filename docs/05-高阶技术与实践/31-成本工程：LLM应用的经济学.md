# 第31章 成本工程：LLM应用的经济学

> **章节概述**：本章是第五篇"高阶技术与实践"的组成部分。成本是 LLM 应用生产环境中最容易被忽视、却又最具破坏力的变量。本章从经济学视角拆解成本结构：Token 计费公式与成本构成、显性与隐性成本、优化手段的优先级排序；讲解提示词精简、上下文裁剪、批处理与异步、结构化输出等 Token 策略；梳理精确缓存、语义缓存与模型侧提示缓存的命中条件与失效风险；介绍按任务复杂度的模型路由、降级兜底链，以及成本监控、预警、归因与 ROI 分析。成本优化必须以质量不下降为前提，本章同时给出"省成本但牺牲质量"的边界判断方法。
>
> **前置知识**：第5章（Model I/O）、第29章（评估与优化）
>
> **版本要求**：本章代码基于 LangChain 1.x、LangGraph 1.x、Python 3.13+（推荐 3.13 或 3.14；各包版本口径见 0.5 节版本说明）
>
> **学习目标**：
> 1. 理解 LLM 应用的显性与隐性成本结构，能写出成本计算公式
> 2. 掌握各类 Token 优化策略及其成本代价排序
> 3. 理解分层缓存的命中条件、误命中风险与失效策略
> 4. 能够构建基于任务复杂度的模型路由与降级链
> 5. 掌握成本监控、预警、归因与 ROI 分析的基本方法
> 6. 能判断成本优化是否越过了可接受的质量边界

---

## 31.1 LLM应用成本分析

### 31.1.1 Token计费模型深度解析

LLM 的计费模型与传统云计算有本质区别。传统云服务按"计算时间×实例规格"计费，LLM 按"Token 数量×计价维度"计费。

**Token 是什么**：Token 是模型编码文本的最小单位，可以是一个单词、汉字的一部分、标点或编码片段；中文汉字通常按多个 Token 编码，具体比例取决于分词器，不能按字符数直接折算。

**计费公式**：

```
单次调用费用 = (输入 Token 数 × 输入单价) + (输出 Token 数 × 输出单价)
```

**计费的关键维度**：

- **输入与输出分别计价**：输出单价通常高于输入单价，因此压缩输出长度对成本的影响往往大于压缩输入。
- **输入的构成**：输入 Token = 系统提示词 + 上下文/检索片段 + 用户问题；长上下文 RAG 每次调用都会重复携带整段提示词与检索内容。
- **输出的不确定性**：模型可能生成超出预期长度的回答，需要在提示词与参数上主动约束。
- **缓存与档位**：命中模型侧缓存、选用不同能力档位的模型，单价口径不同；具体价格、上下文长度与计费规则以厂商官方文档为准，本书不列固定单价数字。

**一个典型 RAG 调用的成本构成**：输入由系统提示词、检索文档片段、用户问题三部分组成，输出为模型回答。同类任务上，模型档位之间的成本差异通常远大于单次 Token 量的小幅波动，因此选型与路由对总成本的影响往往排在 Token 微调之前。

**Token 计费中的隐藏陷阱**：

1. **系统提示词每次调用都计入**：固定提示词会随每次调用重复计费，提示词越长、调用量越大，重复部分越可观。
2. **输出中途中断仍计费**：达到 max_tokens 等限制时，已产生的输出 Token 通常仍计入费用。
3. **失败调用与重试**：超时、报错后的重试会产生额外 Token 消耗。
4. **图像等多模态输入**：视觉 Token 消耗与分辨率、图像数量相关（参见第 28 章）。

如图 31-1 所示，除输入、输出两项直接费用外，缓存未命中、重试与无效调用（超时、截断、低质量重答）都会叠加到总账上，成本分析需要把这些项拆开看。

```mermaid
flowchart TD
    A["单次请求"] --> B["输入 Token：提示词+上下文+问题"]
    A --> C["输出 Token：模型回答"]
    A --> D["缓存命中：复用既有结果"]
    A --> E["重试：失败后的再次调用"]
    A --> F["无效调用：超时/截断/低质量重答"]
```

<p align="center"><b>图 31-1 LLM 应用的成本构成拆解</b></p>

### 31.1.2 模型选型的成本维度

不同能力档位、不同厂商的模型在成本上差异显著，理性选型可以在保证效果的前提下把总成本压到合理区间。选型不应只看单价，应综合以下维度：

- **能力档位**：模型能力与任务复杂度是否匹配，避免用强档位模型处理简单任务。
- **上下文长度**：是否满足检索片段与对话历史的长度需求。
- **计价口径**：输入/输出分别如何计价，是否提供缓存优惠。
- **部署方式**：是否支持私有化或本地部署，以满足数据不出域要求。

具体价格随模型代际频繁调整，应以厂商官方文档为准；候选模型之间应在第 29 章介绍的离线评估集上对比质量与成本，而不是只看单价。按任务类型的定性参考如下：

- **客服问答**（简单、高并发）：优先轻量档位模型。
- **文档分析**（长上下文、中等复杂度）：中等档位或长上下文模型。
- **复杂推理**（代码生成、数据分析）：强档位模型。
- **专业领域**（医疗/法律/金融）：强档位加领域知识约束，必要时再考虑微调。

### 31.1.3 隐性成本：延迟、重试、缓存失效

除了Token的直接费用，LLM应用还存在多种隐性成本：

**隐性成本种类**：

| 隐性成本 | 描述 | 量化方法 |
|----------|------|---------|
| **重试成本** | API调用失败后的重试消耗了额外的Token | 重试率 × 单次成本 |
| **超时成本** | 达到超时阈值时已产生的输出Token被浪费 | 超时比例 × 平均已输出Token × 单价 |
| **缓存失效成本** | 缓存未命中时多付出的计算和延迟成本 | 缓存命中率 × (命中成本 - 未命中成本) |
| **降级成本** | 弱模型回答不准确导致人工介入的成本 | 人工审核时间 × 人力单价 |
| **监控成本** | 追踪、日志、评估基础设施的运营成本 | 固定成本摊销 |
| **合规成本** | 数据脱敏、审计日志等合规操作的开销 | 额外计算资源和存储费用 |

这些隐性成本在总账中占比可观：重试越多、缓存命中率越低，无效消耗越高。优化时应先按成本归因数据找出占比最大的隐性项，再决定投入方向；缓存与重试的改善空间通常需要结合命中率、重试率等指标在自己的业务上实测，不能照搬外部案例数字。

### 31.1.4 成本模型构建：从单次调用到月度预算

构建成本模型是成本工程的第一步。一个完整的成本模型应该能够预测不同流量级别下的月支出。

```python
"""
第31章 代码示例：LLM应用成本模型构建
"""

from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from dataclasses import dataclass

@dataclass
class ModelPricing:
    """模型定价配置"""
    name: str
    input_price_per_1m: float  # 每百万Token输入价格（美元）
    output_price_per_1m: float  # 每百万Token输出价格（美元）

@dataclass
class UsageScenario:
    """使用场景定义"""
    name: str
    avg_input_tokens: int       # 平均输入Token数
    avg_output_tokens: int      # 平均输出Token数
    daily_calls: int            # 日调用次数
    cache_hit_rate: float = 0   # 缓存命中率
    retry_rate: float = 0.05    # 重试率

class CostModel:
    """
    LLM应用成本模型

    从单次调用到月度预算的完整成本计算
    """

    def __init__(self, pricing: ModelPricing):
        # 定价从外部配置传入，不在代码中写死单价；模型名与密钥按 0.5 节配置 .env
        self.pricing = pricing

    def per_call_cost(self, input_tokens: int, output_tokens: int) -> float:
        """计算单次调用的成本（美元）"""
        input_cost = (input_tokens / 1_000_000) * self.pricing.input_price_per_1m
        output_cost = (output_tokens / 1_000_000) * self.pricing.output_price_per_1m
        return input_cost + output_cost

    def daily_cost(
        self,
        daily_calls: int,
        avg_input_tokens: int,
        avg_output_tokens: int,
        cache_hit_rate: float = 0.0,
        retry_rate: float = 0.05
    ) -> dict:
        """
        计算每日成本

        参数：
            daily_calls: 日调用次数
            avg_input_tokens: 平均输入Token
            avg_output_tokens: 平均输出Token
            cache_hit_rate: 缓存命中率
            retry_rate: 重试率
        """
        # 考虑缓存：缓存命中的调用不产生费用
        effective_calls = daily_calls * (1 - cache_hit_rate)

        # 考虑重试：重试增加额外调用
        total_calls = effective_calls * (1 + retry_rate)

        # 计算费用
        base_cost = self.per_call_cost(avg_input_tokens, avg_output_tokens)
        total_cost = base_cost * total_calls

        return {
            "model": self.pricing.name,
            "daily_calls_raw": daily_calls,
            "cache_hit_rate": cache_hit_rate,
            "effective_calls": effective_calls,
            "retry_rate": retry_rate,
            "total_calls": total_calls,
            "per_call_cost": round(base_cost, 6),
            "daily_cost": round(total_cost, 2),
            "monthly_cost": round(total_cost * 30, 2),
            "yearly_cost": round(total_cost * 365, 2)
        }

    def monthly_budget(
        self,
        scenarios: List[UsageScenario]
    ) -> Dict[str, dict]:
        """
        计算多场景下的月度预算

        参数：
            scenarios: 使用场景列表

        返回：
            dict: 每个场景的成本明细
        """
        results = {}

        for scenario in scenarios:
            cost = self.daily_cost(
                daily_calls=scenario.daily_calls,
                avg_input_tokens=scenario.avg_input_tokens,
                avg_output_tokens=scenario.avg_output_tokens,
                cache_hit_rate=scenario.cache_hit_rate,
                retry_rate=scenario.retry_rate
            )
            results[scenario.name] = cost
            print(f"\n场景：{scenario.name}")
            print(f"  缓存命中率：{scenario.cache_hit_rate*100:.0f}%")
            print(f"  重试率：{scenario.retry_rate*100:.0f}%")
            print(f"  日调用(原始)：{scenario.daily_calls}")
            print(f"  日调用(有效)：{cost['effective_calls']:.0f}")
            print(f"  单次调用成本：{cost['per_call_cost']:.6f}")
            print(f"  每日成本：{cost['daily_cost']}")
            print(f"  月度成本：{cost['monthly_cost']}")
            print(f"  年度成本：{cost['yearly_cost']}")

        return results

# 使用示例
def demo_cost_model():
    # 定价应从外部配置（环境变量/配置中心）读取，这里仅演示成本模型结构
    light_pricing = ModelPricing("轻量档位模型", 0.0, 0.0)
    strong_pricing = ModelPricing("强档位模型", 0.0, 0.0)

    model_light = CostModel(light_pricing)

    scenarios = [
        UsageScenario(
            name="客服问答（简单）",
            avg_input_tokens=300,    # 提示词+简短上下文
            avg_output_tokens=150,
            daily_calls=50000,      # 5万次/日
            cache_hit_rate=0.3,     # 30%缓存命中率
            retry_rate=0.03
        ),
        UsageScenario(
            name="文档分析（中等）",
            avg_input_tokens=5000,  # 检索文档约5000 Token
            avg_output_tokens=500,
            daily_calls=5000,       # 5000次/日
            cache_hit_rate=0.1,     # 10%缓存命中率（文档多样性强）
            retry_rate=0.05
        ),
        UsageScenario(
            name="代码生成（复杂）",
            avg_input_tokens=2000,
            avg_output_tokens=1500,
            daily_calls=2000,       # 2000次/日
            cache_hit_rate=0.0,     # 代码内容几乎不重复
            retry_rate=0.08
        ),
    ]

    print(f"\n当前模型：{model_light.pricing.name}")
    results = model_light.monthly_budget(scenarios)

    # 汇总
    total_monthly = sum(
        r["monthly_cost"] for r in results.values()
    )
    print(f"\n月度总成本（轻量档位）：{total_monthly:.2f}")

    # 对比：同一批场景改用强档位模型
    model_strong = CostModel(strong_pricing)
    strong_total = sum(
        model_strong.daily_cost(
            s.daily_calls, s.avg_input_tokens, s.avg_output_tokens,
            s.cache_hit_rate, s.retry_rate
        )["monthly_cost"]
        for s in scenarios
    )
    print(f"月度总成本（强档位）：{strong_total:.2f}")

if __name__ == "__main__":
    demo_cost_model()
```

---

## 31.2 Token优化策略

Token优化的目标是用最少的Token完成同等质量的任务。以下是六种经过验证的有效策略。

### 31.2.1 提示词精简：去除冗余、压缩上下文

提示词精简是成本最低、见效最快的优化手段。提示词中常见冗余修饰与重复指令，精简后通常能在不损失质量的前提下压缩 Token。

**精简示例**：

```
原始提示词（350 Token）：
"你是一个专业的客服助手。你的任务是为客户提供准确、友好、及时的
服务。请基于以下客户信息，使用专业但不生硬的语气，回复客户关于
订单状态的咨询。注意：不要编造信息，如不确定请如实告知。回复格式
为：首先问候客户，然后告知当前订单状态，最后提供下一步建议。"

精简后（180 Token）：
"你是一个客服助手。基于客户信息回复订单状态咨询。
规则：不编造信息；格式：问候→状态→下一步建议。语气：专业友好。"
```

**工具辅助的精简方法**：

```python
"""
第31章 代码示例：提示词精简与Token优化
"""

import tiktoken  # OpenAI的Token计数器

class PromptOptimizer:
    """
    提示词优化器

    功能：
    1. Token计数
    2. 冗余检测
    3. 自动精简
    """

    def __init__(self, encoding: str = "cl100k_base"):
        # 编码方式按所用模型的分词器选择
        self.encoder = tiktoken.get_encoding(encoding)

    def count_tokens(self, text: str) -> int:
        """统计Token数量"""
        return len(self.encoder.encode(text))

    def analyze(self, prompt: str) -> dict:
        """分析提示词的Token分布"""
        tokens = self.encoder.encode(prompt)

        analysis = {
            "total_tokens": len(tokens),
            "char_count": len(prompt),
            "avg_chars_per_token": len(prompt) / max(len(tokens), 1),
            "estimated_cost": self._estimate_cost(len(tokens), 0),
        }

        # 检测冗余：重复的词语和模式
        words = prompt.split()
        unique_words = set(words)
        repetition_rate = 1 - (len(unique_words) / max(len(words), 1))

        analysis["repetition_rate"] = round(repetition_rate, 3)
        analysis["unique_word_ratio"] = round(1 - repetition_rate, 3)

        return analysis

    def _estimate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        model: str | None = None
    ) -> dict:
        """预估成本：单价从外部配置读取，这里只返回 Token 口径"""
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    def compress_system_prompt(self, prompt: str, target_ratio: float = 0.7) -> str:
        """
        压缩系统提示词

        策略：
        1. 移除冗余修饰词
        2. 合并相似的指令
        3. 缩写固定表达
        4. 格式扁平化
        """
        import re

        # 策略1：移除冗余词
        redundant_words = [
            "专业的", "友好的", "准确的", "及时的",
            "务必", "请务必", "请注意",
            "首先", "然后", "最后",
        ]
        for word in redundant_words:
            prompt = prompt.replace(word, "")

        # 策略2：合并连续的空格和换行
        prompt = re.sub(r"\n{3,}", "\n\n", prompt)
        prompt = re.sub(r" {2,}", " ", prompt)

        # 策略3：压缩长的举例说明
        prompt = re.sub(
            r"例如.*?(?=\n|$)",
            "(例：...)",
            prompt
        )

        # 策略4：格式扁平化
        prompt = re.sub(
            r"\d+\.\s+",
            "- ",
            prompt
        )

        original_tokens = self.count_tokens(prompt)
        target_tokens = int(original_tokens * target_ratio)

        # 如果仍然超出目标，进一步压缩
        while self.count_tokens(prompt) > target_tokens and len(prompt) > 100:
            # 移除最后一个句子
            last_period = prompt.rfind("。")
            if last_period > 0:
                prompt = prompt[:last_period + 1]
            else:
                # 移除最后一行
                lines = prompt.strip().split("\n")
                if len(lines) > 1:
                    prompt = "\n".join(lines[:-1])
                else:
                    break

        return prompt

# 使用示例
def demo_prompt_optimization():
    optimizer = PromptOptimizer()

    original_prompt = """
你是一个专业的客服助手。你的任务是为客户提供准确、友好、及时的
服务。请基于以下客户信息，使用专业但不生硬的语气，回复客户关于
订单状态的咨询。注意：不要编造信息，如不确定请如实告知。回复格式
为：首先问候客户，然后告知当前订单状态，最后提供下一步建议。
另外，请注意保持语气礼貌且专业，避免使用过于口语化的表达。
"""

    print("原始提示词分析：")
    analysis = optimizer.analyze(original_prompt)
    original_tokens = analysis['total_tokens']
    print(f"  Token数：{analysis['total_tokens']}")
    print(f"  字符数：{analysis['char_count']}")
    print(f"  词重复率：{analysis['repetition_rate']:.1%}")

    compressed = optimizer.compress_system_prompt(original_prompt, target_ratio=0.6)
    compressed_analysis = optimizer.analyze(compressed)

    print(f"\n压缩后提示词：")
    print(f"  Token数：{compressed_analysis['total_tokens']}（减少{original_tokens - compressed_analysis['total_tokens']}个）")
    print(f"  内容：\n{compressed}")

if __name__ == "__main__":
    demo_prompt_optimization()
```

### 31.2.2 上下文窗口管理：裁剪与摘要

上下文窗口（Context Window）的管理是Token优化的核心议题。过多的上下文不仅增加成本，还可能引入噪声、降低模型性能。

**管理策略对比**：

| 策略 | 描述 | 适用场景 | 成本影响 |
|------|------|---------|---------|
| **固定裁剪** | 只保留上下文中最重要的前 N 个 Token | 简单问答 | 减少输入 Token |
| **滑动窗口** | 只保留时间上最近的 N 条对话记录 | 多轮对话 | 减少输入 Token |
| **分层摘要** | 对旧对话进行摘要，用摘要替代原文 | 长对话 | 显著压缩历史占用 |
| **选择性检索** | RAG 中只检索最相关的文档片段 | 知识问答 | 减少检索片段占用 |

### 31.2.3 批处理与合并请求

当有大量相互独立的请求时，可以将它们合并为一次调用，减少系统提示词等重复部分的消耗；配合异步并发可以进一步提高吞吐。需要注意：合批只适用于彼此独立的问题，存在上下文依赖的多轮对话不能合并。

```python
"""
第31章 代码示例：批处理请求合并
模型名与密钥按 0.5 节配置 .env（OPENAI_MODEL）
"""

import os
from typing import List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

class BatchProcessor:
    """
    批处理器：合并多个独立请求为一次调用

    原理：将 N 个独立问题合并到一个提示词中，
    模型在单次输出中完成所有回答。
    """

    def __init__(self, model: str | None = None):
        # 模型名从环境变量读取，配置见 0.5 节
        self.llm = ChatOpenAI(model=model or os.getenv("OPENAI_MODEL"), temperature=0)

        self.batch_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个批量处理助手。以下包含多个独立的问题，"
                       "请逐个回答，每个回答前标注序号 [1], [2], ..."),
            ("human", "{questions_batch}")
        ])

    async def batch_process(self, questions: List[str]) -> List[str]:
        """
        批量处理多个问题

        参数：
            questions: 问题列表

        返回：
            List[str]: 回答列表
        """
        # 合并问题
        batch_text = "\n\n".join(
            f"[{i+1}] {q}" for i, q in enumerate(questions)
        )

        # 单次调用
        response = await (self.batch_prompt | self.llm).ainvoke({
            "questions_batch": batch_text
        })

        # 解析回答
        import re
        answers = re.split(r"\[\d+\]", response.content)
        answers = [a.strip() for a in answers if a.strip()]

        return answers

    def cost_comparison(self, n: int, avg_tokens_per_q: int = 100) -> dict:
        """
        对比分批和合批的成本

        参数：
            n: 请求数量
            avg_tokens_per_q: 每个问题的平均Token数
        """
        # 分批调用：每次都有完整的系统提示词
        batch_system_prompt = 50  # "你是一个助手"的Token数
        per_call = batch_system_prompt + avg_tokens_per_q

        # 合批调用：系统提示词共享一次
        combined = batch_system_prompt + (n * avg_tokens_per_q)

        saving = (n * per_call - combined) / (n * per_call) * 100

        return {
            "individual_tokens": n * per_call,
            "batch_tokens": combined,
            "tokens_saved": n * per_call - combined,
            "saving_percentage": round(saving, 1)
        }

# 使用示例
async def demo_batch():
    processor = BatchProcessor()

    questions = [
        "Python的PEP 8是什么？",
        "什么是REST API？",
        "Git的merge和rebase有什么区别？",
        "什么是Docker容器？",
        "解释一下什么是微服务。",
    ]

    print("成本对比（5个独立问题）：")
    cost = processor.cost_comparison(n=5)
    print(f"  分批调用：{cost['individual_tokens']} Token")
    print(f"  合批调用：{cost['batch_tokens']} Token")
    print(f"  节省：{cost['saving_percentage']}%")

    print("\n批量处理结果：")
    answers = await processor.batch_process(questions)
    for i, (q, a) in enumerate(zip(questions, answers), 1):
        print(f"\n  Q{i}: {q}")
        print(f"  A{i}: {a[:100]}...")

if __name__ == "__main__":
    import asyncio
    asyncio.run(demo_batch())
```

### 31.2.4 结构化输出减少Token消耗

通过要求模型输出结构化格式（如JSON、Markdown表格），可以显著减少不必要的解释性文本：

```
用户问题：请列出Python的三方数据科学库

非结构化输出（约150 Token）：
"Python有很多优秀的数据科学库。其中NumPy是基础，提供了数组操作；
Pandas用于数据分析；Matplotlib用于数据可视化；Scikit-learn用于
机器学习；TensorFlow和PyTorch用于深度学习。这些都是数据科学领域
最常用的库。"

结构化输出（约50 Token）：
- NumPy: 数组计算
- Pandas: 数据分析
- Matplotlib: 可视化
- Scikit-learn: 机器学习
- TensorFlow/PyTorch: 深度学习

结构化输出去掉了重复的铺垫与连接句，输出 Token 明显下降；具体压缩幅度随任务而定，应以离线评估集上的实测为准。
```

---

## 31.3 缓存策略

### 31.3.1 精确缓存：相同输入直接返回

精确缓存（Exact Cache）是最基础的缓存方式——当输入完全相同（包括系统提示词+用户输入）时，直接返回之前的结果。

**实现方式对比**：

| 方案 | 存储 | 性能 | 持久化 | 分布式 |
|------|------|------|--------|--------|
| LangChain InMemoryCache | 内存 | 最快 | 否 | 否 |
| RedisCache | Redis | 快 | 是 | 是 |
| SQLiteCache | 文件 | 中 | 是 | 否 |
| S3Cache | 对象存储 | 慢 | 是 | 是 |

### 31.3.2 语义缓存：相似输入复用结果

语义缓存（Semantic Cache）比精确缓存更强大——当输入"语义相似"时，即使字面上不完全相同，也能复用缓存结果。

```python
"""
第31章 代码示例：语义缓存实现
"""

import hashlib
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass

@dataclass
class CacheEntry:
    """缓存条目"""
    query: str
    response: str
    embedding: List[float]
    timestamp: datetime
    ttl_seconds: int = 3600  # 默认1小时

    @property
    def is_expired(self) -> bool:
        return (datetime.now() - self.timestamp).total_seconds() > self.ttl_seconds

class SemanticCache:
    """
    语义缓存

    基于嵌入向量的相似度匹配，支持语义级别的缓存复用
    """

    def __init__(
        self,
        similarity_threshold: float = 0.92,
        max_size: int = 1000,
        default_ttl: int = 3600
    ):
        self.entries: List[CacheEntry] = []
        self.similarity_threshold = similarity_threshold
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.hits = 0
        self.misses = 0

    def _cosine_similarity(
        self, emb1: List[float], emb2: List[float]
    ) -> float:
        """计算余弦相似度"""
        v1 = np.array(emb1)
        v2 = np.array(emb2)
        dot = np.dot(v1, v2)
        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
        return float(dot / norm) if norm > 0 else 0

    def get(self, query: str, embedding: List[float]) -> Optional[str]:
        """
        获取缓存结果

        参数：
            query: 查询文本
            embedding: 查询的嵌入向量

        返回：
            Optional[str]: 缓存的结果，未命中则返回None
        """
        # 先尝试精确匹配
        for entry in self.entries:
            if entry.query == query and not entry.is_expired:
                self.hits += 1
                return entry.response

        # 再尝试语义匹配
        best_match = None
        best_score = 0

        for entry in self.entries:
            if entry.is_expired:
                continue

            score = self._cosine_similarity(embedding, entry.embedding)
            if score > best_score:
                best_score = score
                best_match = entry

        if best_match and best_score >= self.similarity_threshold:
            self.hits += 1
            return best_match.response

        self.misses += 1
        return None

    def set(
        self,
        query: str,
        response: str,
        embedding: List[float],
        ttl: Optional[int] = None
    ):
        """
        设置缓存

        参数：
            query: 查询文本
            response: 回答内容
            embedding: 查询的嵌入向量
            ttl: 过期时间（秒）
        """
        # 清理过期条目
        self._cleanup()

        # 如果缓存已满，删除最旧的条目
        if len(self.entries) >= self.max_size:
            self.entries.sort(key=lambda e: e.timestamp)
            self.entries = self.entries[len(self.entries) // 2:]

        # 添加新条目
        entry = CacheEntry(
            query=query,
            response=response,
            embedding=embedding,
            timestamp=datetime.now(),
            ttl_seconds=ttl or self.default_ttl
        )
        self.entries.append(entry)

    def _cleanup(self):
        """清理过期条目"""
        self.entries = [e for e in self.entries if not e.is_expired]

    def stats(self) -> dict:
        """查看缓存统计"""
        total = self.hits + self.misses
        return {
            "size": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / max(total, 1) * 100, 1),
            "expired_entries": sum(1 for e in self.entries if e.is_expired)
        }

# 使用示例
def demo_semantic_cache():
    from langchain_openai import OpenAIEmbeddings

    cache = SemanticCache(similarity_threshold=0.85)
    embedder = OpenAIEmbeddings(model="text-embedding-3-small")

    # 第一次查询（缓存未命中）
    query1 = "Python中如何读取CSV文件？"
    emb1 = embedder.embed_query(query1)
    result = cache.get(query1, emb1)
    print(f"查询1（缓存未命中）：{result}")

    # 缓存结果
    cache.set(query1, "使用 pandas.read_csv() 或 csv模块。", emb1)

    # 语义相似的查询（应命中缓存）
    query2 = "Python怎么读取csv格式的数据？"
    emb2 = embedder.embed_query(query2)
    result = cache.get(query2, emb2)
    print(f"查询2（语义命中）：{result}")

    # 不同语义的查询（应未命中）
    query3 = "Java中如何读取文件？"
    emb3 = embedder.embed_query(query3)
    result = cache.get(query3, emb3)
    print(f"查询3（语义不同，未命中）：{result}")

    print(f"\n缓存统计：{cache.stats()}")

if __name__ == "__main__":
    demo_semantic_cache()
```

### 31.3.3 Prompt Caching：模型侧前缀缓存

Prompt Caching 是模型侧提供的前缀缓存能力：当多个请求共享相同的前缀内容（系统提示词、固定示例、长文档上下文）时，模型侧只计算一次前缀，后续请求复用其计算结果。

**命中条件**：
- 前缀内容逐字一致：空格、顺序、分隔符、示例编号都不能变化，任何一处改动都会导致未命中。
- 前缀长度达到模型侧的最低要求，且在缓存有效期内。
- 前缀与可变部分的位置稳定：固定内容放在开头，用户输入与检索片段放在后面。

**失效与误命中风险**：
- 前缀更新后，旧缓存条目会整体失效；上下文文档被修改时，要主动清除相关缓存，避免返回过时内容。
- 语义缓存存在误召回风险：语义相似但答案不同的查询可能被错误复用，因此阈值不能设得过低，高风险场景优先走精确缓存。

**使用最佳实践**：
1. 将所有固定内容（系统提示词、Few-shot 示例）放在提示词的开头。
2. 保持缓存区内容完全一致（即使多一个空格也可能导致未命中）。
3. 在 LangChain 中使用固定的 SystemMessage 前缀。

如图 31-2 所示，请求先做精确匹配，未命中再做语义相似度判断，仍未命中才调用模型并回写缓存；每一层命中都直接复用既有结果。

```mermaid
flowchart TD
    Q["新请求"] --> E["计算输入指纹 / 嵌入"]
    E --> M1{"精确缓存命中？"}
    M1 -->|"命中"| R1["直接返回缓存结果"]
    M1 -->|"未命中"| M2{"语义相似度达阈值？"}
    M2 -->|"命中"| R2["复用语义缓存结果"]
    M2 -->|"未命中"| C["调用模型并写入缓存"]
```

<p align="center"><b>图 31-2 缓存命中路径</b></p>

### 31.3.4 缓存失效策略与一致性

缓存失效（Cache Invalidation）是缓存系统中最难解决的问题之一。

**失效策略对比**：

| 策略 | 机制 | 适用场景 | 缺点 |
|------|------|---------|------|
| **TTL失效** | 到达预设时间后自动失效 | 大部分场景 | 可能服务旧数据 |
| **主动失效** | 数据更新时主动清除相关缓存 | 数据确定性场景 | 实现复杂 |
| **版本号失效** | 每次模型更新时递增版本号 | 模型版本更新 | 粒度粗 |
| **LRU淘汰** | 缓存满时淘汰最久未使用的条目 | 内存有限的场景 | 热点数据可能被误伤 |

---

## 31.4 模型路由优化

模型路由（Model Routing）是成本工程的核心策略之一——**不把所有的任务都交给最强的模型**，而是根据任务复杂度，动态选择最合适的模型。

### 31.4.1 大小模型协同：简单任务用小模型

"小模型做简单任务，大模型做复杂任务"是最直观的成本优化策略。关键在于：**如何判断一个任务的复杂度**？

**复杂度判断方法**：

| 方法 | 描述 | 判断质量 | 实现成本 |
|------|------|--------|---------|
| **规则判断** | 基于关键词、问题长度等规则 | 低 | 极低 |
| **分类模型** | 用轻量模型判断复杂度 | 中 | 低 |
| **度量学习** | 基于历史调用数据的复杂度预测 | 高 | 高 |
| **自适应路由** | 先用轻量模型回答，低置信度时升级到强档位 | 高 | 中 |

### 31.4.2 基于任务复杂度的动态路由

动态路由系统根据实时判断的任务复杂度，将请求分发到不同档位的模型；判断不达标或主模型不可用时，沿降级链向上升级或向下兜底。整体决策路径如图 31-3 所示。

```mermaid
flowchart TD
    T["用户任务"] --> C{"复杂度判断"}
    C -->|"简单"| L["轻量档位模型"]
    C -->|"中等"| M["中等档位模型"]
    C -->|"复杂"| S["强档位模型"]
    L --> F{"质量达标？"}
    M --> F
    S --> F
    F -->|"不达标"| D["升级到上一档位"]
    F -->|"达标"| R["返回结果"]
    S -->|"主模型不可用"| G["降级链：备用档位 → 缓存/兜底回复"]
```

<p align="center"><b>图 31-3 模型路由与降级决策树</b></p>

```python
"""
第31章 代码示例：基于任务复杂度的模型路由
"""

from typing import List, Dict, Any, Optional
from enum import Enum
from dataclasses import dataclass

class ComplexityLevel(str, Enum):
    """复杂度等级"""
    SIMPLE = "simple"        # 简单（轻量档位足够）
    MEDIUM = "medium"        # 中等（中等档位）
    COMPLEX = "complex"      # 复杂（强档位）

@dataclass
class ModelRoute:
    """模型路由配置"""
    complexity: ComplexityLevel
    model_name: str          # 对应配置中的模型档位键
    cost_weight: float       # 相对成本权重，非具体单价
    fallback_model: Optional[str] = None  # 降级备用档位

class CostAwareRouter:
    """
    成本感知的模型路由器

    根据任务复杂度动态选择模型，内置降级和兜底策略
    """

    def __init__(self):
        self.routes = {
            ComplexityLevel.SIMPLE: ModelRoute(
                complexity=ComplexityLevel.SIMPLE,
                model_name="light",
                cost_weight=1.0
            ),
            ComplexityLevel.MEDIUM: ModelRoute(
                complexity=ComplexityLevel.MEDIUM,
                model_name="medium",
                cost_weight=3.0,
                fallback_model="light"
            ),
            ComplexityLevel.COMPLEX: ModelRoute(
                complexity=ComplexityLevel.COMPLEX,
                model_name="strong",
                cost_weight=10.0,
                fallback_model="light"
            ),
        }

        self.usage_stats = {l: {"calls": 0, "cost": 0.0} for l in ComplexityLevel}

    def classify_complexity(self, task: str) -> ComplexityLevel:
        """
        判断任务复杂度

        基于规则 + 简单特征
        """
        # 规则1：短查询通常是简单任务
        if len(task) < 50:
            return ComplexityLevel.SIMPLE

        # 规则2：包含特定关键词的任务为复杂任务
        complex_keywords = [
            "分析", "对比", "优化", "设计", "架构",
            "推理", "计算", "证明", "推导",
            "代码生成", "调试", "重构",
            "法律", "合同", "财务", "分析报告"
        ]
        for kw in complex_keywords:
            if kw in task:
                return ComplexityLevel.COMPLEX

        # 规则3：长度过长视为复杂
        if len(task) > 500:
            return ComplexityLevel.COMPLEX

        # 规则4：默认中等
        return ComplexityLevel.MEDIUM

    def route(self, task: str) -> ModelRoute:
        """
        路由决策：返回应该使用哪个模型

        参数：
            task: 用户任务描述

        返回：
            ModelRoute: 路由决策
        """
        level = self.classify_complexity(task)
        route = self.routes[level]

        # 统计
        self.usage_stats[level]["calls"] += 1
        self.usage_stats[level]["cost"] += route.cost_weight

        return route

    def get_routing_stats(self) -> Dict:
        """获取路由统计"""
        total_calls = sum(s["calls"] for s in self.usage_stats.values())
        total_cost = sum(s["cost"] for s in self.usage_stats.values())

        return {
            "distribution": {
                level.value: {
                    "calls": stats["calls"],
                    "percentage": round(stats["calls"] / max(total_calls, 1) * 100, 1),
                    "cost": round(stats["cost"], 4)
                }
                for level, stats in self.usage_stats.items()
            },
            "total_calls": total_calls,
            "total_cost": round(total_cost, 4),
            "avg_cost_per_call": round(total_cost / max(total_calls, 1), 6)
        }

# 使用示例
def demo_router():
    router = CostAwareRouter()

    tasks = [
        "你好，今天天气怎么样？",                    # 简单
        "帮我写一封邮件给客户。",                     # 中等
        "分析这段代码的时间复杂度并给出优化建议。",    # 复杂
        "Python列表和元组的区别？",                    # 简单
        "设计一个高并发的消息队列架构。",              # 复杂
        "什么是Docker？",                              # 简单
    ]

    print("路由决策表：")
    print(f"{'任务':<40} {'复杂度':<10} {'模型档位':<20}")
    print("-" * 70)

    for task in tasks:
        route = router.route(task)
        print(f"{task[:38]:<40} {route.complexity.value:<10} {route.model_name:<20}")

    print(f"\n路由统计：")
    stats = router.get_routing_stats()
    for level, info in stats["distribution"].items():
        print(f"  {level}: {info['calls']}次 ({info['percentage']}%), 成本权重: {info['cost']}")
    print(f"  总调用: {stats['total_calls']}次, 总成本: {stats['total_cost']}")
    print(f"  平均单次: {stats['avg_cost_per_call']}")

if __name__ == "__main__":
    demo_router()
```

### 31.4.3 基于成本的路由策略

除了任务复杂度，成本路由还可以考虑以下因素：
- **用户等级**：VIP用户使用更强模型，免费用户使用弱模型
- **时段策略**：高峰期使用弱模型降本，低峰期使用强模型保证质量
- **预算状态**：月初预算充裕时用强模型，月末预算紧张时降级

### 31.4.4 降级与兜底策略

当主模型不可用（配额超限、API 故障、网络异常）时，降级策略确保服务不中断：

```
强档位主模型
  → 首次降级：中等/轻量档位，成本下降，质量略有下降
    → 二次降级：本地部署模型，成本最低，质量明显下降
      → 三次降级：缓存返回或兜底回复，零模型调用，功能受限
```

### 31.4.5 成本与质量的边界判断

成本优化不是把 Token 压到越少越好，而是在质量可接受的前提下降低成本。判断一项优化是否越过边界，可按以下顺序：

1. **先看正确性与忠实度**：答案是否有据可依、是否出现幻觉，这是不可让步的底线；再谈延迟与成本。
2. **离线对比再上线**：换档位、裁剪上下文、合并请求之前，先在第 29 章的评估集上对比质量指标，下降幅度超过业务容忍度即不可接受。
3. **灰度观察主观反馈**：离线指标改善不等于体验变好，灰度期间要同时看用户反馈；出现"指标上升、体验下降"时回退方案。
4. **必要上下文不能省**：为省 Token 删掉检索片段、约束条件或示例，往往会以更高的重答率和人工介入成本抵消节省。

---

## 31.5 成本监控与预算管理

### 31.5.1 实时成本追踪系统设计

一个完整的成本追踪系统需要捕获每个请求的模型、Token消耗、延迟和用户信息：

```python
"""
第31章 代码示例：实时成本追踪系统
"""

import json
import time
from datetime import datetime
from typing import Dict, Optional
from collections import defaultdict

class CostTracker:
    """
    实时成本追踪器

    记录每次LLM调用的成本，支持多维度归因分析
    """

    def __init__(self, pricing: Dict[str, Dict[str, float]] | None = None):
        self.records = []
        # 定价从外部配置传入，结构为 {模型档位: {"input": 单价, "output": 单价}}
        self._cache = pricing or {}

    def record_call(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        user_id: str = "anonymous",
        feature: str = "default",
        success: bool = True,
        latency_ms: float = 0
    ):
        """
        记录一次LLM调用

        参数：
            model: 模型名称
            input_tokens: 输入Token数
            output_tokens: 输出Token数
            user_id: 用户标识
            feature: 功能模块
            success: 是否成功
            latency_ms: 延迟（毫秒）
        """
        # 查询当前模型定价
        price = self._get_pricing(model)

        input_cost = (input_tokens / 1_000_000) * price["input"]
        output_cost = (output_tokens / 1_000_000) * price["output"]

        record = {
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_cost": round(input_cost, 6),
            "output_cost": round(output_cost, 6),
            "total_cost": round(input_cost + output_cost, 6),
            "user_id": user_id,
            "feature": feature,
            "success": success,
            "latency_ms": round(latency_ms, 1)
        }

        self.records.append(record)

    def _get_pricing(self, model: str) -> Dict:
        """获取模型定价；未配置的档位返回零单价，避免写死价格"""
        return self._cache.get(model, {"input": 0.0, "output": 0.0})

    def get_stats(self, period: str = "all") -> Dict:
        """获取统计摘要"""
        if period == "today":
            today = datetime.now().strftime("%Y-%m-%d")
            records = [r for r in self.records if r["timestamp"].startswith(today)]
        else:
            records = self.records

        if not records:
            return {"error": "无数据"}

        total_cost = sum(r["total_cost"] for r in records)
        total_tokens = sum(r["total_tokens"] for r in records)

        # 按模型统计
        by_model = defaultdict(lambda: {"calls": 0, "cost": 0, "tokens": 0})
        for r in records:
            by_model[r["model"]]["calls"] += 1
            by_model[r["model"]]["cost"] += r["total_cost"]
            by_model[r["model"]]["tokens"] += r["total_tokens"]

        # 按功能统计
        by_feature = defaultdict(lambda: {"calls": 0, "cost": 0})
        for r in records:
            by_feature[r["feature"]]["calls"] += 1
            by_feature[r["feature"]]["cost"] += r["total_cost"]

        return {
            "total_calls": len(records),
            "total_cost": round(total_cost, 4),
            "total_tokens": total_tokens,
            "avg_cost_per_call": round(total_cost / max(len(records), 1), 6),
            "avg_latency_ms": round(
                sum(r["latency_ms"] for r in records) / max(len(records), 1), 1
            ),
            "by_model": dict(by_model),
            "by_feature": dict(by_feature)
        }

    def export(self, path: str = "cost_records.json"):
        """导出成本记录"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)
        print(f"已导出 {len(self.records)} 条成本记录到 {path}")

# 使用示例
def demo_cost_tracker():
    tracker = CostTracker()

    # 模拟调用；模型字段使用配置中的档位键，延迟由真实运行采集
    tracker.record_call("light", 500, 200, "user001", "客服", True)
    tracker.record_call("strong", 2000, 800, "user002", "文档分析", True)
    tracker.record_call("light", 300, 100, "user001", "客服", True)
    tracker.record_call("strong", 5000, 1500, "user003", "代码生成", True)

    stats = tracker.get_stats()
    print("成本统计：")
    print(f"  总调用：{stats['total_calls']} 次")
    print(f"  总费用：{stats['total_cost']}")
    print(f"  平均单次：{stats['avg_cost_per_call']}")
    print(f"  平均延迟：{stats['avg_latency_ms']}ms")

    print(f"\n按模型档位统计：")
    for model, info in stats["by_model"].items():
        print(f"  {model}: {info['calls']}次, {info['cost']:.4f}")

    print(f"\n按功能统计：")
    for feature, info in stats["by_feature"].items():
        print(f"  {feature}: {info['calls']}次, 成本: {info['cost']:.4f}")

if __name__ == "__main__":
    demo_cost_tracker()
```

### 31.5.2 成本预警与自动限流

当成本超过预设阈值时，系统应自动触发预警和限流：

```python
"""
第31章 代码示例：成本预警与自动限流
"""

from datetime import datetime, timedelta
from typing import Optional

class CostAlert:
    """
    成本预警系统

    当成本超过阈值时触发告警，并支持自动限流
    """

    def __init__(
        self,
        daily_budget: float = 100.0,
        alert_threshold: float = 0.8,   # 预算的80%触发预警
        critical_threshold: float = 0.95,  # 预算的95%触发紧急告警+限流
        auto_throttle: bool = True
    ):
        self.daily_budget = daily_budget
        self.alert_threshold = alert_threshold
        self.critical_threshold = critical_threshold
        self.auto_throttle = auto_throttle
        self.today_cost = 0.0
        self.is_throttled = False

    def check(self, new_cost: float = 0) -> dict:
        """
        检查当前成本状态

        参数：
            new_cost: 新增的成本

        返回：
            dict: 预警信息
        """
        self.today_cost += new_cost
        usage_ratio = self.today_cost / self.daily_budget

        alerts = []
        action = "allow"

        if usage_ratio >= self.critical_threshold:
            alerts.append(f"紧急：日预算已使用{usage_ratio*100:.0f}%")
            if self.auto_throttle:
                self.is_throttled = True
                action = "throttle"
        elif usage_ratio >= self.alert_threshold:
            alerts.append(f"预警：日预算已使用{usage_ratio*100:.0f}%")
            action = "warn"

        return {
            "today_cost": round(self.today_cost, 2),
            "daily_budget": self.daily_budget,
            "usage_ratio": round(usage_ratio, 3),
            "remaining": round(self.daily_budget - self.today_cost, 2),
            "alerts": alerts,
            "action": action,
            "is_throttled": self.is_throttled
        }

    def reset_daily(self):
        """重置日预算计数器"""
        self.today_cost = 0.0
        self.is_throttled = False

# 使用示例
def demo_alert():
    alert = CostAlert(daily_budget=50.0, alert_threshold=0.7, critical_threshold=0.9)

    # 模拟一天内的成本变化
    costs = [5, 8, 12, 15, 10, 3, 2]

    for i, cost in enumerate(costs):
        status = alert.check(cost)
        if status["alerts"]:
            print(f"\n第{i+1}次调用后（+{cost}）：")
            for a in status["alerts"]:
                print(f"  {a}")
        if status["action"] == "throttle":
            print(f"  系统已自动限流（预算{status['usage_ratio']*100:.0f}%）")
            break

    print(f"\n最终状态：")
    final = alert.check(0)
    print(f"  日消耗：{final['today_cost']} / 预算 {final['daily_budget']}")
    print(f"  剩余预算：{final['remaining']}")

if __name__ == "__main__":
    demo_alert()
```

### 31.5.3 成本归因：按用户、按功能、按项目

成本归因是成本管理的核心能力——只有知道了"钱花在了哪里"，才能有针对性地优化。

**三维度归因分析**：

- **按用户**：识别消耗集中在哪些用户或用户群体，为配额与分级服务提供依据。
- **按功能模块**：定位成本最高的功能，优先优化占比最大的环节。
- **按项目**：支撑内部核算与成本分摊，判断各项目的投入产出。

归因结果用占比与趋势表达即可，具体金额随定价与流量变化，应以自己业务的账单数据为准。

### 31.5.4 ROI分析：LLM应用的投资回报

ROI（投资回报率）分析的目的是评估LLM应用带来的实际业务价值是否超过了其运营成本。

**ROI 计算公式**：

```
ROI = (业务价值 - 运营成本) / 运营成本 × 100%

其中：
  运营成本 = LLM 调用费用 + 基础设施费用 + 人力成本
  业务价值 = 人力节省 + 效率提升 + 收入增长 + 质量改善
```

业务价值中，人力节省与效率提升可以结合业务数据估算；响应时间、满意度等难以直接量化的部分应单独标注，不并入保守估计。投资回收期用累计收益覆盖累计成本的时间衡量，具体数值取决于自己业务的成本结构，不能照搬外部案例。

---

## 31.6 本章小结

本章从经济学视角全面剖析了LLM应用的成本结构，从Token计费机制到成本模型构建，从提示词优化到缓存策略，从模型路由到预算管理，构成了完整的成本工程知识体系。

**核心要点回顾**：

| 领域 | 核心策略 | 成本影响 |
|------|---------|---------|
| **Token优化** | 提示词精简、上下文裁剪、批处理、结构化输出 | 减少输入与输出 Token |
| **缓存策略** | 精确缓存 + 语义缓存 + 模型侧前缀缓存分层部署 | 降低重复请求的调用成本 |
| **模型路由** | 基于任务复杂度动态选择档位 | 避免强档位处理简单任务 |
| **成本监控** | 实时追踪、预警、归因分析 | 避免预算超支 |
| **预算管理** | 降级策略、自动限流、ROI 分析 | 控制成本在预算内 |

---

## 31.7 常见误区与避坑指南

| 误区 | 正确做法 |
|------|----------|
| 所有任务都用最强档位模型以求最佳质量 | 先按离线评估把任务分级，简单任务走轻量档位；档位升降以质量指标不下降为前提 |
| 提示词写详细一点效果更好 | 去除冗余修饰、合并相似指令可以压缩 Token，精简后要在评估集上确认质量未受影响 |
| 缓存命中率低就没必要做缓存 | 重复度高的请求值得先做精确缓存；命中率会随使用量提升，缓存同时降低重复请求的延迟 |
| 模型路由只要按"简单/复杂"二分即可 | 更精细的分级加降级链，能在保证体验的前提下压低成本；分级规则要随评估结果调整 |
| 成本监控上线后再做就行 | 成本监控应从开发早期就接入；没有监控时，一次配置错误（如所有流量误走强档位）就可能造成超额支出 |
| 语义缓存可以替代精确缓存 | 语义缓存有误召回风险（匹配到语义相似但答案不同的查询），建议"精确缓存优先，语义缓存兜底" |
