# 第32章 LLM应用的可解释性与透明度

> **章节概述**：大语言模型本质上是"黑盒"——我们在输入中注入提示词，模型返回输出，但中间的推理过程几乎不可见。在医疗、金融、法律等高风险领域，这种不可见性构成了严重的信任障碍。本章深入讲解LLM应用的可解释性技术：从思维链展示到检索结果溯源，从工具调用透明化到不确定性量化，以及在LangChain/LangGraph框架中的具体实现方法。读者将学会如何在保障模型性能的前提下，构建可解释、可追溯、可信赖的LLM应用。
>
> **前置知识**：第14章（Callbacks与可观测性）、第26章（LangGraph测试、调试与可视化）
>
> **学习目标**：
> 1. 理解LLM可解释性的核心价值与法规要求，区分"可追溯、可复现、可解释"三个概念
> 2. 掌握五种可解释性技术（思维链可视化、溯源、透明化、置信度、注意力归因）
> 3. 学会在LangChain/LangGraph中实现可解释性
> 4. 了解医疗、金融、法律场景的差异化可解释性要求
>
> **环境与口径**：本章示例基于 LangChain 1.x / LangGraph 1.x，运行环境为 Python 3.13+；代码中的模型名统一从环境变量 `OPENAI_MODEL` 读取（配置见 0.5 节），示例默认省略 `import os` 等导入细节。

---

## 32.1 为什么需要可解释性

### 32.1.1 LLM的黑盒问题与信任危机

大语言模型的核心架构——Transformer——本质上是一个极其深层的神经网络。虽然我们理解每一层的数学计算（自注意力、前馈网络、层归一化），但"这个模型为什么给出这个回答"的问题，至今没有完美的答案。

**黑盒问题的三个层次**：

| 层次 | 问题 | 影响 |
|------|------|------|
| **推理不可见** | 模型从输入到输出的中间推理过程不透明 | 无法判断决策依据是否合理 |
| **知识边界模糊** | 模型"知道什么、不知道什么"不明确 | 无法区分"模型知道的"和"模型幻觉的" |
| **行为不一致** | 相同输入在不同时间可能产生不同输出 | 难以建立对模型行为的稳定预期 |

**信任危机的具体表现**：

1. **医疗场景**：LLM建议某种治疗方案，但医生无法确认建议的科学依据。如果模型"编造"了一个不存在的临床研究结论，后果可能致命。
2. **法律场景**：LLM引用某条法律条款，律师需要确认条款是否存在、是否被修订过。如果模型引用了错误的法律条款，可能导致严重的法律决策失误。
3. **金融场景**：LLM推荐某只股票，但投资顾问无法了解推荐背后的分析逻辑。监管机构可能要求提供"投资建议的完整推理链"。

### 32.1.2 可追溯、可复现、可解释：三个被混用的概念

在工程实践中，"可解释性"经常被笼统地理解为"把思维链展示给用户看"。实际上，生产级可解释性体系包含三个层次不同、彼此支撑的目标：**能追溯（Traceable）**、**能复现（Reproducible）**、**能解释（Explainable）**。三者不能互相替代。

| 目标 | 回答的问题 | 工程落点 | 典型产物 |
|------|-----------|---------|---------|
| **可追溯（Traceability）** | 这次回答由哪些输入、哪些步骤、哪些证据得出 | 日志、调用链记录、工具调用记录、检索文档快照 | 带时间戳的事件流、可回放的执行轨迹 |
| **可复现（Reproducibility）** | 相同输入能否再跑一遍，结果是否一致或差异可解释 | 固化模型版本、提示词模板、参数、检索快照与状态记录 | 可重放的运行配置、检查点与输入快照 |
| **可解释（Explainability）** | 面向人（用户、监管、评审）讲清楚"为什么是这个结论" | 证据引用、结构化理由、不确定性标注、面向不同受众的解释视图 | 带来源标注的回答、推理摘要、复核意见 |

三者的关系是自下而上的支撑关系：

1. **追溯是底座**：如果系统连"调用过哪个模型、检索了哪些文档、传了什么参数"都没有记录，复现和解释都无从谈起。日志（Logging）记录原始事件，追踪（Tracing）把离散事件组织成有层级的调用链，证据引用（Citation）把结论逐条绑定到具体来源片段，三者共同构成追溯层。
2. **复现是工程保障**：仅有人工可读的轨迹还不够，还需要固定版本与配置，使评审者可以按记录重跑链路，验证结论是否稳定。依赖随机采样、在线文档变化或未记录参数的系统，难以满足复现要求。
3. **解释是面向人的表达**：追溯记录往往冗长且偏技术，需要经过整理与裁剪，形成对用户友好、对监管合规的解释视图。注意，思维链只是解释的一种素材；模型内部的注意力权重属于开发期归因手段，不等于面向用户的结论解释。

**常见误解**：认为"输出了思维链"就完成了可解释性建设。思维链解决的是"推理过程可见"，但缺少证据绑定与版本固化时，既无法追溯结论的来源，也不能保证复现；高风险场景必须把三层目标补齐。

如图 32-1 所示，三层目标在工程上对应三层信息：输入归因层记录回答由什么触发，推理轨迹层记录中间发生了什么，输出依据层记录结论凭什么成立。下层是上层的前提。

![可解释性的三层信息结构](../assets/figures/fig-32-1.webp)

<p align="center"><b>图 32-1 可解释性的三层信息结构</b></p>

### 32.1.3 可解释性的法规要求

全球多个监管机构已经对AI系统的可解释性提出了明确要求：

| 法规/标准 | 发布机构 | 核心要求 | 影响范围 |
|-----------|---------|---------|---------|
| **GDPR 第22条** | 欧盟 | 用户有权获得对自动化决策的解释 | 所有处理欧盟公民数据的AI系统 |
| **EU AI Act** | 欧盟 | 高风险AI系统必须提供透明度和可追溯性 | 分阶段落地实施 |
| **PIPL** | 中国 | 自动化决策的透明度和结果说明 | 中国境内AI应用 |
| **NYC Local Law 144** | 纽约市 | AI招聘工具必须进行偏见审计 | 纽约市雇主 |
| **FDA AI/ML框架** | 美国FDA | 医疗AI的"可解释性"是审批关键指标 | 医疗AI设备 |

**EU AI Act 对LLM应用的具体要求**（分阶段实施）：

```
高风险LLM应用必须满足：
1. 透明性（Transparency）：用户必须被告知正在与AI交互
2. 可追溯性（Traceability）：系统必须记录决策的关键步骤
3. 可解释性（Explainability）：用户有权获得对决策的解释
4. 人类监督（Human Oversight）：必须有机制允许人类干预
```

### 32.1.4 可解释性与性能的权衡

需要在可解释性和模型性能之间找到平衡——并非所有场景都需要同等级别的可解释性。

**权衡光谱**：

```
完全黑盒（高性能） ←——————————→ 完全透明（高可解释性）
    闭源大模型原始输出                   思维链 + 溯源 + 置信度
    最低延迟                              最高延迟
    最低成本                              最高成本
    最低合规                              最高合规
```

**分层可解释性策略**：

| 风险等级 | 应用场景 | 可解释性要求 | 推荐方法 |
|----------|---------|-------------|---------|
| **低风险** | 娱乐、创意写作、非关键问答 | 低 | 不需要特殊处理 |
| **中风险** | 客服、内容摘要、教育辅导 | 中 | 引用来源 + 思维链展示 |
| **高风险** | 医疗建议、法律分析、金融决策 | 高 | 溯源 + 置信度 + 人工审核 |
| **极高风险** | 自动驾驶、疾病诊断、司法判决 | 极高 | 目前不建议单独使用LLM |

---

## 32.2 可解释性技术

### 32.2.1 推理过程可视化：思维链展示

思维链（Chain-of-Thought, CoT）是最简单、最有效的可解释性技术。通过让模型展示推理的中间步骤，用户可以看到"模型是如何一步步得出结论的"。

**实现方式**：

```python
"""
第32章 代码示例：思维链推理过程展示
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

class CoTExplainer:
    """
    思维链解释器

    让模型展示推理过程，同时分离"推理步骤"和"最终答案"
    """

    def __init__(self, model: str | None = None):
        self.llm = ChatOpenAI(model=model or os.getenv("OPENAI_MODEL"), temperature=0)

        # 结构化思维链提示词
        self.cot_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是推理过程展示专家。请按照以下格式输出：\n\n"
                       "[推理过程]\n"
                       "步骤1：xxx\n"
                       "步骤2：xxx\n"
                       "...\n\n"
                       "[最终答案]\n"
                       "xxx\n\n"
                       "确保推理过程完整、逻辑清晰。"),
            ("human", "{question}")
        ])

        self.chain = self.cot_prompt | self.llm | StrOutputParser()

    async def explain(self, question: str) -> dict:
        """
        获取回答和推理过程

        返回：
            dict: {"reasoning": 推理过程, "answer": 最终答案, "full_output": 完整输出}
        """
        output = await self.chain.ainvoke({"question": question})

        # 解析输出
        reasoning = ""
        answer = output

        if "[推理过程]" in output and "[最终答案]" in output:
            parts = output.split("[最终答案]")
            reasoning = parts[0].replace("[推理过程]", "").strip()
            answer = parts[1].strip()

        return {
            "reasoning": reasoning,
            "answer": answer,
            "full_output": output
        }

    async def stream_reasoning(self, question: str):
        """
        流式展示推理过程（逐步输出）
        """
        print(f"问题：{question}\n")
        print("推理过程：")

        async for chunk in self.chain.astream({"question": question}):
            print(chunk, end="", flush=True)

# 使用示例
async def demo_cot():
    explainer = CoTExplainer()

    question = "一个商店先打8折，再满300减50。原价450元的商品最终多少钱？"

    result = await explainer.explain(question)
    print("=" * 60)
    print("思维链推理展示")
    print("=" * 60)
    print(f"\n推理过程：\n{result['reasoning']}")
    print(f"\n最终答案：{result['answer']}")

async def demo_streaming():
    """流式展示演示"""
    explainer = CoTExplainer()
    await explainer.stream_reasoning("如果3个苹果和2个香蕉的价格是26元，"
        "1个苹果和3个香蕉的价格是18元，"
        "请问1个苹果和1个香蕉各多少钱？"
    )

if __name__ == "__main__":
    import asyncio
    asyncio.run(demo_cot())
```

**思维链展示的前端集成**：

在前端（如React/Vue）中，可以将推理过程以"步骤卡片"的形式展示：

```
步骤1: 原价450元，先打8折
       450 × 0.8 = 360元

步骤2: 打完折后360元，再满300减50
       360 - 50 = 310元

最终答案：310元
```

### 32.2.2 检索结果溯源：引用与来源标注

在RAG系统中，可解释性的核心是"溯源"（Attribution/Source Citation）——让用户知道回答中的每条信息来自哪个文档的哪一页。

**溯源标记方法**：

```python
"""
第32章 代码示例：RAG检索结果溯源
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

@dataclass
class SourceDocument:
    """源文档"""
    id: str
    title: str
    page: int
    content: str
    score: float  # 检索相关性分数

class SourceTrackingRAG:
    """
    溯源RAG系统

    在回答中标注每条信息的来源文档
    """

    def __init__(self, model: str | None = None):
        self.llm = ChatOpenAI(model=model or os.getenv("OPENAI_MODEL"), temperature=0)

        # 带着来源信息生成答案的提示词
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个知识问答助手。在回答时，请使用文内引用标注每条信息的来源，"
                       "格式为【来源：文档标题，第X页】。\n"
                       "如果多个来源包含相同的信息，引用其中一个即可。\n"
                       "如果当前检索到的文档不足以回答用户问题，请明确说明。"),
            ("human", "问题：{question}\n\n"
                      "检索到的参考资料：\n{context}\n\n"
                      "请回答问题，并在回答中标注每条信息的来源。")
        ])

        self.chain = self.rag_prompt | self.llm | StrOutputParser()

    def format_context(self, sources: List[SourceDocument]) -> str:
        """格式化检索到的文档"""
        parts = []
        for i, src in enumerate(sources, 1):
            parts.append(f"[文档{i}] 标题：{src.title}（第{src.page}页，相关性{src.score:.2f}）\n"
                f"内容：{src.content}\n"
            )
        return "\n".join(parts)

    async def answer_with_sources(self,
        question: str,
        sources: List[SourceDocument]
    ) -> dict:
        """
        生成带来源标注的回答

        参数：
            question: 用户问题
            sources: 检索到的源文档列表

        返回：
            dict: {"answer": 带引用的回答, "sources": 来源列表}
        """
        context = self.format_context(sources)

        answer = await self.chain.ainvoke({
            "question": question,
            "context": context
        })

        return {
            "answer": answer,
            "sources": [
                {
                    "title": s.title,
                    "page": s.page,
                    "score": s.score
                }
                for s in sources
            ]
        }

    @staticmethod
    def parse_citations(answer: str) -> Dict[str, List[str]]:
        """
        从回答中解析引用标注

        返回：
            dict: answer字段->普通文本, citations->引用列表
        """
        import re
        citations = re.findall(r"【来源：(.+?，第.+?页)】", answer)
        clean_answer = re.sub(r"【来源：.+?】", "", answer)

        return {
            "text": clean_answer.strip(),
            "citations": citations
        }

# 使用示例
async def demo_source_tracking():
    rag = SourceTrackingRAG()

    sources = [
        SourceDocument(id="doc1",
            title="公司员工手册现行版",
            page=12,
            content="正式员工每年享有15天带薪年假。工作满10年增加至20天。",
            score=0.92
        ),
        SourceDocument(id="doc2",
            title="HR政策更新通知",
            page=3,
            content="现行政策起，新入职员工试用期结束后即可享受带薪年假，无需等待满一年。",
            score=0.85
        )
    ]

    question = "我今年刚入职，什么时候可以休年假？有多少天？"
    result = await rag.answer_with_sources(question, sources)

    print("问题：", question)
    print("\n回答（带来源标注）：")
    print(result["answer"])

    print("\n引用来源解析：")
    parsed = SourceTrackingRAG.parse_citations(result["answer"])
    for cite in parsed["citations"]:
        print(f"{cite}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(demo_source_tracking())
```

**溯源在前端的UI呈现**：

```
 公司年假政策：

正式员工每年享有15天带薪年假 [员工手册，第12页]。
现行政策起，新入职员工在试用期结束后即可申请年假 [HR政策更新，第3页]。

所以您今年可以休15天年假，试用期（通常6个月）结束后即可使用。
```

### 32.2.3 工具调用透明化：决策日志

在Agent系统中，可解释性的重点是展示工具调用的决策过程：Agent为什么选择这个工具、传入了什么参数、观察到了什么结果。

```python
"""
第32章 代码示例：Agent工具调用的透明化展示
"""

import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, field

@dataclass
class ToolCallRecord:
    """工具调用记录"""
    step: int
    thought: str              # 为什么选择这个工具
    tool_name: str             # 工具名称
    tool_input: Dict           # 工具输入参数
    tool_output: str           # 工具返回结果
    duration_ms: float         # 调用耗时
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class AgentDecisionLogger:
    """
    Agent决策日志记录器

    记录每个工具调用的前后文，生成完整的决策轨迹
    """

    def __init__(self):
        self.records: List[ToolCallRecord] = []
        self.current_step = 0

    def record_call(self,
        thought: str,
        tool_name: str,
        tool_input: Dict,
        tool_output: str,
        duration_ms: float
    ):
        """
        记录一次工具调用

        参数：
            thought: Agent的思考过程（为什么选用这个工具）
            tool_name: 工具名称
            tool_input: 工具输入参数
            tool_output: 工具返回结果
            duration_ms: 调用耗时（毫秒）
        """
        self.current_step += 1
        record = ToolCallRecord(step=self.current_step,
            thought=thought,
            tool_name=tool_name,
            tool_input=tool_input,
            tool_output=tool_output[:500],  # 截断长输出
            duration_ms=duration_ms
        )
        self.records.append(record)

    def get_trajectory(self) -> str:
        """生成可读的决策轨迹"""
        lines = ["Agent决策轨迹", "=" * 50]

        for r in self.records:
            lines.extend([
                f"\n步骤 {r.step}: {r.thought}",
                f"调用: {r.tool_name}",
                f"参数: {json.dumps(r.tool_input, ensure_ascii=False)[:200]}",
                f"结果: {r.tool_output[:200]}",
                f"耗时: {r.duration_ms:.0f}ms",
            ])

        lines.extend([
            f"\n{'='*50}",
            f"总计: {len(self.records)} 步工具调用"
        ])

        return "\n".join(lines)

    def to_dict(self) -> List[Dict]:
        """导出为字典（可用于序列化到JSON）"""
        return [
            {
                "step": r.step,
                "thought": r.thought,
                "tool": r.tool_name,
                "input": r.tool_input,
                "output_summary": r.tool_output[:100],
                "duration_ms": r.duration_ms,
                "timestamp": r.timestamp
            }
            for r in self.records
        ]

    def export_json(self, path: str = "agent_trajectory.json"):
        """导出决策日志"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"决策日志已导出到 {path}")

# 使用示例
def demo_decision_logging():
    logger = AgentDecisionLogger()

    # 模拟Agent的决策过程
    logger.record_call(thought="用户想知道北京的天气，我需要调用天气查询工具",
        tool_name="get_weather",
        tool_input={"city": "北京"},
        tool_output='{"temperature": 25, "condition": "晴", "humidity": "45%"}',
        duration_ms=320
    )

    logger.record_call(thought="用户还问明天是否需要带伞，我需要查询明天的天气预报",
        tool_name="get_forecast",
        tool_input={"city": "北京", "date": "明天"},
        tool_output='{"date": "明天", "condition": "多云", "rain_probability": "10%"}',
        duration_ms=280
    )

    # 展示决策轨迹
    print(logger.get_trajectory())

if __name__ == "__main__":
    demo_decision_logging()
```

### 32.2.4 置信度评估与不确定性量化

置信度评估（Confidence Estimation）让模型输出在回答的质量评估（Quality Estimation）分数。当模型对自己的回答"不确定"时，这个分数会很低，提示用户需要谨慎对待。

**置信度评估的三种方法**：

```python
"""
第32章 代码示例：置信度评估与不确定性量化
"""

from typing import List, Dict, Optional, Tuple
from statistics import mean, stdev
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

class ConfidenceEstimator:
    """
    置信度评估器

    支持三种评估方法：
    1. 直接法（Direct）：模型直接输出置信度
    2. 间接法（Sampling）：多次采样输出的一致性
    3. 混合法（Hybrid）：直接法 + 间接法的组合
    """

    def __init__(self, model: str | None = None):
        self.llm = ChatOpenAI(model=model or os.getenv("OPENAI_MODEL"), temperature=0)

        # 直接置信度评估提示词
        self.confidence_prompt = ChatPromptTemplate.from_messages([
            ("system", "回答用户问题后，请评估你的回答的确定性程度。"
                       "只输出0到100之间的数字，不要输出其他内容。\n"
                       "0 = 完全不确定（纯粹在猜测）\n"
                       "25 = 低确定性（部分信息可靠）\n"
                       "50 = 中等确定性（基本可靠但有不确定性）\n"
                       "75 = 高确定性（信息可靠）\n"
                       "100 = 完全确定（确切知道答案）"),
            ("human", "问题：{question}\n"
                      "你的回答：{answer}\n\n"
                      "确定性分数（0-100）：")
        ])

        self.confidence_chain = self.confidence_prompt | self.llm | StrOutputParser()

    async def direct_confidence(self, question: str, answer: str
    ) -> float:
        """
        方法1：直接法——让模型评估自己的置信度
        """
        result = await self.confidence_chain.ainvoke({
            "question": question,
            "answer": answer
        })

        try:
            score = float(result.strip())
            return max(0, min(100, score)) / 100.0
        except (ValueError, AttributeError):
            return 0.5

    async def sampling_confidence(self,
        question: str,
        n_samples: int = 5
    ) -> Dict:
        """
        方法2：间接法——多次采样，评估输出的一致性

        原理：如果模型对答案很确定，多次输出的内容应该高度一致；
        如果不确定，输出会多样化
        """
        # 用较高的temperature采样
        sampling_llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"),
            temperature=0.8,  # 高温度增加多样性
            max_tokens=200
        )

        prompt = ChatPromptTemplate.from_messages([
            ("human", "{question}")
        ])
        chain = prompt | sampling_llm | StrOutputParser()

        samples = []
        for i in range(n_samples):
            sample = await chain.ainvoke({"question": question})
            samples.append(sample)

        # 计算样本之间的语义相似度（简化版：基于关键词重叠）
        def keyword_overlap(text1: str, text2: str) -> float:
            words1 = set(text1.lower().split()[:50])
            words2 = set(text2.lower().split()[:50])
            if not words1 or not words2:
                return 0
            intersection = words1 & words2
            return len(intersection) / max(len(words1 | words2), 1)

        # 计算所有样本对的平均相似度
        similarities = []
        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                similarities.append(keyword_overlap(samples[i], samples[j]))

        avg_similarity = mean(similarities) if similarities else 0

        return {
            "confidence": avg_similarity,
            "samples": samples[:3],  # 只返回前3个样本
            "sample_count": n_samples,
            "pairwise_similarity": round(avg_similarity, 3),
            "consistency": "高" if avg_similarity > 0.6 else "中" if avg_similarity > 0.3 else "低"
        }

    async def hybrid_confidence(self, question: str, answer: str
    ) -> Dict:
        """
        方法3：混合法——结合直接法和间接法

        更准确的置信度评估
        """
        # 直接法
        direct = await self.direct_confidence(question, answer)

        # 简化间接法：只采样3次
        indirect = await self.sampling_confidence(question, n_samples=3)

        # 加权融合
        hybrid_score = 0.4 * direct + 0.6 * indirect["confidence"]

        return {
            "score": round(hybrid_score, 3),
            "direct_score": round(direct, 3),
            "indirect_score": round(indirect["confidence"], 3),
            "consistency": indirect["consistency"],
            "needs_human_review": hybrid_score < 0.4
        }

# 使用示例
async def demo_confidence():
    estimator = ConfidenceEstimator()

    test_cases = [
        ("简单事实", "中国首都是哪个城市？"),
        ("常见知识", "Python中的列表和元组有什么区别？"),
        ("争议/不确定", "5年后AI会取代多少工作岗位？"),
    ]

    for category, question in test_cases:
        print(f"\n{'='*60}")
        print(f"{category}: {question}")

        # 先生成一个回答
        llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
        answer = await llm.ainvoke([
            ("human", question)
        ])
        print(f"回答: {answer.content[:150]}...")

        # 评估置信度
        confidence = await estimator.hybrid_confidence(question, answer.content)
        print(f"\n置信度评估：")
        print(f"混合评分: {confidence['score']:.2%}")
        print(f"直接法: {confidence['direct_score']:.0%}")
        print(f"间接法: {confidence['indirect_score']:.0%}")
        print(f"一致性: {confidence['consistency']}")
        if confidence["needs_human_review"]:
            print(f"建议人工审核")

if __name__ == "__main__":
    import asyncio
    asyncio.run(demo_confidence())
```

### 32.2.5 注意力可视化与归因分析

注意力可视化（Attention Visualization）是深度可解释性技术，通过可视化解码器/编码器的注意力权重，展示模型在生成当前Token时"关注"了输入中的哪些部分。

**注意：** 注意力可视化需要访问模型内部的注意力权重。对于通过API调用的闭源模型（如主流闭源大模型），无法直接获取注意力权重。此技术主要适用于开源模型（如Llama、Qwen、ChatGLM）。

---

## 32.3 可解释性在LangChain/LangGraph中的实现

可解释性在框架中的落地，首先依赖一条完整的审计链路：从请求输入开始，经过回调事件记录、追踪链路组织、证据与状态快照，最终进入审计存储，供事后复核回放与合规报告导出。如图 32-2 所示，这条链路与第14章讲解的 Callbacks 机制、第26章讲解的状态流可视化能力直接对应。

```mermaid
flowchart LR
    R["请求输入"] --> CB["回调事件记录"]
    CB --> TR["追踪链路组织"]
    TR --> EV["证据与状态快照"]
    EV --> ST["审计存储"]
    ST --> RV["复核与回放"]
    ST --> RP["合规报告导出"]
```

<p align="center"><b>图 32-2 可解释性审计链路</b></p>

### 32.3.1 LangSmith追踪与可视化

LangSmith提供了最完善的LLM应用可观测性能力，包括：
- **输入/输出追踪**：记录每次LLM调用的完整输入输出
- **延迟分析**：展示调用链中每个环节的耗时
- **错误追踪**：记录调用失败的上下文
- **Token使用统计**：记录每次调用的Token消耗

**在LangChain中启动追踪**：

```python
"""
第32章 代码示例：LangSmith追踪配置
环境依赖：pip install langsmith
运行条件：设置 LANGCHAIN_API_KEY 和 LANGCHAIN_TRACING_V2=true
"""

import os

# 设置LangSmith追踪
# os.environ["LANGCHAIN_TRACING_V2"] = "true"
# os.environ["LANGCHAIN_API_KEY"] = "ls_..."
# os.environ["LANGCHAIN_PROJECT"] = "my_app_explainability"

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

def create_traced_chain():
    """创建带追踪的LCEL链"""
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个数据分析助手。"),
        ("human", "请分析以下数据：{data}")
    ])

    # LangSmith会自动追踪LCEL链的每次调用
    chain = prompt | llm

    return chain

# 每次调用chain时，LangSmith会自动记录：
# 1. 输入（data参数的值）
# 2. 输出（LLM的返回内容）
# 3. 延迟（从调用到返回的耗时）
# 4. Token消耗
# 5. 模型名称和版本
```

**LangSmith Dashboard提供的可解释性视角**：

```
LangSmith Trace View

Chain: analysis_chain
├── PromptTemplate
│   ├── Input: {"data": "当前季度营收45.6亿..."}
│   └── Output: Formatted Prompt (1250 tokens)
├── ChatOpenAI (配置模型)
│   ├── Input: Formatted Prompt (1250 tokens)
│   ├── Output: "当前季度营收呈现..." (320 tokens)
│   ├── Token Usage: {input: 1250, output: 320, total: 1570}
│   └── Latency: 1842ms
└── StrOutputParser
    └── Output: "当前季度营收呈现..."
```

### 32.3.2 LangGraph Studio状态流可视化

LangGraph Studio专门针对图结构工作流的可视化而设计。它能展示：
- **节点状态**：每个节点（Node）的当前状态和执行结果
- **边执行状态**：边（Edge）是否被执行、执行条件是否满足
- **完整路径**：从开始到结束的完整执行路径

```python
"""
第32章 代码示例：LangGraph Studio可视化配置
"""

from typing import TypedDict, List
from langgraph.graph import StateGraph, END

# 定义状态
class GraphState(TypedDict):
    question: str
    search_results: str
    analysis: str
    final_answer: str

# 定义节点
def search(state: GraphState) -> dict:
    """搜索节点"""
    # LangGraph Studio会自动捕获此节点的输入输出
    print(f"搜索：{state['question']}")
    return {"search_results": f"搜索结果：{state['question']}相关..."}

def analyze(state: GraphState) -> dict:
    """分析节点"""
    print(f"分析：{state['search_results'][:50]}...")
    return {"analysis": "分析结论：..."}

def generate(state: GraphState) -> dict:
    """生成节点"""
    print(f"生成回答：基于{state['analysis'][:50]}...")
    return {"final_answer": "最终回答：..."}

# 构建图
builder = StateGraph(GraphState)
builder.add_node("search", search)
builder.add_node("analyze", analyze)
builder.add_node("generate", generate)

builder.set_entry_point("search")
builder.add_edge("search", "analyze")
builder.add_edge("analyze", "generate")
builder.add_edge("generate", END)

graph = builder.compile()

# 在LangGraph Studio中运行此图时，可以可视化：
# 1. search→analyze→generate 的完整路径
# 2. 每个节点的输入输出
# 3. 每条边的执行状态
```

### 32.3.3 自定义解释器组件开发

除了使用现成的工具，还可以开发自定义的解释器组件，将可解释性能力封装为可复用的模块：

```python
"""
第32章 代码示例：自定义可解释性组件
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from langchain_core.callbacks import BaseCallbackHandler

class ExplainabilityCallback(BaseCallbackHandler):
    """
    可解释性回调处理器

    自动记录LLM调用的关键信息，生成可解释性报告
    """

    def __init__(self):
        self.calls: List[Dict] = []

    def on_llm_start(self, serialized: Dict, prompts: List[str], **kwargs
    ) -> None:
        """LLM调用开始时记录"""
        self._current_call = {
            "prompts": prompts,
            "start_time": __import__("time").time(),
        }

    def on_llm_end(self, response, **kwargs) -> None:
        """LLM调用结束时记录"""
        if hasattr(self, "_current_call"):
            self._current_call["response"] = response.generations[0][0].text
            self._current_call["duration"] = (__import__("time").time() - self._current_call["start_time"]
            )
            self._current_call["token_usage"] = response.llm_output or {}
            self.calls.append(self._current_call)

    def on_llm_error(self, error: Exception, **kwargs) -> None:
        """LLM出错时记录"""
        if hasattr(self, "_current_call"):
            self._current_call["error"] = str(error)
            self.calls.append(self._current_call)

    def get_report(self) -> str:
        """生成可解释性报告"""
        if not self.calls:
            return "无调用记录"

        report = [" LLM调用可解释性报告", "=" * 50]

        for i, call in enumerate(self.calls, 1):
            report.append(f"\n调用 #{i}:")
            report.append(f"输入: {call.get('prompts', [''])[0][:200]}...")

            if "error" in call:
                report.append(f"错误: {call['error']}")
            else:
                report.append(f"输出: {call.get('response', '')[:200]}...")
                report.append(f"  延迟: {call.get('duration', 0)*1000:.0f}ms")

                token_info = call.get("token_usage", {})
                if token_info:
                    report.append(f"Token: {token_info}")

        return "\n".join(report)

# 使用示例
async def demo_callback():
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate

    # 关联回调
    callback = ExplainabilityCallback()
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"),
        callbacks=[callback]
    )

    prompt = ChatPromptTemplate.from_messages([
        ("human", "用一句话解释什么是量子计算。")
    ])
    chain = prompt | llm

    await chain.ainvoke({})

    # 输出可解释性报告
    print(callback.get_report())

if __name__ == "__main__":
    import asyncio
    asyncio.run(demo_callback())
```

---

## 32.4 可解释性的工程实践

不同的行业对可解释性有不同的要求。本节介绍三个典型行业的实践方案。无论哪个行业，人类复核的介入点都应按风险等级设置：低风险直接返回，中风险附带不确定性标注，高风险必须转人工复核，复核通过后再返回用户；被驳回的结论回到生成环节修正。如图 32-3 所示。

![按风险等级设置的人类复核介入点](../assets/figures/fig-32-3.webp)

<p align="center"><b>图 32-3 按风险等级设置的人类复核介入点</b></p>

### 32.4.1 医疗场景的可解释性要求

医疗场景是最高风险的应用领域之一。FDA对医疗AI设备的要求包括：

**必须满足的条件**：
1. **临床证据**：模型输出必须基于经过验证的临床证据
2. **引用可追溯**：每条医疗建议必须标注来源文献
3. **局限性声明**：必须明确告知模型的局限性和适用范围
4. **人类介入**：关键决策必须有人类医生确认

**医疗场景的溯源实现**：

```python
"""
第32章 代码示例：医疗场景的可解释性实现
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

class MedicalAdvisor:
    """
    医疗咨询助手（带严格的可解释性要求）
    """

    def __init__(self):
        self.llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

        # 带循证医学要求的提示词
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "你是医疗知识助手。请注意以下规则：\n"
                       "1. **你的回答不构成医疗建议，仅供参考**\n"
                       "2. 每条医学信息必须标注来源（文献/指南/教材）\n"
                       "3. 如果信息不确定，明确说明局限性\n"
                       "4. 建议用户咨询专业医生\n"
                       "5. 不要绝对化的断言，使用'可能''通常''建议咨询'等措辞"),
            ("human", "患者症状：{symptoms}\n"
                      "问题：{question}\n\n"
                      "请按以下格式回答：\n"
                      "【分析】xxx\n"
                      "【可能的病因】xxx（来源：xxx）\n"
                      "【建议】xxx\n"
                      "【局限性】xxx\n"
                      "【何时就医】xxx")
        ])

    async def consult(self, symptoms: str, question: str) -> str:
        response = await (self.prompt | self.llm).ainvoke({
            "symptoms": symptoms,
            "question": question
        })
        return response.content
```

### 32.4.2 金融场景的决策透明化

金融监管机构（如SEC、中国证监会）要求投资建议必须"可追溯、可验证"。

**金融场景的透明化要求**：
1. **数据源标注**：每条分析结论必须标注使用的数据来源
2. **方法透明**：使用的分析方法和模型必须明确说明
3. **风险提示**：必须包含明确的风险提示和免责声明
4. **审计日志**：所有分析过程必须被完整记录

### 32.4.3 法律场景的推理可追溯

法律场景要求"推理链条完整且可被审查"——链上的每一个逻辑节点都要有法律依据支撑。

**法律AI的"三段论"可解释性**：

```
大前提（法律条款）：根据《合同法》第XX条，...
小前提（案件事实）：本案件中，甲方在合同签订前...
结论（法律建议）：因此，甲方有权主张...

【来源标注】
- 大前提来源：《中华人民共和国合同法》第XX条（扫描件第X页）
- 小前提来源：案件材料第X页
- 参考判例：（裁判年份）最高法民终XX号
```

---

## 32.5 本章小结

可解释性不是LLM应用的"锦上添花"，而是从"玩具"走向"生产系统"的必备能力。本章从黑盒问题的根源出发，系统介绍了五种可解释性技术，并给出了在LangChain/LangGraph框架中的具体实现方案。

**核心要点回顾**：

| 技术 | 解决的核心问题 | 实现方式 | 适用阶段 |
|------|---------------|---------|---------|
| **思维链展示** | 推理过程不可见 | 结构化CoT输出 | 开发期+运行期 |
| **检索结果溯源** | 信息来源不透明 | 文内引用标注+来源列表 | 运行期 |
| **工具调用透明化** | Agent决策不透明 | 决策日志+轨迹展示 | 测试期+运行期 |
| **置信度评估** | 输出可靠性不确定 | 直接法/间接法/混合法 | 运行期 |
| **注意力归因** | 模型"关注"了输入的哪些部分 | 注意力权重可视化 | 开发期（仅开源模型） |

---

## 32.6 常见误区与避坑指南

| 误区 | 正确做法 |
|------|----------|
| 可解释性就是输出"思维链"就够了 | 思维链只是最基础的可解释性；在高风险场景，还需要溯源+置信度+人类监督的完整体系 |
| 所有场景都需要同等程度的可解释性 | 根据风险等级分层实施：低风险场景用思维链即可，高风险场景需要溯源+置信度+人工审核 |
| 注意力可视化是最"硬核"的可解释性 | 注意力权重≠模型推理的解释，它只展示"注意力分配"，不代表"因果关系" |
| LangSmith只适合开发和调试 | LangSmith的追踪功能在生成环境同样重要——它提供了运行时可解释性的数据基础 |
| 置信度分数低的时候直接拒绝回答 | 置信度低时应该"告知用户不确定性"而不是"拒绝服务"；好的做法是"给出回答并标注置信度" |
| 加了引用标注就是"可解释" | 引用标注必须有来源支撑——如果模型"引用"了不存在的文档，反而加剧了信任问题 |
