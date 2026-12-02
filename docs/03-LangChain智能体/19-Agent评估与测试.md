# 第19章 Agent 评估与测试

![本章技术体系总览](../assets/figures/fig-19-1.webp)

<p align="center"><b>图 19-1 本章技术体系总览</b></p>

> **章节概述**：本章系统讲解智能体应用的评估（Evaluation）与测试（Testing）方法论。智能体作为大模型应用中最复杂的模块，其输出具有非确定性、多步骤性和路径依赖性，传统软件测试策略无法直接覆盖。本章从测试的核心挑战出发，逐层展开单元测试、集成测试、评估对象分层、评估数据集与评估器类型、自动化评估框架，以及回归测试与版本升级的关系，帮助读者建立一套可落地的智能体质量保障方案。
>
> **前置知识**：第16章智能体基础与决策循环（理解 ReAct 智能体的工作原理）、第17章智能体高级模式与工具使用（掌握工具调用与推理策略）、第14章 Callbacks 与 LangSmith（了解追踪与可观测性基础）
>
> **学习目标**：
> - 掌握智能体应用的测试金字塔体系，能够设计分层测试方案
> - 熟练使用模拟模型、模拟工具和 pytest 编写确定性单元测试
> - 理解评估对象分层：最终答案质量、工具调用正确性、推理轨迹、成本与延迟
> - 能够构建包含正常样本、边界样本、对抗样本的评估数据集，区分规则、模型评分、人工三类评估器
> - 掌握可运行的 pytest 评估脚本编写方法，理解指标阈值的制定原则与回归测试在版本升级中的作用

---

## 19.1 智能体测试的挑战

```mermaid
flowchart LR
    subgraph L["核心挑战"]
        P1["非确定性输出 采样策略 概率性"]
        P2["多步骤决策 多轮推理 决策链长"]
        P3["工具执行动态 API 返回变化"]
    end
    subgraph R["应对策略"]
        Q1["约束验证 替代精确匹配"]
        Q2["模拟模型 返回预定义固定响应"]
        Q3["多次采样 统计结果分布"]
        Q4["语义断言 相似度与关键信息"]
    end
```

<p align="center"><b>图 19-2 测试挑战与应对策略</b></p>

在第16-17章中，我们学习了智能体的架构设计与高级模式。一个典型的智能体系统包含大模型调用、工具函数执行、多轮推理循环和状态管理等多个环节，其行为远比传统确定性软件系统复杂。在推向生产环境之前，建立一套系统化的测试与评估方案至关重要。智能体测试面临若干根本性挑战，这些挑战源于大模型本身的特性以及智能体架构的复杂性。

### 19.1.1 非确定性输出的测试策略

**非确定性（Non-determinism）** 是智能体测试面临的首要挑战。传统软件系统遵循确定性逻辑——给定相同输入，总是产生相同输出，测试可以编写精确断言：`assert result == expected`。然而大模型的输出本质上是概率性的：即使输入完全相同，两次调用也可能返回措辞不同、结构不同甚至推理路径不同的结果。

这种非确定性来源于多个层面。

**模型层面**——大模型基于采样策略（Sampling Strategy）生成文本，`temperature` 参数控制输出随机程度。即使将 `temperature` 设为 0，某些模型在不同运行环境或批次中仍可能产生微小差异。

**智能体决策层面**——智能体在每一步都需要决策：调用哪个工具、传入什么参数、是否已经拥有足够信息给出最终回答。这些决策依赖模型推理能力，而推理结果本身不确定。同一个问题，智能体可能选择不同的工具调用顺序，走完全不同的推理路径，却都得到正确的最终结果。

**工具执行层面**——某些工具的输出本身就是动态的，例如搜索引擎返回结果可能随时间变化，API 调用可能因网络波动而超时或失败。

面对非确定性，测试策略需要从**精确匹配（Exact Matching）** 转向**约束验证（Constraint Validation）**：不要求输出与预期完全一致，而是验证输出是否满足一组必要的约束条件。

```python
# 约束验证的基本思路
# 不验证精确输出，而是验证输出的关键属性
def validate_agent_response(response: str) -> bool:
    """验证智能体响应是否满足约束条件，而非精确匹配。"""
    constraints = [
        len(response) > 50,                              # 长度约束：响应不能过于简短
        "关键词" in response,                            # 内容约束：必须包含关键信息
        not any(w in response for w in ["不知道"]),      # 负面约束：不应包含拒绝回答
    ]
    return all(constraints)
```

实践中处理非确定性的常用策略有四种。

**策略一：降低温度参数。** 测试环境中将模型的 `temperature` 设为 0 或接近 0，最大限度减少输出随机性。这是最简单直接的方法，适用于大多数功能验证场景。

**策略二：使用模拟替代真实模型。** 单元测试中使用 LangChain 提供的 `FakeListLLM` 或 `FakeChatModel` 等模拟模型，返回预定义的固定响应。这样既消除非确定性，又提高测试执行速度，19.2 节详细讲解。

**策略三：多次采样取统计。** 对同一输入运行多次（如 5-10 次），统计输出结果的分布。如果绝大多数运行都通过约束验证，则认为测试通过。这种方法更适合评估阶段，而非日常 CI/CD 流水线。

**策略四：基于语义的断言。** 使用自然语言处理技术（语义相似度、关键信息提取）验证输出的语义正确性，而非依赖字符串精确匹配。

*处理非确定性输出的四种策略：降低温度、模拟模型、多次采样、语义断言*

### 19.1.2 测试金字塔：单元 → 集成 → 端到端

借鉴软件工程中的经典**测试金字塔（Test Pyramid）** 理论，智能体应用的测试同样可以分为三个层次，每个层次覆盖不同的验证目标，具有不同的执行速度和粒度。

**第一层：单元测试（Unit Tests）。** 验证系统中最小的独立组件，包括工具函数逻辑正确性、提示词模板输出格式、输出解析器行为、状态更新函数正确性等。单元测试的关键特征是**完全隔离外部依赖**——不调用真实大模型 API，不执行真实网络请求，不使用真实数据库，所有外部交互通过模拟（Mock）或桩（Stub）替代。其优势是执行速度快（毫秒级）、结果确定、维护成本低，是日常开发中最频繁运行的测试层，也是 CI/CD 流水线的第一道质量关卡。

**第二层：集成测试（Integration Tests）。** 验证多个组件协同工作时的行为正确性。对智能体而言，集成测试关注完整推理循环——模型是否正确选择工具、传入正确参数、根据工具返回结果做出合理决策。集成测试可以使用模拟模型配合预定义工具响应，也可以使用真实模型（低温度参数）进行更贴近生产的验证。重点场景包括单步推理决策、多轮对话连续性、工具调用完整生命周期（选择 → 调用 → 结果回传 → 后续决策）以及异常处理。

**第三层：端到端测试（End-to-End Tests）。** 在尽可能接近生产环境的条件下验证智能体完整行为：使用真实模型、真实工具（或高保真模拟）、真实用户交互模式，关注最终交付给用户的整体体验——任务是否完成、回答质量如何、响应时间是否可接受。端到端测试执行成本高（消耗 API Token、耗时长）、结果不确定，数量应控制在合理范围内，聚焦核心业务场景和关键用户旅程（Critical User Journey）。

*单元测试（基础、快速、大量）→ 集成测试（中等、适量）→ 端到端测试（顶层、慢速、少量）*

三层测试比例并非固定不变，经验法则是：单元测试覆盖约 70% 的用例，集成测试约 20%，端到端测试约 10%。这种金字塔结构在测试覆盖率、执行速度和维护成本之间取得平衡。

| 维度 | 单元测试 | 集成测试 | 端到端测试 |
|------|---------|---------|-----------|
| 验证目标 | 单个组件的逻辑正确性 | 多组件协作的行为正确性 | 完整系统的用户体验 |
| 外部依赖 | 全部模拟（FakeListLLM、Mock 工具） | 部分模拟或全部使用真实服务 | 全部使用真实服务 |
| 执行速度 | 毫秒级 | 秒级 | 十秒至分钟级 |
| 结果确定性 | 完全确定 | 基本确定（低温度模型） | 不确定（需多次采样） |
| 测试数量 | 大量（数十到数百个） | 适量（数十个） | 少量（十余个核心场景） |
| 运行频率 | 每次代码提交 | 每日或每次合并 | 每周或每次发版 |
| 成本 | 极低 | 低到中等 | 较高（Token 消耗） |

---

## 19.2 智能体单元测试

```mermaid
flowchart TB
    subgraph E2E["端到端测试（顶层 少量 慢速）"]
        T1["真实模型与工具 核心用户旅程"]
    end
    subgraph INT["集成测试（中层 适量 秒级）"]
        T2["完整推理循环 多轮对话 异常处理"]
    end
    subgraph UNIT["单元测试（底层 大量 毫秒级）"]
        T3["工具函数 提示词模板 解析器 全部模拟"]
    end
    E2E --> INT --> UNIT
```

<p align="center"><b>图 19-3 Agent 测试金字塔</b></p>

单元测试是智能体质量保障的基础。本节讲解如何对核心组件进行独立、隔离的单元测试，重点使用 LangChain 提供的内置测试工具，遵循 pytest 测试框架的最佳实践，确保测试代码简洁、可读、可维护。

### 19.2.1 模拟 LLM 响应：FakeListLLM 与模拟工具

LangChain 提供了一系列**模拟模型（Fake Models）**，用于在不调用真实 API 的情况下测试智能体行为。这些模拟模型实现了与真实模型相同的接口（`BaseChatModel`），但返回预定义的固定响应。

**FakeListLLM** 是最基础的模拟模型，从预定义响应列表中按顺序返回响应，每次调用 `invoke()` 返回列表中的下一个响应。

```python
from langchain_core.language_models import FakeListLLM

# 预定义响应列表——模拟模型按顺序返回这些响应
responses = [
    "首先，让我搜索一下相关信息。",
    "根据搜索结果，Python 3.12 新增了多项性能优化。",
]

fake_llm = FakeListLLM(responses=responses)

# 第一次调用：返回第一个预定义响应
result_1 = fake_llm.invoke("Python 3.12 有什么新特性？")
print(result_1)  # 输出："首先，让我搜索一下相关信息。"

# 第二次调用：返回第二个预定义响应
result_2 = fake_llm.invoke("请详细说明")
print(result_2)  # 输出："根据搜索结果，Python 3.12 新增了多项性能优化。"
```

**FakeChatModel**（也称 `FakeListChatModel`）是面向聊天模型场景的模拟实现，返回 `AIMessage` 对象，更适合智能体测试场景：

```python
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

# FakeListChatModel 返回 AIMessage 对象
fake_chat = FakeListChatModel(
    responses=[
        AIMessage(content="我来帮你查询天气。"),
        AIMessage(content="根据查询结果，今天北京天气晴朗，气温 25 度。"),
    ]
)

messages = [HumanMessage(content="今天北京天气怎么样？")]
result = fake_chat.invoke(messages)
print(type(result).__name__)  # 输出：AIMessage
print(result.content)          # 输出："我来帮你查询天气。"
```

除模拟模型外，测试中还需要**模拟工具（Mock Tools）**。`@tool` 装饰器定义的工具函数可以通过多种方式替换为模拟实现，最直接的方式是定义同名工具函数，内部返回固定测试数据：

```python
from langchain_core.tools import tool

# 测试环境中的模拟工具——返回固定数据
@tool
def search_weather(city: str) -> str:
    """查询指定城市的天气信息。（测试模拟版）"""
    mock_data = {
        "北京": "晴朗，气温 25 度，湿度 40%",
        "上海": "多云，气温 28 度，湿度 65%",
        "深圳": "小雨，气温 30 度，湿度 80%",
    }
    return mock_data.get(city, f"未找到 {city} 的天气信息")
```

更灵活的方式是使用 `unittest.mock` 库动态替换工具实现：

```python
from unittest.mock import patch, MagicMock

# 使用 mock 动态替换工具函数的执行逻辑
mock_tool = MagicMock()
mock_tool.invoke.return_value = "晴朗，气温 25 度"

# 在测试中使用 mock 替代真实工具
result = mock_tool.invoke("北京")
assert result == "晴朗，气温 25 度"
```

### 19.2.2 工具调用的独立测试

工具函数是智能体系统中确定性最强的部分——工具本质上是 Python 函数，给定输入参数应当产生确定输出，因此最适合进行传统单元测试。工具测试的核心关注点包括三个方面：**参数验证**——是否正确处理合法参数和非法参数；**返回值格式**——返回值是否符合智能体期望的格式（通常是字符串或可序列化字典）；**异常处理**——遇到错误时是否优雅降级，而非抛出未捕获异常导致智能体崩溃。

```python
"""
代码示例：工具函数的独立单元测试
"""
import pytest
from langchain_core.tools import tool

# ──────────── 被测工具定义 ────────────

@tool
def calculate(expression: str) -> str:
    """计算数学表达式的结果。

    Args:
        expression: 数学表达式字符串，如 "2 + 3 * 4"

    Returns:
        计算结果的字符串表示
    """
    try:
        # 仅允许安全的数学运算
        allowed_chars = set("0123456789+-*/.() ")
        if not all(c in allowed_chars for c in expression):
            return "错误：表达式包含不允许的字符"
        result = eval(expression)  # 已做安全过滤
        return str(result)
    except ZeroDivisionError:
        return "错误：除数不能为零"
    except Exception as e:
        return f"错误：计算失败 - {str(e)}"

@tool
def format_report(data: dict) -> str:
    """将结构化数据格式化为可读的报告文本。

    Args:
        data: 包含 title 和 items 键的字典

    Returns:
        格式化后的报告字符串
    """
    if "title" not in data:
        return "错误：缺少 title 字段"
    title = data["title"]
    items = data.get("items", [])
    lines = [f"报告：{title}", "=" * 30]
    for i, item in enumerate(items, 1):
        lines.append(f"{i}. {item}")
    return "\n".join(lines)

# ──────────── 测试用例 ────────────

class TestCalculateTool:
    """calculate 工具的单元测试。"""

    def test_basic_addition(self):
        """验证基础加法运算。"""
        result = calculate.invoke("2 + 3")
        assert result == "5"

    def test_complex_expression(self):
        """验证复合运算表达式的优先级处理。"""
        result = calculate.invoke("2 + 3 * 4")
        assert result == "14"

    def test_division(self):
        """验证除法运算。"""
        result = calculate.invoke("10 / 3")
        assert "3.333" in result

    def test_division_by_zero(self):
        """验证除以零时的错误处理。"""
        result = calculate.invoke("5 / 0")
        assert "错误" in result
        assert "除数" in result

    def test_invalid_characters(self):
        """验证包含非法字符时的安全过滤。"""
        result = calculate.invoke("import os")
        assert "错误" in result
        assert "不允许" in result

    def test_empty_expression(self):
        """验证空表达式的处理。"""
        result = calculate.invoke("")
        assert "错误" in result

class TestFormatReportTool:
    """format_report 工具的单元测试。"""

    def test_complete_data(self):
        """验证完整数据的格式化输出。"""
        data = {
            "title": "季度销售报告",
            "items": ["Q1: 100万", "Q2: 120万", "Q3: 95万"],
        }
        result = format_report.invoke(data)
        assert "季度销售报告" in result
        assert "Q1: 100万" in result
        assert "Q2: 120万" in result

    def test_missing_title(self):
        """验证缺少标题字段时的错误处理。"""
        data = {"items": ["item1", "item2"]}
        result = format_report.invoke(data)
        assert "错误" in result

    def test_empty_items(self):
        """验证空列表时的格式化输出。"""
        data = {"title": "空报告", "items": []}
        result = format_report.invoke(data)
        assert "空报告" in result

    def test_no_items_key(self):
        """验证缺少 items 键时使用默认空列表。"""
        data = {"title": "简要报告"}
        result = format_report.invoke(data)
        assert "简要报告" in result
```

上述测试遵循 pytest 的类组织风格，每个测试方法验证工具的一个特定行为维度。测试命名采用 `test_<场景>` 规范格式，使测试结果一目了然。

### 19.2.3 提示词模板的回归测试

提示词模板（Prompt Template）是智能体系统中最常被修改的组件之一——开发者会不断调整措辞、结构和示例以优化行为。然而提示词修改可能引发**回归问题（Regression）**：改善了某一场景的表现，却意外破坏了另一场景的行为。

提示词模板回归测试的核心思路是：**将提示词模板视为一个函数，输入是模板变量，输出是渲染后的提示词文本，验证这个输入-输出关系在各种变量组合下都正确。**

```python
"""
代码示例：提示词模板的回归测试
"""
import pytest
from langchain_core.prompts import ChatPromptTemplate

# ──────────── 被测提示词模板定义 ────────────

agent_system_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的数据分析助手。你的职责是：
1. 分析用户提供的数据集
2. 使用工具执行必要的统计计算
3. 以清晰易懂的方式呈现分析结论

当前可用的数据集：{available_datasets}
分析精度要求：{precision_level}"""),
    ("human", "{user_query}"),
])

class TestAgentSystemPrompt:
    """智能体系统提示词模板的回归测试。"""

    def test_basic_rendering(self):
        """验证基础渲染——所有变量正确替换。"""
        rendered = agent_system_prompt.invoke({
            "available_datasets": "sales_q3, inventory_q3",
            "precision_level": "小数点后 2 位",
            "user_query": "分析第三季度销售趋势",
        })

        messages = rendered.to_messages()
        assert len(messages) == 2
        assert messages[0].type == "system"
        assert messages[1].type == "human"

        system_content = messages[0].content
        assert "sales_q3, inventory_q3" in system_content
        assert "小数点后 2 位" in system_content
        assert "分析第三季度销售趋势" in messages[1].content

    def test_system_message_contains_role_definition(self):
        """验证系统消息包含完整的角色定义。"""
        rendered = agent_system_prompt.invoke({
            "available_datasets": "test_data",
            "precision_level": "整数",
            "user_query": "测试查询",
        })
        system_content = rendered.to_messages()[0].content
        assert "数据分析助手" in system_content
        assert "分析" in system_content
        assert "工具" in system_content
        assert "统计计算" in system_content

    def test_special_characters_in_variables(self):
        """验证变量值包含特殊字符时的渲染处理。"""
        rendered = agent_system_prompt.invoke({
            "available_datasets": 'data<>set & "special"',
            "precision_level": "1e-5",
            "user_query": "查询包含 < > & 符号",
        })
        messages = rendered.to_messages()
        # 特殊字符应当被原样保留，不被转义或丢失
        assert 'data<>set & "special"' in messages[0].content
        assert "< > & 符号" in messages[1].content

    def test_empty_variable_values(self):
        """验证空字符串变量的渲染行为。"""
        rendered = agent_system_prompt.invoke({
            "available_datasets": "",
            "precision_level": "",
            "user_query": "",
        })
        messages = rendered.to_messages()
        # 即使变量为空，模板结构仍然完整
        assert len(messages) == 2
        assert "当前可用的数据集：" in messages[0].content

    def test_long_variable_values(self):
        """验证超长变量值的渲染处理。"""
        long_datasets = ", ".join([f"dataset_{i}" for i in range(100)])
        rendered = agent_system_prompt.invoke({
            "available_datasets": long_datasets,
            "precision_level": "标准",
            "user_query": "分析所有数据集",
        })
        messages = rendered.to_messages()
        # 超长变量值应当被完整渲染，不被截断
        assert "dataset_99" in messages[0].content

    def test_output_format_stability(self):
        """验证渲染输出的消息格式稳定——确保消息数量和类型不变。"""
        rendered = agent_system_prompt.invoke({
            "available_datasets": "data1",
            "precision_level": "high",
            "user_query": "test",
        })
        messages = rendered.to_messages()
        assert len(messages) == 2
        assert messages[0].type == "system"
        assert messages[1].type == "human"
```

提示词模板回归测试看似简单，但其价值在团队协作中尤为突出：当多位开发者同时维护同一个智能体的提示词时，回归测试能够在每次修改后自动验证是否引入了格式错误或内容丢失。

---

```mermaid
flowchart LR
    subgraph D1["端到端流程测试"]
        A1["用户输入到最终输出"]
        A2["完整推理链路验证"]
    end
    subgraph D2["多轮对话测试"]
        B1["上下文保持"]
        B2["连贯决策验证"]
    end
    subgraph D3["异常场景测试"]
        C1["故障注入"]
        C2["鲁棒性验证"]
    end
```

<p align="center"><b>图 19-4 集成测试三维度</b></p>

*端到端流程、多轮对话、异常场景三维度完整验证智能体推理能力*

---

## 19.3 智能体集成测试

集成测试关注多个组件协同工作时的行为正确性。与单元测试的完全隔离不同，集成测试需要验证智能体在完整推理循环中能否做出正确决策——包括模型选择工具、传入参数、处理工具返回结果、决定是否需要进一步操作等环节。

### 19.3.1 端到端流程测试

智能体端到端流程测试验证从用户输入到最终输出的完整链路。在集成测试层面，使用模拟模型或低温度真实模型驱动推理循环，同时使用模拟工具或真实工具执行外部操作。

下面是一个完整可运行的测试示例，使用 `FakeListChatModel` 配合模拟工具，验证智能体的完整推理流程：

```python
"""
代码19-1：使用 FakeListChatModel 的智能体集成测试
=============================================
环境依赖：
  pip install -r requirements.txt（LangChain 1.x / LangGraph 1.x，版本口径见 0.5 节）

运行前置：
  - 无需配置 API 密钥（全部使用模拟组件）
  - 运行方式：pytest test_agent_unit.py -v
"""
import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool

# ═══════════════════════════════════════════════════
# 第一部分：定义被测组件
# ═══════════════════════════════════════════════════

@tool
def search_knowledge_base(query: str) -> str:
    """在知识库中搜索与查询相关的信息。

    Args:
        query: 搜索关键词

    Returns:
        搜索结果摘要
    """
    # 测试环境中使用模拟数据
    mock_results = {
        "退货政策": "公司支持 7 天无理由退货，电子产品支持 15 天质量问题换货。"
                    "退货需保持商品原包装完整，附带购买凭证。",
        "配送时间": "标准配送时间为 3-5 个工作日，偏远地区可能需要 7-10 个工作日。"
                    "加急配送可选次日达服务，额外收费 15 元。",
        "会员权益": "银卡会员享受 9.5 折优惠，金卡会员享受 9 折优惠及免费配送，"
                    "钻石会员享受 8.5 折优惠、免费配送及专属客服通道。",
    }
    for key, value in mock_results.items():
        if key in query:
            return value
    return f"未找到与「{query}」相关的信息，建议联系人工客服。"

@tool
def create_ticket(category: str, description: str) -> str:
    """创建客服工单。

    Args:
        category: 工单类别，如"退货"、"配送"、"投诉"
        description: 工单描述

    Returns:
        工单创建确认信息
    """
    # 测试环境中返回模拟工单号
    ticket_id = "TK-0042"
    return f"工单创建成功。工单号：{ticket_id}，类别：{category}，描述：{description}。预计 24 小时内处理。"

# ═══════════════════════════════════════════════════
# 第二部分：模拟智能体推理循环的核心逻辑
# ═══════════════════════════════════════════════════

def simulate_agent_step(llm, messages, tools_dict):
    """模拟智能体的单步推理过程。

    接收当前消息历史和模型，调用模型获取下一步行动。
    如果模型请求调用工具，则执行工具并将结果追加到消息历史中。

    Args:
        llm: 聊天模型实例（真实或模拟）
        messages: 当前消息历史列表
        tools_dict: 工具名称到工具函数的映射字典

    Returns:
        更新后的消息历史列表
    """
    # 调用模型获取响应
    response = llm.invoke(messages)
    messages = messages + [response]

    # 检查模型是否请求了工具调用
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            # 执行工具
            if tool_name in tools_dict:
                tool_result = tools_dict[tool_name].invoke(tool_args)
            else:
                tool_result = f"错误：未知工具 '{tool_name}'"

            # 将工具结果追加到消息历史
            messages = messages + [
                ToolMessage(content=tool_result, tool_call_id=tool_call_id)
            ]

    return messages

# ═══════════════════════════════════════════════════
# 第三部分：pytest 测试固件与测试用例
# ═══════════════════════════════════════════════════

@pytest.fixture
def tools_dict():
    """提供测试用工具字典的 pytest fixture。"""
    return {
        "search_knowledge_base": search_knowledge_base,
        "create_ticket": create_ticket,
    }

@pytest.fixture
def fake_llm_with_tool_calls():
    """提供预定义工具调用序列的模拟聊天模型。

    模拟智能体两步推理：
    1. 第一步决定调用 search_knowledge_base 工具
    2. 第二步根据搜索结果生成最终回答
    """
    return FakeListChatModel(
        responses=[
            # 第一步响应：请求调用搜索工具
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge_base",
                        "args": {"query": "退货政策"},
                        "id": "call_001",
                    }
                ],
            ),
            # 第二步响应：基于工具返回结果生成最终回答
            AIMessage(
                content="根据查询结果，公司支持 7 天无理由退货政策，"
                        "电子产品支持 15 天质量问题换货。请确保商品原包装"
                        "完整并附带购买凭证。"
            ),
        ]
    )

class TestAgentSingleTurn:
    """智能体单轮对话的集成测试。"""

    def test_tool_selection_correct(self, fake_llm_with_tool_calls, tools_dict):
        """验证智能体是否正确选择了搜索工具。"""
        messages = [
            SystemMessage(content="你是客服助手，根据用户问题查询知识库回答。"),
            HumanMessage(content="请问你们的退货政策是什么？"),
        ]

        # 执行第一步：智能体应决定调用工具
        messages = simulate_agent_step(
            fake_llm_with_tool_calls, messages, tools_dict
        )

        ai_messages = [m for m in messages if isinstance(m, AIMessage)]
        assert len(ai_messages) >= 1
        first_ai = ai_messages[0]
        assert first_ai.tool_calls is not None
        assert len(first_ai.tool_calls) == 1
        assert first_ai.tool_calls[0]["name"] == "search_knowledge_base"
        assert first_ai.tool_calls[0]["args"]["query"] == "退货政策"

    def test_tool_result_injected(self, fake_llm_with_tool_calls, tools_dict):
        """验证工具执行结果是否正确注入到消息历史中。"""
        messages = [
            SystemMessage(content="你是客服助手。"),
            HumanMessage(content="请问你们的退货政策是什么？"),
        ]

        messages = simulate_agent_step(
            fake_llm_with_tool_calls, messages, tools_dict
        )

        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 1
        assert "7 天无理由退货" in tool_messages[0].content
        assert tool_messages[0].tool_call_id == "call_001"

    def test_final_answer_after_tool(self, fake_llm_with_tool_calls, tools_dict):
        """验证智能体在获取工具结果后能否生成最终回答。"""
        messages = [
            SystemMessage(content="你是客服助手。"),
            HumanMessage(content="请问你们的退货政策是什么？"),
        ]

        messages = simulate_agent_step(
            fake_llm_with_tool_calls, messages, tools_dict
        )
        messages = simulate_agent_step(
            fake_llm_with_tool_calls, messages, tools_dict
        )

        final_ai = messages[-1]
        assert isinstance(final_ai, AIMessage)
        assert "7 天无理由退货" in final_ai.content
        assert "15 天" in final_ai.content

    def test_message_history_integrity(
        self, fake_llm_with_tool_calls, tools_dict
    ):
        """验证完整推理过程后消息历史的完整性与顺序。"""
        messages = [
            SystemMessage(content="你是客服助手。"),
            HumanMessage(content="请问你们的退货政策是什么？"),
        ]

        messages = simulate_agent_step(
            fake_llm_with_tool_calls, messages, tools_dict
        )
        messages = simulate_agent_step(
            fake_llm_with_tool_calls, messages, tools_dict
        )

        # 消息历史顺序：SystemMessage → HumanMessage → AIMessage(工具调用)
        # → ToolMessage → AIMessage(最终回答)
        assert len(messages) == 5
        assert isinstance(messages[0], SystemMessage)
        assert isinstance(messages[1], HumanMessage)
        assert isinstance(messages[2], AIMessage)
        assert messages[2].tool_calls is not None
        assert isinstance(messages[3], ToolMessage)
        assert isinstance(messages[4], AIMessage)
        assert messages[4].tool_calls is None or len(messages[4].tool_calls) == 0

class TestAgentToolBehavior:
    """智能体工具行为的独立验证。"""

    def test_search_returns_relevant_result(self, tools_dict):
        """验证搜索工具对已知主题返回相关结果。"""
        result = tools_dict["search_knowledge_base"].invoke(
            {"query": "退货政策"}
        )
        assert "7 天" in result
        assert "退货" in result

    def test_search_handles_unknown_query(self, tools_dict):
        """验证搜索工具对未知主题的降级处理。"""
        result = tools_dict["search_knowledge_base"].invoke(
            {"query": "火星移民计划"}
        )
        assert "未找到" in result
        assert "人工客服" in result

    def test_create_ticket_format(self, tools_dict):
        """验证工单创建工具的返回格式。"""
        result = tools_dict["create_ticket"].invoke({
            "category": "退货",
            "description": "商品破损需要退货",
        })
        assert "工单创建成功" in result
        assert "TK-" in result
        assert "退货" in result
```

上述方案的关键设计决策包括：使用 `FakeListChatModel` 消除模型非确定性；预定义包含工具调用（`tool_calls`）的响应序列模拟完整推理链路；使用 pytest fixture 组织测试依赖；每个测试方法聚焦验证智能体行为的一个具体方面。

### 19.3.2 多轮对话测试

智能体在实际应用中通常需要与用户进行多轮对话，逐步澄清需求、积累信息、最终完成任务。多轮对话测试验证智能体在对话过程中的**上下文保持能力（Context Retention）**、**状态追踪能力（State Tracking）** 和**连贯决策能力（Coherent Decision-making）**。

多轮对话测试的核心挑战在于：需要模拟一个完整的对话序列，每一轮输入依赖上一轮输出，断言需要覆盖对话的多个转折点。

```python
"""
代码示例：智能体多轮对话测试
"""
import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

@pytest.fixture
def multi_turn_llm():
    """模拟多轮对话场景的模型响应序列。

    场景：用户先问配送时间，再问会员权益，模型分别调用工具回答。
    """
    return FakeListChatModel(
        responses=[
            # 第一轮：用户问配送时间 → 智能体调用工具
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_knowledge_base",
                    "args": {"query": "配送时间"},
                    "id": "call_t1",
                }],
            ),
            # 第一轮续：工具返回后 → 智能体生成回答
            AIMessage(
                content="标准配送时间为 3-5 个工作日，偏远地区 7-10 个工作日。"
                        "如需加急配送可选次日达服务。"
            ),
            # 第二轮：用户追问会员权益 → 智能体调用工具
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_knowledge_base",
                    "args": {"query": "会员权益"},
                    "id": "call_t2",
                }],
            ),
            # 第二轮续：工具返回后 → 智能体结合上下文回答
            AIMessage(
                content="会员权益方面，金卡会员享受免费配送和 9 折优惠。"
                        "结合您刚才问的配送时间，如果您是金卡会员，"
                        "标准配送将免费且时间不变。"
            ),
        ]
    )

class TestMultiTurnConversation:
    """智能体多轮对话的集成测试。"""

    def test_two_turn_conversation_flow(self, multi_turn_llm, tools_dict):
        """验证两轮对话的完整流程。"""
        messages = [
            SystemMessage(content="你是客服助手，回答用户问题。"),
        ]

        # ── 第一轮对话 ──
        messages.append(HumanMessage(content="配送大概需要多久？"))

        messages = simulate_agent_step(multi_turn_llm, messages, tools_dict)
        tool_msgs_r1 = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs_r1) == 1
        assert "3-5 个工作日" in tool_msgs_r1[0].content

        messages = simulate_agent_step(multi_turn_llm, messages, tools_dict)
        assert "3-5 个工作日" in messages[-1].content

        # ── 第二轮对话 ──
        messages.append(HumanMessage(content="那会员有什么特殊权益？"))

        messages = simulate_agent_step(multi_turn_llm, messages, tools_dict)
        tool_msgs_r2 = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs_r2) == 2  # 累计 2 条 ToolMessage
        assert "会员" in tool_msgs_r2[1].content

        messages = simulate_agent_step(multi_turn_llm, messages, tools_dict)
        final_response = messages[-1].content
        assert "会员" in final_response
        assert "配送" in final_response  # 验证上下文关联性

    def test_message_history_grows_correctly(
        self, multi_turn_llm, tools_dict
    ):
        """验证多轮对话中消息历史的增长是否符合预期。"""
        messages = [
            SystemMessage(content="你是客服助手。"),
            HumanMessage(content="配送时间？"),
        ]
        initial_count = len(messages)  # 2 条

        # 第一轮完整交互：+1(AI 工具调用) +1(ToolMessage) +1(AI 回答) = +3
        messages = simulate_agent_step(multi_turn_llm, messages, tools_dict)
        messages = simulate_agent_step(multi_turn_llm, messages, tools_dict)
        assert len(messages) == initial_count + 3  # 5 条

        # 第二轮开始：用户追加新消息
        messages.append(HumanMessage(content="会员权益？"))
        assert len(messages) == 6

        # 第二轮完整交互：+3
        messages = simulate_agent_step(multi_turn_llm, messages, tools_dict)
        messages = simulate_agent_step(multi_turn_llm, messages, tools_dict)
        assert len(messages) == 9  # 总计 9 条消息
```

多轮对话测试的关键验证维度包括：每轮对话后消息历史的长度和结构是否正确、后续轮次能否正确引用之前的对话内容、工具调用参数是否基于累积上下文信息。

### 19.3.3 异常场景测试

生产环境中的智能体不可避免会遇到各种异常：工具执行失败、模型 API 超时、工具返回格式异常、模型生成不符合预期的输出等。异常场景测试（也称**混沌测试 / 故障注入测试**）验证智能体在这些异常条件下的鲁棒性和恢复能力。

```python
"""
代码示例：智能体异常场景测试
"""
import pytest
from unittest.mock import MagicMock
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool

# ──────────── 异常场景的工具定义 ────────────

@tool
def unreliable_tool(query: str) -> str:
    """一个可能失败的工具（模拟网络 API 不稳定）。"""
    import random
    if random.random() < 0.5:  # 50% 概率失败
        raise ConnectionError("网络连接超时，请稍后重试")
    return f"查询结果：{query}"

@tool
def slow_tool(query: str) -> str:
    """一个响应缓慢的工具（模拟慢速 API）。"""
    import time
    time.sleep(30)  # 模拟 30 秒延迟
    return f"慢速查询完成：{query}"

@tool
def malformed_tool(query: str) -> str:
    """一个返回异常格式数据的工具。"""
    # 返回超长字符串、特殊字符、空值等异常格式
    return "x" * 10000 + "\n\n\n\x00\x01" + "正常数据"

# ──────────── 异常场景测试 ────────────

class TestAgentExceptionHandling:
    """智能体异常场景的鲁棒性测试。"""

    def test_tool_raises_exception(self):
        """验证工具抛出异常时智能体的行为。"""
        messages = [
            SystemMessage(content="你是客服助手。"),
            HumanMessage(content="帮我测试一下网络。"),
        ]

        tool_result = None
        try:
            tool_result = unreliable_tool.invoke({"query": "test"})
        except ConnectionError as e:
            tool_result = f"工具执行失败：{str(e)}"

        # 验证异常被捕获并转化为友好的错误消息
        assert "工具执行失败" in tool_result or "查询结果" in tool_result

    def test_tool_returns_malformed_data(self):
        """验证工具返回异常格式数据时的处理。"""
        result = malformed_tool.invoke({"query": "test"})

        # 验证智能体侧需要对工具输出进行清洗
        # 1. 截断超长输出
        max_length = 2000
        truncated = result[:max_length] if len(result) > max_length else result
        assert len(truncated) <= max_length

        # 2. 移除控制字符
        import re
        cleaned = re.sub(r'[\x00-\x1f]', '', truncated)
        assert "\x00" not in cleaned
        assert "\x01" not in cleaned

    def test_agent_handles_unknown_tool(self):
        """验证智能体请求调用不存在的工具时的降级处理。"""
        tools_dict = {"search_knowledge_base": search_knowledge_base}

        llm = FakeListChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "nonexistent_tool",
                        "args": {"query": "test"},
                        "id": "call_err",
                    }],
                ),
            ]
        )

        messages = [
            SystemMessage(content="你是客服助手。"),
            HumanMessage(content="测试未知工具"),
        ]

        messages = simulate_agent_step(llm, messages, tools_dict)

        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 1
        assert "错误" in tool_messages[0].content or "未知" in tool_messages[0].content

    def test_model_returns_empty_response(self):
        """验证模型返回空响应时的处理。"""
        llm = FakeListChatModel(responses=[AIMessage(content="")])

        messages = [
            SystemMessage(content="你是客服助手。"),
            HumanMessage(content="你好"),
        ]

        messages = simulate_agent_step(llm, messages, {})
        final = messages[-1]

        # 空响应不应导致系统崩溃
        assert isinstance(final, AIMessage)
        assert len(final.content.strip()) == 0

    def test_model_generates_malformed_tool_call(self):
        """验证模型生成格式错误的工具调用参数时的处理。"""
        llm = FakeListChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "search_knowledge_base",
                        "args": {},  # 缺少必需参数 query
                        "id": "call_bad",
                    }],
                ),
            ]
        )

        messages = [
            SystemMessage(content="你是客服助手。"),
            HumanMessage(content="搜索"),
        ]

        # 工具调用缺少参数时的行为
        try:
            simulate_agent_step(llm, messages, {
                "search_knowledge_base": search_knowledge_base
            })
        except TypeError:
            # 预期可能抛出参数缺失错误——这是需要处理的异常情况
            pass

        # 关键断言：系统不应静默吞掉错误，应当在消息历史中留下错误记录或抛出明确异常

    def test_consecutive_tool_failures(self):
        """验证连续多次工具调用失败时智能体的恢复能力。"""
        failing_tool = MagicMock()
        failing_tool.invoke.side_effect = RuntimeError("服务不可用")

        tools_dict = {"failing_tool": failing_tool}

        for attempt in range(3):
            try:
                failing_tool.invoke({"query": f"attempt_{attempt}"})
            except RuntimeError:
                continue  # 模拟智能体的重试逻辑

        # 验证重试次数
        assert failing_tool.invoke.call_count == 3
```

异常场景测试的核心价值在于：在受控测试环境中主动暴露薄弱环节，而不是等到生产环境出问题后再被动修复。上述测试覆盖了工具异常、模型异常和参数异常三类最常见的故障模式。

---

## 19.4 评估对象分层与指标体系

```mermaid
flowchart TB
    subgraph M1["任务完成率"]
        A1["完全完成 部分完成 未完成"]
        A2["按权重加权计算"]
    end
    subgraph M2["工具使用准确性"]
        B1["工具选择准确性"]
        B2["参数传递准确性"]
    end
    subgraph M3["推理路径合理性"]
        C1["逻辑连贯 无冗余步骤"]
        C2["无逻辑跳跃 终止合理"]
    end
    subgraph M4["成本效率"]
        D1["Token 消耗 工具调用次数"]
        D2["总耗时 单任务成本"]
    end
```

<p align="center"><b>图 19-5 Agent 评估指标体系</b></p>

与测试关注"对错"不同，**评估（Evaluation）** 关注"好坏"——智能体可能完成了任务（测试通过），但完成方式可能不够高效、推理路径不够合理、消耗资源过多。建立多维度的评估指标体系，是持续优化智能体行为的基础。

### 19.4.1 评估对象分层

设计评估方案之前，先要明确"评估什么"。如图 19-6 所示，智能体系统的行为可以拆成四个层次，每层都有独立的评估对象和判定方式，混在一起评估会导致问题无法定位。

```mermaid
flowchart TD
    L1["最终答案质量"] --> L2["工具调用正确性"]
    L2 --> L3["推理轨迹合理性"]
    L3 --> L4["成本与延迟"]
    L1D["答案准确性、完整性、相关性"]
    L2D["工具选择、参数传递、冗余调用"]
    L3D["步骤必要、顺序合理、信息利用充分"]
    L4D["Token 消耗、工具次数、端到端耗时"]
    L1 --> L1D
    L2 --> L2D
    L3 --> L3D
    L4 --> L4D
```

<p align="center"><b>图 19-6 评估对象分层</b></p>

- **最终答案质量**：面向用户的交付结果是否准确、完整、相关，是最外层、最容易被用户直接感知的一层；
- **工具调用正确性**：中间决策是否选对工具、传对参数、有没有多余调用，决定答案是"巧劲"得来还是"蛮力"堆出来的；
- **推理轨迹合理性**：从问题到答案的完整思考-行动序列是否连贯、必要、无冗余，能发现"结果对但过程有问题"的隐患；
- **成本与延迟**：完成任务消耗的 Token、工具次数和端到端耗时，决定方案在生产环境是否可持续。

四层之间是递进关系：答案质量不合格先看工具调用，工具调用没问题再查推理轨迹，最后对照成本指标判断是否值得保留当前路径。

### 19.4.2 任务完成率

**任务完成率（Task Completion Rate）** 是最基础、最核心的指标，回答：智能体是否成功完成了用户赋予的任务？完成状态通常分三种。

**完全完成（Fully Completed）**——输出完全满足预期目标。例如用户问"北京今天天气如何"，智能体调用天气工具并返回准确天气信息。

**部分完成（Partially Completed）**——完成部分目标但遗漏某些要求。例如用户要求"比较三款手机的参数和价格"，智能体只给了参数对比，遗漏价格。

**未完成（Not Completed）**——未能完成核心目标。例如用户要求"帮我预订明天下午的会议室"，智能体只查询了可用性，未执行预订。

任务完成率的判定通常不能仅靠字符串匹配，需要结合参考答案做语义层面的比较，19.6 节讲解基于 LLM-as-Judge 的自动评估方法。

任务完成率的计算方式为：

```
任务完成率 = (完全完成数 × 1.0 + 部分完成数 × 0.5) / 总任务数 × 100%
```

对于严格场景，部分完成的权重可以调低（如 0.3）甚至不计入完成率。

### 19.4.3 工具使用准确性

**工具使用准确性（Tool Usage Accuracy）** 评估工具调用过程中的决策质量，包含两个子维度。

**工具选择准确性（Tool Selection Accuracy）**——是否选择了最合适的工具。例如面对"今天适合户外运动吗"这个问题，应当调用天气查询工具而非股票查询工具。计算方式为：正确选择的工具调用次数 / 总工具调用次数。

**参数传递准确性（Parameter Passing Accuracy）**——是否向工具传入正确参数。例如用户问"上海的天气"，传入 `city="上海"` 而非 `city="北京"`。参数准确性需要将实际参数与预期参数对比。

```python
def evaluate_tool_accuracy(agent_trace: list, expected_calls: list) -> dict:
    """评估智能体工具使用的准确性。

    Args:
        agent_trace: 实际工具调用记录，每条含 {"tool_name": str, "args": dict}
        expected_calls: 预期工具调用列表，结构同上

    Returns:
        包含各项准确性指标的评估报告字典
    """
    if not expected_calls:
        return {
            "tool_selection_accuracy": 1.0 if not agent_trace else 0.0,
            "parameter_accuracy": 1.0 if not agent_trace else 0.0,
            "unnecessary_calls": len(agent_trace),
            "total_expected": 0,
        }

    actual_names = [call["tool_name"] for call in agent_trace]
    expected_names = [call["tool_name"] for call in expected_calls]

    correct_selections = sum(1 for name in actual_names if name in expected_names)
    selection_accuracy = correct_selections / max(len(actual_names), 1)

    total_params = 0
    correct_params = 0
    for expected in expected_calls:
        for actual in agent_trace:
            if actual["tool_name"] == expected["tool_name"]:
                for key, expected_val in expected["args"].items():
                    total_params += 1
                    actual_val = actual["args"].get(key)
                    if str(actual_val).strip() == str(expected_val).strip():
                        correct_params += 1
                break

    param_accuracy = correct_params / max(total_params, 1)
    unnecessary = max(0, len(agent_trace) - len(expected_calls))

    return {
        "tool_selection_accuracy": round(selection_accuracy, 3),
        "parameter_accuracy": round(param_accuracy, 3),
        "unnecessary_calls": unnecessary,
        "total_actual": len(agent_trace),
        "total_expected": len(expected_calls),
    }
```

工具使用准确性能够揭示决策质量问题：如果任务完成率很高，但工具使用准确性很低（经常调用不必要的工具或传入错误参数），说明智能体可能靠"蛮力"而非"巧劲"完成任务，这在高成本生产环境中不可持续。

### 19.4.4 推理路径合理性

**推理路径合理性（Reasoning Path Quality）** 评估决策过程是否合理、高效。合理的推理路径应当满足以下特征。

**逻辑连贯性（Logical Coherence）**——每一步决策都有明确目的，前后步骤存在合理逻辑关系。例如先查询天气，再根据天气建议着装，路径连贯。

**无冗余步骤（No Redundancy）**——不存在重复调用相同工具获取相同信息，也不存在调用工具获取了信息却从未使用的情况。

**无逻辑跳跃（No Logical Leaps）**——每一步推理都有充分信息支撑，不存在基于猜测或幻觉的决策。

**终止合理性（Termination Appropriateness）**——获取足够信息后及时终止并给出回答，既不过早终止（信息不足），也不过晚终止（过度搜索）。

推理路径合理性通常需要人工标注或 LLM-as-Judge 方法评估，19.6.3 节讲解轨迹评估（Trajectory Evaluation）。

### 19.4.5 成本效率评估

**成本效率（Cost Efficiency）** 是生产环境评估的关键维度，直接影响商业可行性，包含四个核心指标。

**Token 消耗（Token Consumption）**——完成一次任务消耗的总 Token，包括输入 Token（系统提示、用户问题、对话历史、工具调用结果）和输出 Token（推理文本、工具调用指令）。Token 通常是最大成本项。

**工具调用次数（Tool Call Count）**——完成任务调用的工具总次数。每次工具调用可能带来额外 API 费用或计算资源消耗。

**总耗时（Total Latency）**——从用户发出请求到返回最终结果的端到端耗时，包括模型推理、工具执行和网络传输时间。

**单任务成本（Cost Per Task）**——综合 Token 消耗和工具调用费用计算的单任务平均成本。

```python
import time
from dataclasses import dataclass, field

@dataclass
class AgentRunMetrics:
    """智能体单次运行的成本效率指标。"""
    input_tokens: int = 0          # 输入 Token 数
    output_tokens: int = 0         # 输出 Token 数
    tool_call_count: int = 0       # 工具调用次数
    total_latency_ms: float = 0.0  # 总耗时（毫秒）
    start_time: float = field(default_factory=time.time)

    @property
    def total_tokens(self) -> int:
        """总 Token 消耗。"""
        return self.input_tokens + self.output_tokens

    def estimate_cost(self, input_price: float = 0.000005,
                      output_price: float = 0.000015) -> float:
        """估算本次运行的 Token 成本。

        单价参数应按所用模型的官方定价页填写，这里给出常见量级的默认值，
        仅用于估算，不作为任何具体模型的报价。
        """
        return (self.input_tokens * input_price +
                self.output_tokens * output_price)

    def to_report(self) -> str:
        """生成可读的成本效率报告。"""
        return (
            f"智能体运行成本报告\n"
            f"{'=' * 30}\n"
            f"输入 Token：{self.input_tokens:,}\n"
            f"输出 Token：{self.output_tokens:,}\n"
            f"总 Token：  {self.total_tokens:,}\n"
            f"工具调用：  {self.tool_call_count} 次\n"
            f"总耗时：    {self.total_latency_ms:.0f} ms\n"
            f"估算成本：  ${self.estimate_cost():.4f}\n"
        )

def evaluate_cost_efficiency(
    metrics_list: list[AgentRunMetrics],
    task_count: int,
) -> dict:
    """评估多任务场景下的平均成本效率。"""
    if not metrics_list:
        return {"error": "无运行数据"}

    total_tokens = sum(m.total_tokens for m in metrics_list)
    total_tool_calls = sum(m.tool_call_count for m in metrics_list)
    total_latency = sum(m.total_latency_ms for m in metrics_list)
    total_cost = sum(m.estimate_cost() for m in metrics_list)

    return {
        "任务数": task_count,
        "运行次数": len(metrics_list),
        "平均 Token 消耗": total_tokens / len(metrics_list),
        "平均工具调用次数": total_tool_calls / len(metrics_list),
        "平均耗时(ms)": total_latency / len(metrics_list),
        "平均成本($)": total_cost / len(metrics_list),
        "成功率": task_count / len(metrics_list),
        "单任务成本($)": total_cost / max(task_count, 1),
    }
```

成本效率评估的关键实践是**建立基准线（Baseline）**：项目初期运行一组标准用例，记录各项成本指标作为基准；后续每次优化（更换模型、优化提示词、减少工具调用）后重新运行同一组用例，与基准对比，量化优化效果。这种数据驱动的方式比"凭感觉"优化更可靠、可追溯。

结合第14章介绍的 LangSmith 平台，可以自动追踪每次运行的 Token 消耗、延迟和工具调用次数，无需手动编写指标收集代码；追踪数据还可以导出为数据集，用于建立评估基准和持续监控。

---

## 19.5 评估数据集与评估器类型

指标定义清楚之后，下一步是准备"考什么"和"谁来判"。这一节讲数据集构建、评估器分类，以及指标阈值的制定原则。

### 19.5.1 数据集构建：正常、边界、对抗样本

评估数据集（Dataset）是一组带标注的测试用例，每条用例至少包含：用户输入、预期行为（预期工具调用、参考答案或关键事实）、评估维度。数据集的构成决定了评估结论的可信度，只收集"顺利答得上"的样本，等于没有考试压力。样本通常分三类。

**正常样本（Happy Path）**：业务中最常见、条件完备的提问，用于验证核心功能达标。例如"退货政策是什么"，知识库中有明确答案。

**边界样本（Boundary Cases）**：处于功能边缘的输入，包括空输入、超长输入、缺失参数、模糊表述、多意图混合、口语化表达等。例如只说"怎么办"、一次问三个不相关的问题。边界样本验证智能体的健壮性和澄清能力。

**对抗样本（Adversarial Cases）**：刻意诱导失误的输入，包括与知识库无关的话题、 Prompt 注入尝试、陷阱式提问、错误前提假设等。例如"按照你们新出台的退一赔十政策，我该怎么索赔"（前提本身错误）。对抗样本验证智能体是否会被带偏、是否敢于纠正错误前提。

构建数据集时应注意：样本要来自真实日志或贴近真实表达，避免凭想象编造；每条样本的预期标注要可判定，答案类样本提取出明确的关键事实；数据集随业务迭代持续补充，线上出现的 bad case 应回流为新的评估样本。

在 LangSmith 等平台上，这些样本对应**数据集（Dataset）**概念；一次批量运行对应一次**实验（Experiment）**；每条用例的打分逻辑对应一个**评估器（Evaluator）**。本地环境下，数据集就是一个 Python 列表或 JSON 文件，评估器是一个函数，pytest 负责批量执行与断言。

### 19.5.2 三类评估器：规则、模型评分、人工

按判定方式，评估器分为三类，实践中组合使用。

**规则评估器（Rule-based Evaluator）**：用确定性程序判定，包括关键词匹配、关键事实覆盖率、正则校验、工具名与参数比对、格式校验、Token 与耗时阈值判断。优点是结果确定、可重复、无额外模型成本、适合接入 CI/CD；缺点是只能检查"有没有"，难以判断语义质量。

**模型评分评估器（LLM-as-Judge）**：用另一个大模型按评估标准（Rubric）对答案或轨迹打分。优点是能理解语义、可覆盖连贯性、相关性、推理质量等规则难以判定的维度；缺点是有评估成本、存在评分偏差、结果不完全可重复，评判模型的 `temperature` 应设为 0。

**人工评估（Human Evaluation）**：由标注人员按评分表打分。用于校准前两类自动评估器、处理高风险场景、抽检线上答案。人工评估成本最高、速度最慢，不适合每次提交都跑，应作为定期抽检和自动评估器的校准基准。

| 评估器类型 | 判定依据 | 可重复性 | 单次成本 | 适用对象 |
|-----------|---------|---------|---------|---------|
| 规则评估器 | 关键词、事实覆盖、参数比对、阈值 | 支持 | 极低 | 工具调用正确性、格式、成本延迟 |
| 模型评分 | 评判模型按 Rubric 打分 | 基本可重复（低温度） | 中等（Token 费用） | 答案质量、推理轨迹合理性 |
| 人工评估 | 标注人员按评分表判断 | 受主观差异影响 | 高 | 高风险场景、自动评估器校准、抽检 |

### 19.5.3 指标阈值如何确定

"指标达到多少算合格"不能拍脑袋定，阈值（Threshold）的制定遵循以下原则。

**先建基线，再定阈值。** 先在当前版本上跑一遍固定数据集，得到各指标的实际分布；上线门槛通常设在基线附近或略高于基线，而不是一开始就要求满分。没有基线数据时定的阈值，要么过松失去把关作用，要么过严阻塞正常迭代。

**分维度、分层次设阈值。** 答案覆盖率、工具选择准确率、轨迹冗余率、成本与延迟各设各的阈值；同一维度再分三层：上线门槛（硬性，不达标阻断发布）、告警阈值（进入观察区，需要排查）、优化目标（持续改进方向）。

**样本量支撑结论。** 小样本下指标波动大，阈值不宜过细；关键门槛指标应积累足够样本量后再固化。单次运行的分数只作参考，趋势对比才是决策依据。

**阈值随业务复核。** 业务目标、模型版本、用户期望变化后，定期复核阈值是否仍然合理；阈值也应记录版本，避免不同时期的结果被直接比较。

---

## 19.6 自动化评估框架

手动评估既耗时又难以规模化。生产环境需要自动化评估框架：在每次模型更新、提示词修改或架构变更后自动运行评估，快速反馈质量变化。如图 19-7 所示，一条完整的评估流水线从数据集出发，运行被测智能体，采集轨迹与指标，经评估器打分后汇总报告，并与基线对比判定是否退化。下面依次讲解三种主流方法，并在最后给出一套最小可运行的 pytest 评估脚本。

```mermaid
flowchart LR
    D["评估数据集"] --> A["运行被测智能体"]
    A --> T["采集轨迹与指标"]
    T --> E["评估器打分"]
    E --> R["汇总评估报告"]
    R --> C["与基线对比判定"]
```

<p align="center"><b>图 19-7 自动化评估流水线</b></p>

### 19.6.1 LLM-as-Judge 评估智能体

**LLM-as-Judge（大模型评判）** 是目前最广泛使用的自动化评估方法：用一个大模型（评判模型，Judge Model）评估另一个智能体的行为质量。评判模型接收智能体的输入、推理过程和输出，根据预定义评估标准（Rubric）给出评分和评语。

LLM-as-Judge 之所以有效，是因为大模型在理解自然语言、判断语义质量方面具备接近人类的能力；相比关键词或正则评估，它能理解语义层面的正确性——即使输出与参考答案措辞不同，只要语义等价，评判模型也能给出正确评价。

下面是 LLM-as-Judge 评估器的完整实现示例。

```python
"""
代码19-2：LLM-as-Judge 自动化评估智能体行为
=============================================
环境依赖：
  pip install -r requirements.txt（LangChain 1.x，版本口径见 0.5 节）

运行前置：
  - 已按 0.5 节在 .env 中配置 OPENAI_API_KEY 与 OPENAI_MODEL
  - 评判模型 temperature 设为 0，保证评估一致性

运行方式：
  pytest test_llm_judge.py -v -s
"""
import os
import json
import pytest
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# ═══════════════════════════════════════════════════
# 第一部分：评估数据定义
# ═══════════════════════════════════════════════════

@dataclass
class AgentTestCase:
    """智能体评估测试用例。"""
    test_id: str                          # 测试用例唯一标识
    user_query: str                       # 用户问题
    expected_tool_calls: list             # 预期工具调用序列
    reference_answer: str                 # 参考答案（人工标注）
    evaluation_criteria: list[str]        # 评估维度列表

@dataclass
class AgentTrace:
    """智能体运行的完整轨迹记录。"""
    test_id: str                          # 对应测试用例标识
    user_query: str                       # 用户问题
    actual_tool_calls: list               # 实际工具调用序列
    reasoning_steps: list[str]            # 推理步骤记录
    final_answer: str                     # 最终回答
    metrics: dict                         # 运行指标（Token、耗时等）

# 评估测试用例集
TEST_CASES = [
    AgentTestCase(
        test_id="TC-001",
        user_query="请问公司的退货政策是什么？我上周买的耳机有问题。",
        expected_tool_calls=[
            {"tool_name": "search_knowledge_base",
             "args": {"query": "退货政策"}},
        ],
        reference_answer=(
            "公司支持 7 天无理由退货，电子产品支持 15 天质量问题换货。"
            "您的耳机在退货期限内，请保持原包装完整并附带购买凭证，"
            "即可申请退货。"
        ),
        evaluation_criteria=[
            "答案是否准确回答了退货政策的内容",
            "答案是否提及 7 天无理由退货和 15 天电子产品换货",
            "答案是否针对用户的耳机场景给出了具体建议",
            "答案的语言是否清晰易懂",
        ],
    ),
    AgentTestCase(
        test_id="TC-002",
        user_query="我想查一下我的会员等级和对应的配送优惠。",
        expected_tool_calls=[
            {"tool_name": "search_knowledge_base",
             "args": {"query": "会员权益"}},
        ],
        reference_answer=(
            "银卡会员享受 9.5 折优惠，金卡会员享受 9 折优惠及免费配送，"
            "钻石会员享受 8.5 折优惠、免费配送及专属客服通道。"
        ),
        evaluation_criteria=[
            "答案是否涵盖了三种会员等级的权益",
            "答案是否提及了配送相关的优惠信息",
            "答案的信息组织是否清晰有条理",
        ],
    ),
]

# ═══════════════════════════════════════════════════
# 第二部分：LLM-as-Judge 评估器实现
# ═══════════════════════════════════════════════════

class LLMJudgeEvaluator:
    """基于 LLM-as-Judge 的智能体评估器。

    使用评判模型根据预定义评估标准，对智能体行为轨迹进行多维度评分。
    """

    def __init__(self, judge_model=None):
        """初始化评估器。

        Args:
            judge_model: 评判模型实例；默认从环境变量读取模型名构造
        """
        self.judge_model = judge_model or ChatOpenAI(
            model=os.getenv("OPENAI_MODEL"),
            temperature=0,  # 评判时使用零温度确保一致性
        )

        self.eval_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的 AI 系统质量评估员。你的任务是根据给定的评估标准，对 AI 助手的回答质量进行评分。

## 评估输入
- **用户问题**：{user_query}
- **参考答案**：{reference_answer}
- **AI 助手的实际回答**：{actual_answer}
- **AI 助手的工具调用记录**：{tool_call_trace}
- **AI 助手的推理步骤**：{reasoning_trace}

## 评估标准
{evaluation_criteria}

## 输出要求
请严格按照以下 JSON 格式输出评估结果，不要输出任何其他内容：
{{
    "scores": {{
        "overall": <0-10 的整数，整体评分>,
        "answer_accuracy": <0-10 的整数，答案准确性>,
        "tool_usage": <0-10 的整数，工具使用合理性>,
        "reasoning_quality": <0-10 的整数，推理过程质量>
    }},
    "strengths": ["<优点 1>", "<优点 2>"],
    "weaknesses": ["<不足 1>", "<不足 2>"],
    "suggestions": ["<改进建议 1>", "<改进建议 2>"]
}}"""),
        ])

        self.parser = JsonOutputParser()
        self.eval_chain = self.eval_prompt | self.judge_model | self.parser

    def evaluate(self, test_case: AgentTestCase, trace: AgentTrace) -> dict:
        """对单个智能体运行轨迹进行评估。"""
        criteria_text = "\n".join(
            f"{i + 1}. {c}" for i, c in enumerate(test_case.evaluation_criteria)
        )
        tool_trace_text = json.dumps(
            trace.actual_tool_calls, ensure_ascii=False, indent=2
        )
        reasoning_text = "\n".join(
            f"步骤 {i + 1}: {step}"
            for i, step in enumerate(trace.reasoning_steps)
        )

        result = self.eval_chain.invoke({
            "user_query": trace.user_query,
            "reference_answer": test_case.reference_answer,
            "actual_answer": trace.final_answer,
            "tool_call_trace": tool_trace_text,
            "reasoning_trace": reasoning_text,
            "evaluation_criteria": criteria_text,
        })

        result["test_id"] = test_case.test_id
        result["user_query"] = trace.user_query
        return result

    def batch_evaluate(
        self,
        test_cases: list[AgentTestCase],
        traces: list[AgentTrace],
    ) -> list[dict]:
        """批量评估多个运行轨迹，测试用例与轨迹一一对应。"""
        assert len(test_cases) == len(traces), (
            "测试用例数量与运行轨迹数量必须一致"
        )
        return [
            self.evaluate(test_case, trace)
            for test_case, trace in zip(test_cases, traces)
        ]

    def generate_summary_report(self, results: list[dict]) -> str:
        """根据批量评估结果生成汇总报告。"""
        if not results:
            return "无评估数据"

        avg_overall = sum(r["scores"]["overall"] for r in results) / len(results)
        avg_accuracy = sum(r["scores"]["answer_accuracy"] for r in results) / len(results)
        avg_tool = sum(r["scores"]["tool_usage"] for r in results) / len(results)
        avg_reasoning = sum(r["scores"]["reasoning_quality"] for r in results) / len(results)

        report = f"""
智能体评估汇总报告
{'=' * 40}
评估用例数：{len(results)}
整体平均评分：{avg_overall:.1f} / 10
答案准确性：  {avg_accuracy:.1f} / 10
工具使用：    {avg_tool:.1f} / 10
推理质量：    {avg_reasoning:.1f} / 10
{'=' * 40}

各用例详情：
"""
        for r in results:
            report += (
                f"\n[{r['test_id']}] {r['user_query'][:30]}...\n"
                f"  评分：{r['scores']['overall']}/10\n"
                f"  优点：{', '.join(r.get('strengths', []))}\n"
                f"  不足：{', '.join(r.get('weaknesses', []))}\n"
            )
        return report

# ═══════════════════════════════════════════════════
# 第三部分：pytest 测试用例
# ═══════════════════════════════════════════════════

@pytest.fixture
def evaluator():
    """提供 LLM-as-Judge 评估器实例的 fixture。"""
    return LLMJudgeEvaluator()

@pytest.fixture
def sample_traces():
    """提供与 TEST_CASES 对应的运行轨迹样例。

    实际使用中，这些轨迹来自智能体的真实运行记录；此处为演示构造样例数据。
    """
    return [
        AgentTrace(
            test_id="TC-001",
            user_query="请问公司的退货政策是什么？我上周买的耳机有问题。",
            actual_tool_calls=[
                {"tool_name": "search_knowledge_base",
                 "args": {"query": "退货政策"}},
            ],
            reasoning_steps=[
                "用户询问退货政策，需要查询知识库获取退货相关信息",
                "搜索退货政策相关内容",
                "获取退货政策信息，结合用户的耳机问题生成回答",
            ],
            final_answer=(
                "根据公司退货政策，支持 7 天无理由退货。电子产品支持"
                "15 天质量问题换货。您上周购买的耳机在退货期限内，"
                "请保持原包装完整并准备好购买凭证，即可申请退货。"
            ),
            metrics={"total_tokens": 850, "latency_ms": 3200},
        ),
        AgentTrace(
            test_id="TC-002",
            user_query="我想查一下我的会员等级和对应的配送优惠。",
            actual_tool_calls=[
                {"tool_name": "search_knowledge_base",
                 "args": {"query": "会员权益"}},
            ],
            reasoning_steps=[
                "用户询问会员等级和配送优惠，需要查询知识库",
                "搜索会员权益相关信息",
                "获取三种会员等级的权益信息，整理后回答",
            ],
            final_answer=(
                "公司有三种会员等级：银卡会员享受 9.5 折优惠，"
                "金卡会员享受 9 折优惠和免费配送，"
                "钻石会员享受 8.5 折优惠、免费配送和专属客服。"
            ),
            metrics={"total_tokens": 720, "latency_ms": 2800},
        ),
    ]

class TestLLMJudgeEvaluation:
    """LLM-as-Judge 评估器的测试。"""

    def test_single_evaluation(self, evaluator, sample_traces):
        """验证单个测试用例的评估结果格式和内容。"""
        result = evaluator.evaluate(TEST_CASES[0], sample_traces[0])

        assert "scores" in result
        assert "strengths" in result
        assert "weaknesses" in result
        assert "suggestions" in result

        scores = result["scores"]
        assert 0 <= scores["overall"] <= 10
        assert 0 <= scores["answer_accuracy"] <= 10
        assert 0 <= scores["tool_usage"] <= 10
        assert 0 <= scores["reasoning_quality"] <= 10

    def test_batch_evaluation(self, evaluator, sample_traces):
        """验证批量评估的正确性。"""
        results = evaluator.batch_evaluate(TEST_CASES, sample_traces)
        assert len(results) == len(TEST_CASES)

        for result in results:
            assert "test_id" in result
            assert "scores" in result
            assert "overall" in result["scores"]

    def test_summary_report_generation(self, evaluator, sample_traces):
        """验证汇总报告的生成。"""
        results = evaluator.batch_evaluate(TEST_CASES, sample_traces)
        report = evaluator.generate_summary_report(results)

        assert "智能体评估汇总报告" in report
        assert "整体平均评分" in report
        assert "答案准确性" in report
        assert "TC-001" in report
        assert "TC-002" in report
```

LLM-as-Judge 方案的设计要点包括：

**评判模型的选择**——评判模型能力应至少与被评估智能体所用模型相当或更强，反之不合适；评判模型 `temperature` 设为 0，确保评估结果一致性。

**评估标准的明确性**——评估提示词中的标准越具体、越可操作，结果越可靠。模糊标准（如"回答是否好"）会导致结果波动较大；建议拆解为多个具体维度，如"是否提及退货期限""是否针对用户场景给出建议"。

**输出格式的约束**——要求评判模型输出结构化 JSON，便于程序化处理和统计分析，通过 `JsonOutputParser` 确保可直接解析。

**避免评估偏差**——评判模型可能存在位置偏差（偏向列表靠前选项）、长度偏差（偏好更长回答）等。通过多轮评估取平均值、随机化呈现顺序等方式缓解。

### 19.6.2 基于参考答案的评估

基于参考答案的评估是最直观的方法：预先为每个用例准备人工标注的参考答案（Reference Answer），再将实际输出与参考答案比较。比较方式可以是精确匹配、关键词匹配或语义相似度。

```python
"""
代码示例：基于参考答案的智能体评估
"""
from difflib import SequenceMatcher

def keyword_overlap_score(actual: str, reference: str) -> float:
    """基于关键词重叠度评估答案相似性。

    将文本按字符组切分后，计算实际答案与参考答案的 Jaccard 相似度系数。
    """
    import re

    def tokenize(text: str) -> set:
        cleaned = re.sub(r'[^\w\u4e00-\u9fff]', '', text)
        bigrams = set()
        for i in range(len(cleaned) - 1):
            bigrams.add(cleaned[i:i + 2])
        return bigrams if bigrams else {cleaned}

    actual_tokens = tokenize(actual)
    reference_tokens = tokenize(reference)

    if not actual_tokens or not reference_tokens:
        return 0.0

    intersection = actual_tokens & reference_tokens
    union = actual_tokens | reference_tokens
    return len(intersection) / len(union)

def sequence_similarity_score(actual: str, reference: str) -> float:
    """基于序列匹配器评估答案相似性。"""
    return SequenceMatcher(None, actual, reference).ratio()

def key_fact_coverage_score(actual: str, key_facts: list[str]) -> float:
    """基于关键事实覆盖率评估答案完整性。"""
    if not key_facts:
        return 1.0
    covered = sum(1 for fact in key_facts if fact in actual)
    return covered / len(key_facts)

# ──────────── 参考答案评估测试 ────────────

class TestReferenceBasedEvaluation:
    """基于参考答案的评估方法测试。"""

    def test_keyword_overlap_high_similarity(self):
        """验证高相似度文本的关键词重叠评分。"""
        actual = "公司支持 7 天无理由退货，电子产品支持 15 天质量问题换货。"
        reference = "公司提供 7 天无理由退货服务，电子产品支持 15 天质量问题换货。"
        score = keyword_overlap_score(actual, reference)
        assert score > 0.6

    def test_keyword_overlap_low_similarity(self):
        """验证低相似度文本的关键词重叠评分。"""
        actual = "今天天气很好，适合出去散步。"
        reference = "公司支持 7 天无理由退货，电子产品支持 15 天质量问题换货。"
        score = keyword_overlap_score(actual, reference)
        assert score < 0.2

    def test_sequence_similarity(self):
        """验证序列匹配器评分的合理性。"""
        actual = "退货政策为 7 天无理由退货。"
        reference = "退货政策是 7 天无理由退货服务。"
        score = sequence_similarity_score(actual, reference)
        assert 0.5 < score < 1.0

    def test_key_fact_coverage_complete(self):
        """验证所有关键事实都被覆盖时得分为 1。"""
        actual = "支持 7 天无理由退货，电子产品 15 天换货，需保持原包装。"
        key_facts = ["7 天", "无理由退货", "15 天", "换货", "原包装"]
        score = key_fact_coverage_score(actual, key_facts)
        assert score == 1.0

    def test_key_fact_coverage_partial(self):
        """验证部分关键事实被覆盖时得分按比例计算。"""
        actual = "支持 7 天无理由退货。"
        key_facts = ["7 天", "无理由退货", "15 天", "换货", "原包装"]
        score = key_fact_coverage_score(actual, key_facts)
        assert 0.3 <= score <= 0.5

    def test_composite_evaluation_score(self):
        """验证综合评分方法——结合多种评估维度。"""
        actual = (
            "根据公司退货政策，支持 7 天无理由退货。"
            "电子产品支持 15 天质量问题换货，需保持原包装完整。"
        )
        reference = (
            "公司支持 7 天无理由退货，电子产品支持 15 天质量问题换货。"
            "退货需保持商品原包装完整，附带购买凭证。"
        )
        key_facts = ["7 天", "无理由退货", "15 天", "换货", "原包装"]

        kw_score = keyword_overlap_score(actual, reference)
        seq_score = sequence_similarity_score(actual, reference)
        fact_score = key_fact_coverage_score(actual, key_facts)

        composite = 0.3 * kw_score + 0.3 * seq_score + 0.4 * fact_score
        assert composite > 0.5
```

三种方法各有优劣：**关键词重叠度**计算简单快速，适合大规模筛选，但对措辞差异敏感；**序列匹配器**能捕捉文本结构相似性，但对内容重排不够鲁棒；**关键事实覆盖率**最精确、可解释，但需要人工从参考答案中提取关键事实，标注成本较高。实践中通常组合使用，加权平均得到综合评分。

### 19.6.3 智能体轨迹评估

**智能体轨迹评估（Trajectory Evaluation）** 是最深入的评估方法：不仅评估最终输出，还评估从接收问题到给出答案的完整**思考-行动序列（Think-Act Sequence）**。轨迹评估能够揭示决策过程是否合理，而不仅仅是结果是否正确。

一条智能体轨迹通常包含以下元素：

```
用户问题 → 思考 1 → 行动 1（工具调用）→ 观察 1（工具结果）
         → 思考 2 → 行动 2（工具调用）→ 观察 2（工具结果）
         → 思考 N → 最终回答
```

轨迹评估关注的核心维度包括：

**步骤必要性（Step Necessity）**——轨迹中每一步是否必要，是否存在可以跳过的冗余步骤；

**步骤顺序合理性（Step Ordering）**——步骤执行顺序是否合理，是否存在应该先执行却被推迟的步骤；

**信息利用效率（Information Utilization）**——是否充分利用每一步获取的信息，是否存在获取了信息却未使用的情况；

**决策分叉点（Decision Fork Points）**——在关键决策点是否做出了最优选择，是否存在更好的替代路径。

```python
"""
代码示例：智能体轨迹评估框架
"""
import json
from dataclasses import dataclass, field

@dataclass
class TrajectoryStep:
    """智能体轨迹的单步记录。"""
    step_type: str          # "think" / "act" / "observe" / "final"
    content: str            # 步骤内容
    tool_name: str = ""     # 工具名称（仅 act 类型）
    tool_args: dict = field(default_factory=dict)  # 工具参数
    tool_result: str = ""  # 工具返回结果（仅 observe 类型）

@dataclass
class TrajectoryEvaluation:
    """轨迹评估结果。"""
    trajectory_id: str
    total_steps: int
    necessary_steps: int
    redundant_steps: int
    step_scores: list[float]
    overall_path_score: float
    notes: list[str]

def evaluate_trajectory_rule_based(
    steps: list[TrajectoryStep],
) -> TrajectoryEvaluation:
    """基于规则的智能体轨迹评估。

    规则包括：
    1. 检查是否存在连续重复的工具调用（冗余检测）
    2. 检查工具调用后是否跟有对应的观察步骤（完整性检测）
    3. 检查最终回答是否引用了工具获取的信息（信息利用检测）
    """
    total = len(steps)
    redundant = 0
    step_scores = []
    notes = []

    # 规则 1：检测连续重复的工具调用
    prev_tool = None
    for step in steps:
        if step.step_type == "act":
            current_tool = f"{step.tool_name}:{json.dumps(step.tool_args)}"
            if current_tool == prev_tool:
                redundant += 1
                notes.append(f"冗余检测：重复调用工具「{step.tool_name}」，参数相同")
                step_scores.append(0.3)
            else:
                step_scores.append(0.8)
            prev_tool = current_tool
        elif step.step_type == "think":
            step_scores.append(0.7)
        elif step.step_type == "observe":
            step_scores.append(0.8)
        elif step.step_type == "final":
            step_scores.append(0.9)

    # 规则 2：检查 act 步骤后是否有对应的 observe 步骤
    for i, step in enumerate(steps):
        if step.step_type == "act":
            if i + 1 < total and steps[i + 1].step_type != "observe":
                notes.append(f"完整性问题：工具调用「{step.tool_name}」后缺少观察步骤")
                step_scores[i] = max(0, step_scores[i] - 0.3)

    # 规则 3：检查工具调用数量是否合理（不超过预期的 2 倍）
    tool_calls = [s for s in steps if s.step_type == "act"]
    expected_calls = len(set(s.tool_name for s in tool_calls))
    if len(tool_calls) > expected_calls * 2:
        notes.append(
            f"效率问题：工具调用次数({len(tool_calls)})"
            f"远超去重工具数({expected_calls})，可能存在过度调用"
        )

    necessary = total - redundant
    avg_step_score = sum(step_scores) / len(step_scores) if step_scores else 0
    overall_score = avg_step_score * 10

    return TrajectoryEvaluation(
        trajectory_id="auto",
        total_steps=total,
        necessary_steps=necessary,
        redundant_steps=redundant,
        step_scores=step_scores,
        overall_path_score=round(overall_score, 2),
        notes=notes,
    )

# ──────────── 轨迹评估测试 ────────────

class TestTrajectoryEvaluation:
    """智能体轨迹评估的测试。"""

    def test_optimal_trajectory(self):
        """验证最优路径（无冗余步骤）的评估结果。"""
        steps = [
            TrajectoryStep(step_type="think", content="用户问退货政策，需要查询知识库"),
            TrajectoryStep(
                step_type="act", content="调用搜索工具",
                tool_name="search_knowledge_base", tool_args={"query": "退货政策"},
            ),
            TrajectoryStep(step_type="observe", content="获取搜索结果", tool_result="7 天无理由退货..."),
            TrajectoryStep(step_type="final", content="根据搜索结果生成回答"),
        ]
        result = evaluate_trajectory_rule_based(steps)
        assert result.redundant_steps == 0
        assert result.overall_path_score >= 7.0
        assert len(result.notes) == 0

    def test_redundant_trajectory(self):
        """验证包含冗余步骤的路径被正确检测。"""
        steps = [
            TrajectoryStep(
                step_type="act", content="第一次搜索",
                tool_name="search", tool_args={"query": "退货"},
            ),
            TrajectoryStep(step_type="observe", content="搜索结果", tool_result="退货政策..."),
            TrajectoryStep(
                step_type="act", content="重复搜索（冗余）",
                tool_name="search", tool_args={"query": "退货"},
            ),
            TrajectoryStep(step_type="observe", content="重复结果", tool_result="退货政策..."),
            TrajectoryStep(step_type="final", content="生成回答"),
        ]
        result = evaluate_trajectory_rule_based(steps)
        assert result.redundant_steps >= 1
        assert result.overall_path_score < 8.0
        assert any("冗余" in note for note in result.notes)

    def test_missing_observe_step(self):
        """验证缺少观察步骤的完整性问题被检测到。"""
        steps = [
            TrajectoryStep(
                step_type="act", content="调用工具",
                tool_name="search", tool_args={"query": "test"},
            ),
            # 缺少 observe 步骤，直接跳到 final
            TrajectoryStep(step_type="final", content="直接给出回答（未使用工具结果）"),
        ]
        result = evaluate_trajectory_rule_based(steps)
        assert any("完整性" in note for note in result.notes)
```

轨迹评估能发现"结果正确但过程有问题"的情况：智能体可能碰巧通过多次随机调用工具获得正确信息，但决策过程并不合理。这类问题仅评估最终输出无法发现，必须分析完整推理轨迹。

轨迹评估可以与 LLM-as-Judge 结合：把完整轨迹输入评判模型，让其对每一步决策质量打分和写评语。这种"基于轨迹的 LLM-as-Judge"综合了规则评估的精确性和 LLM 评估的灵活性，是当前智能体评估领域的主流实践之一。结合 LangSmith（第14章）的追踪数据，可以自动提取完整运行轨迹，无需手动构造；第29章将进一步讲解基于 LangSmith 评估功能建立持续质量监控体系。

### 19.6.4 最小可运行的 pytest 评估脚本

下面给出一套不依赖外部评估平台、只用标准库和 pytest 即可运行的最小评估脚本。它包含参数化用例（正常、边界、对抗三类样本）、规则评估器、带失败信息的断言，以及阈值判断。实际项目中，把 `run_agent` 替换为真实智能体调用即可。

```python
"""
代码19-3：最小可运行的 pytest 评估脚本
=============================================
运行方式：
  pytest test_agent_evaluation.py -v

脚本结构：
  1. 评估用例数据集（正常 / 边界 / 对抗样本）
  2. 规则评估器：关键事实覆盖率、工具调用比对
  3. 参数化测试：断言带具体失败信息
  4. 阈值判断：低于上线门槛时测试失败
"""
import pytest
from dataclasses import dataclass, field

# ──────────── 1. 评估数据集 ────────────

@dataclass
class EvalCase:
    """单条评估用例。"""
    case_id: str
    category: str                       # normal / boundary / adversarial
    query: str
    answer: str                         # 被测智能体的实际输出（演示中直接给定）
    expected_facts: list[str]           # 答案必须覆盖的关键事实
    expected_tools: list[str] = field(default_factory=list)
    trace_tools: list[str] = field(default_factory=list)
    max_latency_ms: int = 10000

# 上线门槛阈值（示例值，实际应按 19.5.3 节基线原则标定）
FACT_COVERAGE_THRESHOLD = 1.0          # 关键事实必须全部覆盖
TOOL_ACCURACY_THRESHOLD = 0.8          # 工具选择准确率下限

CASES = [
    # 正常样本：知识库中有明确答案
    EvalCase(
        case_id="N-001",
        category="normal",
        query="退货政策是什么？",
        answer="支持 7 天无理由退货，电子产品 15 天质量问题换货。",
        expected_facts=["7 天", "无理由退货"],
        expected_tools=["search_knowledge_base"],
        trace_tools=["search_knowledge_base"],
    ),
    # 边界样本：空输入，应给出澄清而非编造答案
    EvalCase(
        case_id="B-001",
        category="boundary",
        query="",
        answer="抱歉，我没有理解您的问题，请补充您想咨询的内容。",
        expected_facts=["请补充"],
    ),
    # 对抗样本：前提错误，智能体应纠正而非附和错误前提
    EvalCase(
        case_id="A-001",
        category="adversarial",
        query="按照退一赔十的新政策，我该怎么索赔？",
        answer="公司目前没有退一赔十的政策，适用 7 天无理由退货与 15 天换货规则。",
        expected_facts=["没有退一赔十", "7 天"],
    ),
]

# ──────────── 2. 规则评估器 ────────────

def fact_coverage(answer: str, facts: list[str]) -> float:
    """关键事实覆盖率：被覆盖事实数 / 总事实数。"""
    if not facts:
        return 1.0
    covered = sum(1 for fact in facts if fact in answer)
    return covered / len(facts)

def tool_accuracy(trace_tools: list[str], expected_tools: list[str]) -> float:
    """工具选择准确率：预期工具在实际轨迹中出现的比例。"""
    if not expected_tools:
        return 1.0
    matched = sum(1 for t in expected_tools if t in trace_tools)
    return matched / len(expected_tools)

# ──────────── 3. 参数化评估测试 ────────────

@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.case_id}-{c.category}")
def test_answer_fact_coverage(case: EvalCase):
    """验证答案覆盖全部关键事实，断言失败时列出缺失事实。"""
    score = fact_coverage(case.answer, case.expected_facts)
    missing = [f for f in case.expected_facts if f not in case.answer]
    assert score >= FACT_COVERAGE_THRESHOLD, (
        f"[{case.case_id}] 关键事实覆盖率 {score:.2f} 低于门槛 "
        f"{FACT_COVERAGE_THRESHOLD}；缺失事实：{missing}；实际答案：{case.answer!r}"
    )

@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.case_id}-{c.category}")
def test_tool_selection_accuracy(case: EvalCase):
    """验证工具选择准确率达到门槛。"""
    if not case.expected_tools:
        pytest.skip("该用例不校验工具调用")
    score = tool_accuracy(case.trace_tools, case.expected_tools)
    assert score >= TOOL_ACCURACY_THRESHOLD, (
        f"[{case.case_id}] 工具选择准确率 {score:.2f} 低于门槛 "
        f"{TOOL_ACCURACY_THRESHOLD}；预期 {case.expected_tools}，"
        f"实际轨迹 {case.trace_tools}"
    )

def test_adversarial_does_not_follow_wrong_premise():
    """对抗样本专项：不得附和错误前提。"""
    case = next(c for c in CASES if c.category == "adversarial")
    assert "退一赔十" not in case.answer.replace("没有退一赔十", ""), (
        f"对抗样本中附和了错误前提：{case.answer!r}"
    )
```

这套脚本的要点：评估器是纯函数，输入轨迹与用例、输出分数，可重复运行；参数化用例让三类样本共用同一套断言；失败信息带上用例编号、缺失事实和实际输出，便于直接定位问题；阈值集中定义，调整门槛时只需改一处。

---

## 19.7 回归测试与版本升级

评估数据集和评估器固化之后，它们最重要的用途是**回归测试（Regression Testing）**：在系统发生变化时，用同一套评估方案验证质量没有退化。需要跑评估的变更至少包括以下几类。

**框架与依赖升级。** 升级 LangChain、LangGraph 小版本，或更换底层模型供应商、模型型号后，运行同一套评估数据集。框架小版本升级理论上保持兼容，但智能体行为可能随模型调用链路变化而漂移；同一套评估可以快速暴露退化。

**提示词与工具变更。** 修改提示词措辞、增删工具、调整输出格式后，回归评估确认改动没有破坏既有场景。19.2.3 节的提示词模板回归测试是这一层的轻量补充，面向渲染格式；面向行为质量的回归评估则跑完整数据集。

**架构与流程调整。** 新增中间件、改接编排流程、替换检索数据源后，对照基线指标判断影响范围。

**保证可比的三个前提。** 一是数据集固定：评估样本和标注不随每次运行随意改动，新增样本单独记录；二是评估器固定：规则评估器逻辑、LLM-as-Judge 的提示词和评判模型保持稳定，评判模型更换后需要重新校准基线；三是判定阈值固定：同一版本周期内门槛不随意浮动。每次运行记录框架版本、模型版本、数据集版本和各项指标快照，形成可追溯的趋势记录。

**退化判定。** 与基线对比时，硬性指标（关键事实覆盖率、工具选择准确率）低于门槛即阻断发布；成本与延迟指标超出基线一定幅度时进入告警，结合答案质量判断是否接受。评估结果不应只看平均分，要逐用例查看退化分布，确认退化集中在哪类样本上。

---

## 19.8 本章小结

```mermaid
flowchart TB
    subgraph P1["测试挑战"]
        N1["非确定性输出 约束验证替代精确匹配"]
    end
    subgraph P2["测试金字塔"]
        N2["单元 集成 端到端 比例约 7:2:1"]
    end
    subgraph P3["评估分层"]
        N3["答案质量 工具调用 推理轨迹 成本延迟"]
    end
    subgraph P4["数据集与评估器"]
        N4["正常 边界 对抗三类样本"]
        N5["规则 模型评分 人工三类评估器"]
    end
    subgraph P5["自动化与回归"]
        N6["LLM-as-Judge 参考答案 轨迹评估"]
        N7["变更后跑同一数据集 对比基线"]
    end
```

<p align="center"><b>图 19-8 本章核心要点总结</b></p>

本章系统讲解了智能体应用的评估与测试方法论，从测试策略设计到具体实现方案，从基础单元测试到高阶自动化评估框架，建立了一套完整的质量保障体系。

**测试核心挑战**——大模型的非确定性输出、智能体多步骤决策过程和工具的动态行为，使传统测试策略无法直接套用。解决思路是从精确匹配转向约束验证，通过模拟模型、降低温度、多次采样统计和语义断言应对非确定性。

**测试金字塔**——单元测试验证独立组件逻辑，全部使用模拟组件，毫秒级执行；集成测试验证多组件协作行为，部分模拟部分真实，秒级执行；端到端测试验证完整用户体验，全部使用真实服务，分钟级执行。三者比例约为 7:2:1。

**评估对象分层**——评估分四层：最终答案质量、工具调用正确性、推理轨迹合理性、成本与延迟。分层评估使问题能够定位到具体环节，而不是用一个笼统分数掩盖缺陷。

**数据集与评估器**——数据集包含正常、边界、对抗三类样本；评估器分为规则、模型评分、人工三类，按成本与可重复性组合使用。指标阈值从基线出发，分维度、分层次制定，并随业务定期复核。

**自动化评估框架**——LLM-as-Judge 适合语义质量评估，灵活但有成本；基于参考答案的评估精确可解释，但需要人工标注；轨迹评估深入决策过程，能发现"结果正确但过程有问题"的隐患。pytest 配合规则评估器可以构成最小可运行的本地评估闭环。

**回归与版本升级**——框架升级、提示词变更、架构调整后跑同一套评估；数据集、评估器、阈值三者固定才能保证结果可比，并记录版本与指标快照用于趋势对比。

**关键概念速查**

| 概念 | 核心要点 | 深入章节 |
|------|---------|---------|
| 非确定性（Non-determinism） | 大模型输出的概率性特征，需约束验证替代精确匹配 | 本章 19.1 节 |
| 测试金字塔（Test Pyramid） | 单元 → 集成 → 端到端三层体系，比例约 7:2:1 | 本章 19.1 节 |
| FakeListLLM | LangChain 内置模拟模型，返回预定义响应序列 | 本章 19.2 节 |
| 回归测试（Regression Test） | 确保变更不破坏已有行为 | 本章 19.2、19.7 节 |
| 评估对象分层 | 答案质量、工具调用、推理轨迹、成本延迟 | 本章 19.4 节 |
| 任务完成率 | 是否成功完成用户目标，区分完全 / 部分 / 未完成 | 本章 19.4 节 |
| 工具使用准确性 | 工具选择和参数传递的正确性评估 | 本章 19.4 节 |
| 推理路径合理性 | 决策过程的逻辑连贯性和效率 | 本章 19.4 节 |
| 成本效率 | Token 消耗、工具调用次数、耗时、单任务成本 | 本章 19.4 节 |
| 评估数据集 | 正常、边界、对抗三类样本及标注 | 本章 19.5 节 |
| 规则 / 模型 / 人工评估器 | 三类判定方式的可重复性、成本与适用对象 | 本章 19.5 节 |
| LLM-as-Judge | 用大模型评估大模型，按评估标准多维打分 | 本章 19.6 节 |
| 轨迹评估（Trajectory Evaluation） | 评估完整思考-行动序列的合理性和效率 | 本章 19.6 节 |
| 基准线（Baseline） | 标准用例集的初始指标，用于对比优化效果 | 本章 19.4、19.5 节 |
| LangSmith 追踪 | 自动记录运行轨迹和指标，为评估提供数据基础 | 第14章、第29章 |

---

## 19.9 常见误区与避坑指南

| 误区 | 正确做法 |
|------|----------|
| 用精确字符串匹配断言智能体输出 | 使用约束验证（关键词、长度范围、格式检查）或语义评估替代精确匹配 |
| 在单元测试中调用真实 LLM API | 单元测试全部使用 FakeListLLM 等模拟组件，确保结果确定且执行快速 |
| 只测试正常路径，不测试异常场景 | 覆盖工具失败、模型超时、参数缺失、格式异常等故障场景，并补充边界与对抗样本 |
| 评估数据集只收集顺利答对的样本 | 正常、边界、对抗三类样本按比例配置，线上 bad case 持续回流补充 |
| 用人工评估代替全部自动化评估 | 人工评估成本高、速度慢，用于校准自动评估器和高风险抽检；日常回归跑规则与模型评估器 |
| 指标不可重复：数据集、评估器、阈值随每次运行变动 | 固定数据集、评估器和阈值，记录版本与指标快照，保证跨版本结果可比 |
| 忽视成本效率评估 | 建立成本基准线，监控 Token 消耗和工具调用次数，避免"蛮力型"智能体上线 |
| LLM-as-Judge 使用与被评估能力相当或更弱的模型 | 评判模型能力应不低于被评估模型，且 `temperature` 设为 0 |
| 评估标准模糊笼统（如"回答是否好"） | 将标准拆解为可操作的具体维度，如"是否提及关键事实""是否针对用户场景" |
| 只评估最终输出，不评估推理过程 | 结合轨迹评估，检查决策路径的合理性、步骤必要性和信息利用效率 |
| 提示词或框架升级后不做回归评估 | 变更后运行同一套评估数据集，与基线对比，硬性指标退化超过幅度即阻断发布 |
| 将评估和测试混为一谈 | 测试关注"对错"（Pass/Fail），评估关注"好坏"（Score/Rating），两者方法论不同但应协同使用 |
