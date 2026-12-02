# 第5章 Model I/O：与大模型的交互之道

> **章节概述**：Model I/O是LangChain最核心的模块，也是所有应用的起点。本章不满足于API调用手册式的讲解，而是从**接口抽象的设计哲学**出发，深入Chat Models的统一接口规范与多模型集成、Prompt Template的模板化工程、Output Parser的结构化解析、Structured Output的精确输出控制，以及LCEL管道的组合实战。每个组件不仅讲"怎么用"，更要讲"为什么这样设计"和"底层如何运作"，帮助读者建立从代码实现到设计哲学的完整认知体系。
>
> **前置知识**：第4章核心概念总览（理解Runnable接口、LCEL基础、消息抽象体系）
>
> **学习目标**：
> - 理解Chat Model统一接口的抽象设计哲学，能熟练接入OpenAI、国产模型、本地模型
> - 掌握流式输出、异步调用、错误处理与重试等生产级调用模式
> - 理解Prompt Template的变量化设计与模板组合原理
> - 深入Output Parser与Structured Output的底层机制，实现精确的结构化数据提取
> - 用LCEL组合Model I/O三大组件，构建完整的输入-处理-输出管道

![Model I/O 核心组件全景：围绕模型接入、提示模板、输出解析、结构化控制与管道组合五条主线组织本章内容](../assets/figures/fig-05-1.webp)

<p align="center"><b>图 05-1 Model I/O 核心组件全景：围绕模型接入、提示模板、输出解析、结构化控制与管道组合五条主线组织本章内容</b></p>

---

## 5.1 Chat Models：聊天模型（核心）

![Chat Model 统一接口架构：业务逻辑依赖 BaseChatModel 抽象层，底层按厂商替换具体实现类](../assets/figures/fig-05-2.webp)

<p align="center"><b>图 05-2 Chat Model 统一接口架构：业务逻辑依赖 BaseChatModel 抽象层，底层按厂商替换具体实现类</b></p>

Chat Models是LangChain中与大语言模型交互的主要接口。与早期的文本补全模型（LLMs）不同，Chat Models以消息（Message）序列作为输入，以消息作为输出，天然适配对话式交互场景。LangChain通过统一的抽象层，让开发者可以用相同的代码调用不同厂商的模型，实现"一套代码，多模型切换"。

### 5.1.1 统一接口的设计哲学：为什么需要BaseChatModel

在深入API之前，我们需要先理解一个根本问题：**为什么LangChain要设计统一的Chat Model接口？**

大模型生态的一个核心痛点是**厂商锁定**（Vendor Lock-in）。每个模型提供商都有自己的API格式、参数命名、错误码体系。如果应用代码直接依赖某个厂商的SDK，切换模型就意味着重写大量业务逻辑。LangChain的`BaseChatModel`抽象层正是为解决这个问题而设计的：

```
┌──────────────────────────────────────────────┐
│              应用业务逻辑层                    │
│   invoke() / stream() / batch() / ainvoke()  │
└──────────────┬───────────────────────────────┘
               │ 统一接口
┌──────────────▼───────────────────────────────┐
│          BaseChatModel 抽象层                  │
│   定义标准方法签名与消息格式                    │
└──┬───────┬───────┬───────┬───────┬───────────┘
   │       │       │       │       │
┌──▼──┐┌──▼──┐┌──▼──┐┌──▼──┐┌──▼──┐
│OpenAI││Ollama││Tongyi││Zhipu││Azure│
│      ││      ││      ││     ││     │
└──────┘└──────┘└──────┘└─────┘└─────┘
```

这种设计遵循了软件工程中的**依赖倒置原则**（Dependency Inversion Principle）：高层模块（业务逻辑）不应依赖低层模块（具体模型SDK），两者都应依赖抽象（BaseChatModel）。

**统一接口的代价与权衡**：统一接口意味着只能取各模型能力的**交集**，某些模型特有的功能（如DeepSeek的推理模式、OpenAI的JSON Mode）在统一接口中无法直接暴露。LangChain的解决方案是：核心方法走统一接口，模型特有功能通过`model_kwargs`或专门的方法暴露。

### 5.1.2 Chat Model接口规范与统一抽象

LangChain的Chat Model遵循`BaseChatModel`抽象基类定义的统一接口。无论底层是当前一代主力云端模型（GPT-5 / GPT-5.x 与 Claude Sonnet 4.x 一代等）、通义千问还是本地Ollama模型，都实现相同的方法签名，核心方法包括：

| 方法 | 说明 | 同步/异步 | 返回类型 |
|------|------|-----------|----------|
| `invoke(messages)` | 单次调用，返回完整结果 | 同步 | `AIMessage` |
| `ainvoke(messages)` | 单次调用，返回完整结果 | 异步 | `AIMessage` |
| `batch(messages_list)` | 批量调用 | 同步 | `List[AIMessage]` |
| `abatch(messages_list)` | 批量调用 | 异步 | `List[AIMessage]` |
| `stream(messages)` | 流式调用，逐Token返回 | 同步 | `Iterator[AIMessageChunk]` |
| `astream(messages)` | 流式调用，逐Token返回 | 异步 | `AsyncIterator[AIMessageChunk]` |

所有方法的输入都是消息序列，输出都是`AIMessage`对象。这种统一性意味着切换模型只需更换初始化代码，业务逻辑无需任何改动。

**接口的内部执行流程**：

当你调用`chat.invoke(messages)`时，LangChain内部经历了以下步骤：

```
messages (List[BaseMessage])
    │
    ▼
┌─────────────────────────────┐
│ 1. 消息格式验证与转换        │
│    确保所有消息都是合法的     │
│    BaseMessage子类实例       │
└──────────────┬──────────────┘
               │
┌──────────────▼──────────────┐
│ 2. 绑定运行时参数            │
│    stop, callbacks, tags,   │
│    metadata等               │
└──────────────┬──────────────┘
               │
┌──────────────▼──────────────┐
│ 3. 调用_generate()内部方法   │
│    子类实现的具体调用逻辑     │
│    (HTTP请求/本地推理)       │
└──────────────┬──────────────┘
               │
┌──────────────▼──────────────┐
│ 4. 响应解析与AIMessage构造   │
│    将API原始响应转换为        │
│    统一的AIMessage对象       │
└──────────────┬──────────────┘
               │
┌──────────────▼──────────────┐
│ 5. 回调通知与日志记录        │
│    触发on_llm_end等回调      │
└─────────────────────────────┘
```

理解这个流程对于调试和定制行为至关重要。例如，如果你想添加自定义的请求日志，可以在步骤3之前插入回调；如果你想修改响应格式，可以在步骤4之后添加后处理。整条链路如图 05-3 所示。

```mermaid
flowchart LR
    A["消息序列输入"] --> B["消息格式验证与转换"]
    B --> C["绑定运行时参数"]
    C --> D["调用 _generate 子类实现"]
    D --> E["响应解析为 AIMessage"]
    E --> F["回调通知与日志记录"]
```

<p align="center"><b>图 05-3 Chat Model 一次调用的内部执行链路</b></p>
<p align="center">输入消息经过格式校验、参数绑定、子类实现的实际调用、响应解析，最终由回调钩子完成可观测性记录；各环节与具体模型提供商无关。</p>

```python
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

messages = [
    SystemMessage(content="你是一位专业的Python编程助手，回答简洁准确。"),
    HumanMessage(content="请解释Python中的装饰器是什么？"),
]

# 无论使用哪个模型，调用方式完全一致
# response = chat_model.invoke(messages)
# response.content  # 获取模型的文本回复
```

### 5.1.3 消息体系：LLM交互的数据契约

消息体系是Chat Model的基础，也是LLM与应用之间最核心的**数据契约**。LangChain定义了以下核心消息类型：

- **SystemMessage**：系统指令，设定模型的角色和行为规范
- **HumanMessage**：用户输入，代表终端用户的提问或指令
- **AIMessage**：模型输出，包含文本回复和可选的工具调用信息
- **ToolMessage**：工具返回结果，将工具执行结果反馈给模型

四类消息在一轮对话中的流转关系如图 05-4 所示：系统指令先设定角色，随后用户输入进入模型，模型回复可能携带工具调用，工具结果再回填给模型生成最终答复。

```mermaid
flowchart TB
    S["SystemMessage 系统指令"] --> H["HumanMessage 用户输入"]
    H --> A["AIMessage 模型回复"]
    A --> T["ToolMessage 工具结果"]
    T --> A
```

<p align="center"><b>图 05-4 对话消息的类型与流转关系</b></p>
<p align="center">SystemMessage 约束全局行为，HumanMessage 承载用户意图，AIMessage 记录模型输出与工具调用，ToolMessage 把工具执行结果回灌模型；多轮对话即沿这条链路循环推进。</p>

**消息的内部结构**：

每条消息远不止一个`content`字段那么简单。理解其完整结构，才能在生产环境中正确处理各种边界情况：

```python
import os
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# AIMessage的完整结构
ai_message = AIMessage(
    content="Python的装饰器是一种语法糖...",
    additional_kwargs={            # 附加元数据（模型特有信息）
        "refusal": None,           # 模型拒绝回答时的原因
    },
    response_metadata={            # 响应元数据（仅AIMessage有）
        "token_usage": {           # Token使用统计
            "prompt_tokens": 25,
            "completion_tokens": 150,
            "total_tokens": 175,
        },
        "model_name": os.getenv("OPENAI_MODEL"),   # 实际使用的模型（取自环境变量）
        "finish_reason": "stop",   # 结束原因：stop/length/tool_calls
    },
    id="run-abc123",               # 运行ID，用于追踪
    tool_calls=[],                 # 工具调用列表（函数调用时使用）
)

# HumanMessage的完整结构
human_message = HumanMessage(
    content="请解释装饰器",
    name="user_001",               # 发送者名称（多参与者场景）
    id="msg-xyz789",               # 消息唯一ID
)
```

**消息类型的设计哲学**：

为什么LangChain要定义独立的消息类型，而不是简单地使用字典？原因有三：

第一，**类型安全**。消息类型在编译期就能捕获错误。如果你不小心将一个字典传给需要`List[BaseMessage]`的函数，类型检查器会立即报错。

第二，**行为区分**。不同类型的消息在序列化、截断、计费时有不同的处理逻辑。`AIMessage`需要处理`tool_calls`，`ToolMessage`需要关联`tool_call_id`，这些差异通过类型系统自然表达。

第三，**可扩展性**。通过继承`BaseMessage`，可以定义自定义消息类型（如`CustomMessage`），携带领域特有的元数据，而不破坏现有接口。

**消息的序列化与反序列化**：

在分布式系统中，消息需要在进程间传递，因此序列化是关键：

```python
from langchain_core.messages import AIMessage, HumanMessage

# 序列化为字典
msg = AIMessage(content="你好", id="run-001")
msg_dict = msg.model_dump()
print(msg_dict)
# {'content': '你好', 'additional_kwargs': {}, 'response_metadata': {},
#  'type': 'ai', 'name': None, 'id': 'run-001', 'tool_calls': []}

# 从字典反序列化
from langchain_core.messages import messages_from_dict
restored = messages_from_dict([msg_dict])
print(type(restored[0]))  # <class 'langchain_core.messages.ai.AIMessage'>
```

### 5.1.4 OpenAI Chat Model详解与参数配置

OpenAI的GPT系列是当前最主流的大模型之一，LangChain通过`langchain-openai`包提供官方集成。

**安装依赖**

```bash
pip install langchain-openai
```

**基础调用**

```python
import os
from langchain_openai import ChatOpenAI

os.environ["OPENAI_API_KEY"] = "sk-your-api-key-here"

# 模型名从环境变量 OPENAI_MODEL 读取，配置方式见 0.5 节
chat = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    temperature=0.7,
)

from langchain_core.messages import HumanMessage, SystemMessage

messages = [
    SystemMessage(content="你是一位技术文档翻译专家，将英文技术文档翻译为流畅的中文。"),
    HumanMessage(content="LangChain is a framework for developing applications powered by large language models."),
]

response = chat.invoke(messages)
print(response.content)
```

**核心参数详解：从黑盒到白盒**

理解模型参数不能停留在"temperature控制随机性"这种表面描述。我们需要理解参数背后的**采样机制**，才能做出正确的调优决策。

```python
import os
chat = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    temperature=0.7,
    top_p=1.0,
    max_tokens=4096,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    timeout=60,
    max_retries=2,
    api_key="sk-xxx",
    base_url="https://api.openai.com/v1",
)
```

**temperature：从概率分布到采样策略**

大模型生成文本时，并非直接"选择"下一个Token，而是为词表中的每个Token计算一个**原始得分**（logit），然后通过Softmax函数转换为概率分布：

```
原始logits:  [2.1, 1.5, 0.3, -1.0, ...]
                │
                ▼ Softmax(logits / temperature)
概率分布:     [0.45, 0.25, 0.15, 0.05, ...]
```

temperature就是这个Softmax计算中的**除数**：

- **temperature → 0**：概率分布变得极端，最高概率的Token接近100%被选中，输出近乎确定性
- **temperature = 1.0**：使用模型原始的概率分布，不做调整
- **temperature → ∞**：概率分布趋向均匀，每个Token被选中的概率相等，输出完全随机

**关键洞察**：temperature=0并不保证输出完全相同。即使概率最高的Token概率为0.99，仍有0.01的概率选择其他Token。此外，OpenAI的API在`temperature=0`时可能仍有微小的数值波动。如果需要严格的确定性输出，需要在应用层做缓存或结果去重。

```python
import os
# 同一个问题，不同温度下的输出对比
question = "请用一句话描述春天。"

for temp in [0.0, 0.5, 1.0]:
    chat_temp = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=temp)
    response = chat_temp.invoke([HumanMessage(content=question)])
    print(f"temperature={temp}: {response.content}")
```

预期输出示例：

```
temperature=0.0: 春天是万物复苏、百花盛开的温暖季节。
temperature=0.5: 春天是大地回暖、生机盎然的美好时节。
temperature=1.0: 春天像一位温柔的画家，用嫩绿和花红重新涂抹了整个世界。
```

**temperature参数的选择策略**：

| 场景 | 推荐值 | 原因 |
|------|--------|------|
| 代码生成 | 0.0-0.2 | 需要确定性输出，减少随机性 |
| 数据提取 | 0.0 | 必须精确，不允许创造性发挥 |
| 创意写作 | 0.7-1.0 | 需要多样性和创造性 |
| 对话聊天 | 0.5-0.7 | 平衡一致性与灵活性 |
| 头脑风暴 | 0.8-1.0 | 最大化创意发散 |

**top_p：核采样（Nucleus Sampling）**

top_p与temperature配合使用，但它作用于**概率分布的尾部截断**。top_p=0.1表示只从概率累积前10%的Token中采样，top_p=1.0表示从所有Token中采样。

```
Token概率排序：[0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.01, 0.01]
top_p=0.8 → 保留前4个Token（累积概率0.90 > 0.80，截断后面的）
top_p=0.5 → 保留前2个Token（累积概率0.65 > 0.50，截断后面的）
```

**一般建议**：不要同时大幅调整temperature和top_p。优先调整temperature，只在需要更精细控制时才调整top_p。OpenAI官方也建议：修改其中一个时，另一个保持默认值。

```python
import os
# 策略一：低temperature + 高top_p → 确定性为主，保留少量随机性
chat_conservative = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.2, top_p=0.95)

# 策略二：高temperature + 低top_p → 创意性为主，排除极端低概率Token
chat_creative = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.9, top_p=0.8)
```

**frequency_penalty与presence_penalty：重复控制的双刃剑**

这两个参数作用于logit层面，在Softmax之前调整原始得分：

- **frequency_penalty**：Token每出现一次，其logit就减去该惩罚值。出现越多，惩罚越大。效果是**降低已出现Token的重复概率**。
- **presence_penalty**：只要Token出现过（无论几次），其logit就减去该惩罚值。效果是**鼓励讨论新话题**。

```
原始logit:    [2.1, 1.5, 1.5, 0.3]
已出现次数:    [3,   1,   0,   0  ]
frequency_penalty=0.5:
调整后logit:  [2.1-1.5, 1.5-0.5, 1.5, 0.3] = [0.6, 1.0, 1.5, 0.3]
                                        ↑ 第三个Token现在概率最高！

presence_penalty=0.5:
调整后logit:  [2.1-0.5, 1.5-0.5, 1.5, 0.3] = [1.6, 1.0, 1.5, 0.3]
```

**注意**：过高的惩罚值（>1.0）可能导致输出不连贯，因为模型被迫避免使用常见的功能词（如"的"、"是"）。在生产环境中，建议从0.3-0.5开始微调。

```python
import os
# 创意写作场景：丰富词汇
chat_varied = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    frequency_penalty=0.8,
    presence_penalty=0.6,
)

# 头脑风暴场景：鼓励新话题
chat_diverse = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    frequency_penalty=0.3,
    presence_penalty=1.0,
)
```

**max_tokens：输出长度控制与成本管理**

```python
import os
# 限制输出长度，避免过长回复浪费Token
chat_short = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), max_tokens=100)

response = chat_short.invoke([HumanMessage(content="请详细介绍Python语言的历史。")])
print(f"输出长度：约{len(response.content)}字符")
```

**Token成本计算**：max_tokens限制的是**输出Token数**，不影响输入Token。一次API调用的成本为：

```
总成本 = 输入Token数 × 输入单价 + 输出Token数 × 输出单价
```

各模型的输入、输出单价随官方调整，以当前官方价格页为准，本书不在正文固化单价；接入前应在成本估算中按实际单价核算。

一个max_tokens=4096的请求，即使模型只输出了100个Token，也只按100个Token计费。max_tokens是**上限**而非下限。

**模型选择指南**

选择模型时需在能力、速度和成本之间权衡。当前一代主力模型可分为旗舰型号、轻量型号与推理型型号三档，主流上下文窗口在40万Token量级，旗舰长上下文型号已达百万Token量级：

| 档位 | 适用场景 | 相对速度 | 相对成本 | 上下文窗口 |
|------|----------|----------|----------|-----------|
| 旗舰型号（GPT-5 / Claude Sonnet 4.x 一代等） | 复杂推理、代码生成、多模态 | 中 | 高 | 40万Token量级 |
| 轻量型号（同系列小尺寸） | 日常对话、简单任务、高并发 | 快 | 低 | 40万Token量级 |
| 长上下文型号 | 长文本处理、复杂分析 | 中 | 中高 | 百万Token量级 |
| 推理型型号 | 复杂推理、数学、编程竞赛 | 慢 | 高 | 视型号而定 |

**API兼容接口的接入**

许多国产模型和第三方服务提供OpenAI兼容的API接口，只需修改`base_url`即可接入：

```python
import os
# 通过OpenAI兼容接口接入DeepSeek
chat = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com/v1",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    temperature=0.7,
)
```

**兼容接口的局限性**：虽然代码与OpenAI完全一致，但兼容接口可能存在以下差异：

1. **参数支持不全**：某些参数（如frequency_penalty）可能被忽略
2. **错误码不同**：速率限制、服务不可用等错误的HTTP状态码可能不一致
3. **流式输出格式差异**：SSE数据格式可能有微小差异，导致流式解析异常
4. **Token计算方式不同**：不同模型使用不同的分词器，相同文本的Token数不同

因此，在生产环境中使用兼容接口时，务必进行充分的集成测试。

### 5.1.5 国产模型集成：ChatTongyi、ChatZhipuAI 与兼容接口接入

LangChain为国产大模型提供了专门的Partner Package，支持模型特有的功能特性。

**通义千问（ChatTongyi）**

```bash
pip install langchain-community dashscope
```

```python
import os
from langchain_community.chat_models import ChatTongyi

chat = ChatTongyi(
    model="qwen-plus",
    dashscope_api_key=os.environ["DASHSCOPE_API_KEY"],
    temperature=0.7,
)

messages = [HumanMessage(content="请用三句话介绍杭州西湖。")]
response = chat.invoke(messages)
print(response.content)
```

通义千问系列模型包括`qwen-turbo`（速度快、成本低）、`qwen-plus`（均衡型）、`qwen-max`（能力最强），可根据场景选择。

**智谱GLM（ChatZhipuAI）**

```bash
pip install langchain-community zhipuai
```

```python
import os
from langchain_community.chat_models import ChatZhipuAI

chat = ChatZhipuAI(
    model="glm-4-plus",
    api_key=os.environ["ZHIPUAI_API_KEY"],
    temperature=0.7,
)

messages = [HumanMessage(content="请解释什么是向量数据库。")]
response = chat.invoke(messages)
print(response.content)
```

**DeepSeek（OpenAI 兼容接口）**

DeepSeek 提供 OpenAI 兼容接口，复用 `langchain-openai` 的 `ChatOpenAI`，只需指定 `base_url`：

```python
import os
from langchain_openai import ChatOpenAI

chat = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com/v1",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    temperature=0.7,
)

messages = [HumanMessage(content="请用Python实现快速排序算法。")]
response = chat.invoke(messages)
print(response.content)
```

DeepSeek在代码生成和数学推理方面表现突出，`deepseek-reasoner`模型支持思维链推理，适合复杂逻辑任务。

**国产模型选型决策树**：

```
你的核心需求是什么？
├── 代码生成/数学推理 → DeepSeek
├── 长文本理解 → 通义千问 qwen-max
├── 多语言场景 → 智谱 GLM-4
├── 成本敏感 → 通义千问 qwen-turbo
└── 数据合规要求 → 优先选择国内部署的模型
```

### 5.1.6 Azure OpenAI接入

企业用户通常通过Azure OpenAI Service使用GPT系列模型，相比直接调用OpenAI API，Azure提供了更好的数据合规保障和区域部署选项。

```python
import os
from langchain_openai import AzureChatOpenAI

chat = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_endpoint="https://your-resource.openai.azure.com/",
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    temperature=0.7,
)

messages = [HumanMessage(content="你好，请介绍一下自己。")]
response = chat.invoke(messages)
print(response.content)
```

Azure OpenAI的关键配置项：

- **azure_deployment**：在Azure门户中创建的模型部署名称，而非模型名称
- **api_version**：Azure OpenAI的API版本号，不同版本支持的功能不同，需查阅Azure文档确认
- **azure_endpoint**：Azure资源的终端节点URL

**Azure与OpenAI直连的对比**

| 维度 | Azure OpenAI | OpenAI直连 |
|------|-------------|------------|
| 数据合规 | 数据留在Azure区域 | 数据经OpenAI处理 |
| 区域部署 | 支持多区域 | 全球统一 |
| 模型可用性 | 需申请开通 | 即时可用 |
| 定价 | Azure定价体系 | OpenAI定价 |
| 私有网络 | 支持VNet集成 | 不支持 |
| 内容过滤 | 内置安全过滤（可配置） | 较宽松 |

### 5.1.7 本地模型集成：ChatOllama、ChatHuggingFace

在数据隐私要求高、网络条件受限或需要降低成本时，本地部署模型是重要选择。

**ChatOllama**

Ollama是目前最便捷的本地模型运行工具，一条命令即可下载和运行模型：

```bash
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
```

```python
from langchain_ollama import ChatOllama

chat = ChatOllama(
    model="qwen2.5:7b",
    temperature=0.7,
    base_url="http://localhost:11434",
)

messages = [HumanMessage(content="请解释什么是机器学习。")]
response = chat.invoke(messages)
print(response.content)
```

**Ollama的内部通信机制**：

Ollama本质上是一个本地HTTP服务器。当你调用`chat.invoke()`时，LangChain通过HTTP请求与Ollama服务通信：

```
LangChain → HTTP POST → http://localhost:11434/api/chat → Ollama服务 → 本地GPU/CPU推理
```

这意味着Ollama可以部署在远程服务器上，只需修改`base_url`即可。在多GPU服务器上部署Ollama，然后从开发机远程调用，是常见的开发模式。

ChatOllama的参数说明：

```python
chat = ChatOllama(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
    temperature=0.7,
    num_predict=512,             # 最大预测Token数（对应max_tokens）
    top_k=40,                    # Top-K采样
    top_p=0.9,                   # Top-P核采样
    repeat_penalty=1.1,          # 重复惩罚
)
```

**ChatHuggingFace**

对于需要更精细控制模型加载的场景，可以使用HuggingFace的本地推理：

```bash
pip install langchain-huggingface transformers torch
```

```python
from langchain_huggingface import ChatHuggingFace
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

model_id = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype="auto",
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
)

llm = HuggingFacePipeline(pipeline=pipe)
chat = ChatHuggingFace(llm=llm)

messages = [HumanMessage(content="请解释什么是深度学习。")]
response = chat.invoke(messages)
print(response.content)
```

**本地模型 vs 云端模型的决策框架**：

| 维度 | 云端模型 | 本地模型 |
|------|----------|----------|
| 初始成本 | 低（按量付费） | 高（GPU硬件） |
| 运营成本 | 随使用量线性增长 | 固定（电费+维护） |
| 数据隐私 | 数据经过第三方 | 数据不出本机 |
| 延迟 | 网络延迟+推理延迟 | 仅推理延迟 |
| 模型能力 | 最强（当前一代云端主力模型） | 受限于硬件（7B-70B） |
| 可用性 | 依赖网络和API服务 | 完全自主可控 |
| 适用阶段 | 原型验证、小规模 | 大规模、高隐私 |

### 5.1.8 流式输出（Streaming）的实现与优化

流式输出是大模型应用的核心体验——用户无需等待完整回复生成，而是逐Token看到输出，大幅降低感知延迟。

**基础流式输出**

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), streaming=True)

for chunk in chat.stream([HumanMessage(content="请写一首关于编程的短诗。")]):
    print(chunk.content, end="", flush=True)
```

**流式输出的底层原理：SSE协议**

流式输出基于SSE（Server-Sent Events）协议实现。理解SSE的工作机制，对于调试流式问题和实现自定义流式处理至关重要：

```
客户端                              服务端
  │                                   │
  │──── POST /v1/chat/completions ───→│
  │     stream: true                  │
  │                                   │
  │←── data: {"choices":[{"delta": ──│  ← 第1个Token
  │     {"content":"代"}}]}           │
  │←── data: {"choices":[{"delta": ──│  ← 第2个Token
  │     {"content":"码"}}]}           │
  │←── data: {"choices":[{"delta": ──│  ← 第3个Token
  │     {"content":"如"}}]}           │
  │←── data: [DONE] ─────────────────│  ← 结束标记
  │                                   │
```

LangChain的`stream()`方法将这些SSE数据块封装为`AIMessageChunk`对象。每个chunk包含一个或多个Token的文本。

**AIMessageChunk的聚合机制**：

流式输出中，每个chunk都是独立的`AIMessageChunk`对象。LangChain支持将多个chunk聚合为完整的`AIMessage`：

```python
full_response = None
for chunk in chat.stream([HumanMessage(content="请解释递归。")]):
    if full_response is None:
        full_response = chunk
    else:
        full_response = full_response + chunk  # AIMessageChunk支持+运算符
    print(chunk.content, end="", flush=True)

print(f"\n完整回复长度: {len(full_response.content)}")
print(f"Token使用量: {full_response.response_metadata.get('token_usage', {})}")
```

**异步流式输出**

在Web应用中，异步流式输出是必须的，避免阻塞事件循环：

```python
import os
import asyncio
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"))

async def stream_response():
    async for chunk in chat.astream([HumanMessage(content="请解释什么是递归。")]):
        print(chunk.content, end="", flush=True)

asyncio.run(stream_response())
```

**流式输出与FastAPI集成**

```python
import os
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

app = FastAPI()
chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"))

@app.get("/chat/stream")
async def chat_stream(question: str):
    async def generate():
        async for chunk in chat.astream([HumanMessage(content=question)]):
            if chunk.content:
                yield f"data: {chunk.content}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
    )
```

**流式输出的性能考量**：

1. **首Token延迟（TTFT）**：从发送请求到收到第一个Token的时间。这是用户感知延迟的关键指标。TTFT主要取决于模型的Prefill阶段速度。
2. **Token生成速率**：每秒生成的Token数。受模型大小、GPU性能和批处理策略影响。
3. **网络开销**：每个SSE数据块都有HTTP帧开销。对于极短的Token（如单个中文字符），网络开销可能占比很高。

### 5.1.9 异步调用（Async）与并发控制

大模型API调用是典型的I/O密集型操作，异步调用可以显著提升吞吐量。同一 Chat Model 对外提供同步、流式、批量与异步四类调用形态，如图 05-5 所示。

```mermaid
flowchart TB
    A["Chat Model 统一接口"] --> B["invoke 同步单次"]
    A --> C["stream 流式逐 Token"]
    A --> D["batch 批量调用"]
    A --> E["ainvoke 异步单次"]
    A --> F["astream 异步流式"]
    A --> G["abatch 异步批量"]
```

<p align="center"><b>图 05-5 同步、流式、批量与异步调用形态</b></p>
<p align="center">同步接口便于顺序脚本，流式接口优化首Token体验，批量接口摊薄请求开销，异步接口在高并发场景下提升吞吐；四类形态共享同一套消息输入与 `AIMessage` 输出契约。</p>

**为什么必须用异步？**

同步调用时，线程在等待API响应期间被阻塞，无法处理其他请求：

```
同步模式（单线程）：
请求1: [等待2s][处理]
请求2:               [等待2s][处理]
请求3:                             [等待2s][处理]
总耗时: ~6s

异步模式（单线程）：
请求1: [等待2s][处理]
请求2: [等待2s][处理]
请求3: [等待2s][处理]
总耗时: ~2s
```

**基础异步调用**

```python
import os
import asyncio
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"))

async def single_call():
    response = await chat.ainvoke([HumanMessage(content="你好")])
    print(response.content)

asyncio.run(single_call())
```

**批量异步调用**

```python
async def batch_call():
    questions = [
        [HumanMessage(content="什么是Python？")],
        [HumanMessage(content="什么是Java？")],
        [HumanMessage(content="什么是Rust？")],
    ]

    responses = await chat.abatch(questions)
    for q, r in zip(questions, responses):
        print(f"问题: {q[0].content}")
        print(f"回答: {r.content}\n")

asyncio.run(batch_call())
```

**并发控制：速率限制的艺术**

大量并发请求可能触发API速率限制（Rate Limit），需要控制并发数。速率限制是API提供商保护基础设施的手段，通常有以下维度：

- **RPM**（Requests Per Minute）：每分钟请求数
- **TPM**（Tokens Per Minute）：每分钟Token数
- **并发连接数**：同时进行的请求数

```python
import os
import asyncio
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), max_retries=3)

async def controlled_concurrent():
    semaphore = asyncio.Semaphore(5)  # 最多5个并发请求

    async def call_with_limit(messages):
        async with semaphore:
            return await chat.ainvoke(messages)

    questions = [
        [HumanMessage(content=f"请用一句话介绍编程语言{i+1}。")]
        for i in range(20)
    ]

    tasks = [call_with_limit(q) for q in questions]
    responses = await asyncio.gather(*tasks)

    for r in responses:
        print(r.content[:50])

asyncio.run(controlled_concurrent())
```

**abatch的并发控制**：

LangChain的`abatch`方法内置了并发控制参数：

```python
# abatch的max_concurrency参数控制并发数
responses = await chat.abatch(questions, config={"max_concurrency": 5})
```

### 5.1.10 模型封装与多模型切换策略

在生产环境中，经常需要根据任务类型、成本预算或可用性动态切换模型。

**模型工厂模式**

```python
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatTongyi
from langchain_ollama import ChatOllama
from enum import Enum
import os

class ModelProvider(Enum):
    OPENAI_PRIMARY = "openai-primary"
    OPENAI_LIGHT = "openai-light"
    TONGYI_QWEN = "qwen-plus"
    OLLAMA_QWEN = "qwen2.5:7b"

def create_chat_model(provider: ModelProvider, **kwargs) -> object:
    models = {
        ModelProvider.OPENAI_PRIMARY: lambda: ChatOpenAI(
            model=os.getenv("OPENAI_MODEL"), temperature=kwargs.get("temperature", 0.7),
        ),
        ModelProvider.OPENAI_LIGHT: lambda: ChatOpenAI(
            model=os.getenv("OPENAI_MODEL"), temperature=kwargs.get("temperature", 0.7),
        ),
        ModelProvider.TONGYI_QWEN: lambda: ChatTongyi(
            model="qwen-plus",
            dashscope_api_key=os.environ["DASHSCOPE_API_KEY"],
            temperature=kwargs.get("temperature", 0.7),
        ),
        ModelProvider.OLLAMA_QWEN: lambda: ChatOllama(
            model="qwen2.5:7b",
            temperature=kwargs.get("temperature", 0.7),
        ),
    }

    if provider not in models:
        raise ValueError(f"不支持的模型提供商: {provider}")

    return models[provider]()

chat = create_chat_model(ModelProvider.OPENAI_PRIMARY, temperature=0.3)
response = chat.invoke([HumanMessage(content="你好")])
print(response.content)
```

**降级策略：with_fallbacks的内部机制**

当主模型不可用时，自动切换到备用模型。`with_fallbacks`的执行逻辑：

```
主模型调用 → 成功？→ 返回结果
              │
              失败（异常）
              │
              备用模型1 → 成功？→ 返回结果
                          │
                          失败
                          │
                          备用模型2 → 成功？→ 返回结果
                                      │
                                      全部失败 → 抛出最后一个异常
```

```python
import os
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

primary_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), max_retries=2)
fallback_model = ChatOllama(model="qwen2.5:7b")

robust_chat = primary_model.with_fallbacks([fallback_model])

response = robust_chat.invoke([HumanMessage(content="你好")])
```

**智能路由：基于任务类型的模型选择**

更高级的模式是根据任务特征自动选择最合适的模型：

```python
import os
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

class ModelRouter:
    """基于任务类型的智能模型路由"""

    def __init__(self):
        self.models = {
            "complex": ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0),
            "simple": ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0),
            "local": ChatOllama(model="qwen2.5:7b", temperature=0.0),
        }

    def classify_task(self, messages: list) -> str:
        """根据消息内容判断任务类型"""
        content = " ".join(m.content for m in messages if hasattr(m, 'content'))

        if any(kw in content for kw in ["代码", "编程", "算法", "调试"]):
            return "complex"
        elif any(kw in content for kw in ["翻译", "总结", "分类"]):
            return "simple"
        else:
            return "local"

    def invoke(self, messages: list):
        task_type = self.classify_task(messages)
        model = self.models[task_type]
        print(f"路由到: {task_type} 模型")
        return model.invoke(messages)

router = ModelRouter()
response = router.invoke([HumanMessage(content="请用Python实现快速排序")])
```

### 5.1.11 模型调用的错误处理与重试

大模型API调用可能因网络超时、速率限制、服务不可用等原因失败，健壮的错误处理是生产环境的基本要求。

**常见错误类型与处理策略**

| 错误类型 | HTTP状态码 | 原因 | 处理策略 |
|----------|-----------|------|----------|
| RateLimitError | 429 | 请求频率超过限制 | 指数退避重试 |
| AuthenticationError | 401 | API密钥无效 | 检查密钥配置，不可重试 |
| TimeoutError | - | 请求超时 | 增大超时时间或重试 |
| ServiceUnavailableError | 503 | 服务端不可用 | 降级到备用模型 |
| BadRequestError | 400 | 请求参数错误 | 检查输入格式，不可重试 |
| InternalServerError | 500 | 服务端内部错误 | 重试 |

**可重试错误 vs 不可重试错误**：

这是生产环境中最关键的区别。对于429（速率限制）和503（服务不可用），重试是合理的；但对于401（认证失败）和400（参数错误），重试只会浪费资源，必须修复根本原因。

**自动重试机制**

```python
import os
from langchain_openai import ChatOpenAI

chat = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    max_retries=3,
    timeout=60,
)
```

LangChain内置的重试策略使用**指数退避**（Exponential Backoff）：

```
第1次重试：等待 1s
第2次重试：等待 2s
第3次重试：等待 4s
```

指数退避的原理是：如果API当前过载，立即重试只会加剧负载。等待时间指数增长，给服务端恢复的窗口。

**自定义错误处理**

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from openai import RateLimitError, APITimeoutError

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"))

def safe_invoke(messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = chat.invoke(messages)
            return response
        except RateLimitError:
            wait_time = 2 ** attempt
            print(f"触发速率限制，{wait_time}秒后重试（第{attempt+1}次）...")
            import time
            time.sleep(wait_time)
        except APITimeoutError:
            print(f"请求超时，正在重试（第{attempt+1}次）...")
        except Exception as e:
            print(f"未知错误: {type(e).__name__}: {e}")
            raise

    raise RuntimeError(f"调用失败，已重试{max_retries}次")

response = safe_invoke([HumanMessage(content="你好")])
```

### 5.1.12 Token计数与成本管理

在生产环境中，Token消耗直接关联成本。缺乏Token管理可能导致意外的巨额账单。

**Token计数的原理**

Token是大模型处理文本的基本单位。不同模型使用不同的分词器（Tokenizer）：

- 当前 OpenAI 系列主流模型使用`cl100k_base`分词器
- 更早的 GPT-3 系列使用`p50k_base`分词器
- 中文文本的Token效率通常低于英文（一个汉字约1-2个Token，一个英文单词约1个Token）

```python
import tiktoken

def count_tokens(text: str, model: str | None = None) -> int:
    """计算文本的Token数；未指定模型时使用通用分词器"""
    encoding = (
        tiktoken.encoding_for_model(model)
        if model else tiktoken.get_encoding("cl100k_base")
    )
    return len(encoding.encode(text))

# 对比中英文的Token效率
chinese_text = "人工智能是计算机科学的一个分支"
english_text = "Artificial intelligence is a branch of computer science"

print(f"中文Token数: {count_tokens(chinese_text)}")   # 约12-15
print(f"英文Token数: {count_tokens(english_text)}")   # 约8-10
```

**成本估算工具**

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"))

response = chat.invoke([HumanMessage(content="你好")])

# 从响应元数据中获取Token使用量
usage = response.response_metadata.get("token_usage", {})
print(f"输入Token: {usage.get('prompt_tokens', 0)}")
print(f"输出Token: {usage.get('completion_tokens', 0)}")
print(f"总Token: {usage.get('total_tokens', 0)}")

# 成本估算：输入、输出单价以当前官方价格页为准，这里先统计 Token 用量
input_tokens = usage.get('prompt_tokens', 0)
output_tokens = usage.get('completion_tokens', 0)
print(f"输入Token: {input_tokens}")
print(f"输出Token: {output_tokens}")
print(f"总Token: {usage.get('total_tokens', 0)}")
```

### 5.1.13 模型回调系统：可观测性的基础设施

LangChain的回调系统（Callback System）是构建可观测性的基础设施，允许你在模型调用的各个生命周期节点插入自定义逻辑。

**回调的生命周期钩子**：

```
on_llm_start     → 模型开始调用
on_llm_new_token → 生成新Token（流式输出时）
on_llm_end       → 模型调用结束
on_llm_error     → 模型调用出错
```

```python
import os
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import time

class TimingCallback(BaseCallbackHandler):
    """计时回调：记录每次模型调用的耗时"""

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.start_time = time.time()
        print(f"[开始调用] 模型: {serialized.get('name', 'unknown')}")

    def on_llm_end(self, response, **kwargs):
        elapsed = time.time() - self.start_time
        print(f"[调用完成] 耗时: {elapsed:.2f}s")

    def on_llm_error(self, error, **kwargs):
        print(f"[调用失败] 错误: {error}")

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"))
response = chat.invoke(
    [HumanMessage(content="你好")],
    config={"callbacks": [TimingCallback()]},
)
```

**回调系统的应用场景**：

1. **日志记录**：记录每次调用的输入、输出、耗时
2. **成本追踪**：累计Token使用量和成本
3. **流式输出处理**：在Web框架中逐Token推送
4. **调试与开发**：打印中间状态，排查问题
5. **指标采集**：上报到Prometheus、Datadog等监控系统

### 5.1.14 多模型对比测试与基准评估

在项目初期，选择合适的模型是关键决策。通过标准化的对比测试，可以客观评估不同模型在特定任务上的表现。

```python
import os
import asyncio
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
import time

models = {
    "云端主力模型": ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0),
    "云端轻量模型": ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0),
    "Qwen2.5-7B": ChatOllama(model="qwen2.5:7b", temperature=0.0),
}

test_questions = [
    "Python中list和tuple的区别是什么？",
    "请解释什么是RESTful API。",
    "请用Python实现二分查找算法。",
]

async def benchmark_model(name, model, questions):
    results = []
    for q in questions:
        start = time.time()
        try:
            response = await model.ainvoke([HumanMessage(content=q)])
            elapsed = time.time() - start
            results.append({
                "question": q[:30],
                "answer_len": len(response.content),
                "latency": round(elapsed, 2),
                "tokens": response.response_metadata.get("token_usage", {}),
                "status": "success",
            })
        except Exception as e:
            results.append({
                "question": q[:30],
                "status": f"error: {type(e).__name__}",
            })
    return name, results

async def run_benchmark():
    tasks = [
        benchmark_model(name, model, test_questions)
        for name, model in models.items()
    ]
    all_results = await asyncio.gather(*tasks)

    for name, results in all_results:
        print(f"\n{'='*50}")
        print(f"模型: {name}")
        print(f"{'='*50}")
        for r in results:
            if r["status"] == "success":
                print(f"  问题: {r['question']}...")
                print(f"  延迟: {r['latency']}s | 回答长度: {r['answer_len']}字")
            else:
                print(f"  问题: {r['question']}... | 状态: {r['status']}")

asyncio.run(run_benchmark())
```

---

## 5.2 LLMs：文本补全模型（Legacy）

### 5.2.1 LLM与Chat Model的区别与适用场景

LangChain中的LLMs接口是早期版本的主要交互方式，以纯文本字符串作为输入和输出。随着对话式模型的普及，Chat Models已成为主流，LLMs接口逐渐被标记为Legacy。

两者的核心区别：

| 维度 | Chat Model | LLM |
|------|-----------|-----|
| 输入格式 | 消息序列（Message列表） | 纯文本字符串 |
| 输出格式 | AIMessage对象 | 纯文本字符串 |
| 对话支持 | 原生支持多轮对话 | 需手动拼接对话历史 |
| 工具调用 | 原生支持function calling | 不支持 |
| 结构化输出 | 原生支持 | 需额外解析 |
| 推荐程度 | **推荐使用** | 遗留接口，不推荐 |

### 5.2.2 何时使用LLM接口

在以下极少数场景中，LLM接口仍有使用价值：

第一，某些旧模型仅提供文本补全接口，不支持对话格式。

第二，需要直接与模型原始文本补全能力交互时（如续写、补全），LLM接口更直观。

第三，维护旧代码时可能遇到LLM接口的调用。

```python
import os
from langchain_openai import OpenAI

llm = OpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.7)

result = llm.invoke("请将以下英文翻译为中文：Hello World")
print(result)
```

**迁移建议**：所有新项目应使用Chat Model接口。

---

## 5.3 Prompt Template：提示词模板

```mermaid
flowchart LR
    S1["定义模板结构"] --> S2["填充变量参数"] --> S3["组装消息列表"] --> S4["调用模型"]
    D1["消息模板与变量占位符"]
    D2["format 注入变量并校验"]
    D3["多角色消息组合为序列"]
    D4["invoke 返回 AIMessage"]
    S1 --- D1
    S2 --- D2
    S3 --- D3
    S4 --- D4
```

<p align="center"><b>图 05-6 Prompt Template 工作流程：从模板结构定义出发，经变量填充与消息组装，调用模型并返回 AIMessage</b></p>

提示词模板是LangChain实现提示词工程化的核心工具。它将提示词从硬编码的字符串转变为可参数化、可复用、可组合的模板，是构建生产级LLM应用的基础设施。

### 5.3.1 为什么需要模板：从硬编码到工程化

考虑以下演进过程：

```python
# 阶段1：硬编码（不可复用，不可参数化）
response = chat.invoke("请将以下英文翻译为中文：Hello World")

# 阶段2：字符串格式化（可参数化，但缺乏验证和组合能力）
prompt = f"请将以下{source_lang}文本翻译为{target_lang}：\n\n{text}"
response = chat.invoke(prompt)

# 阶段3：PromptTemplate（可参数化、可验证、可组合、可序列化）
from langchain_core.prompts import PromptTemplate
template = PromptTemplate.from_template(
    "请将以下{source_lang}文本翻译为{target_lang}：\n\n{text}"
)
```

PromptTemplate相比字符串格式化的核心优势：

1. **变量验证**：自动检测所有占位符，缺少变量时立即报错
2. **部分填充**：支持`partial()`预填充部分变量
3. **Runnable接口**：可在LCEL管道中直接使用
4. **序列化**：支持JSON/YAML格式的导入导出

### 5.3.2 PromptTemplate：基础模板与变量替换

```python
from langchain_core.prompts import PromptTemplate

template = PromptTemplate.from_template(
    "请将以下{source_lang}文本翻译为{target_lang}：\n\n{text}"
)

prompt = template.format(
    source_lang="英文",
    target_lang="中文",
    text="The quick brown fox jumps over the lazy dog."
)
print(prompt)
```

**模板验证**

```python
print(template.input_variables)
# 输出：['source_lang', 'target_lang', 'text']

try:
    template.format(source_lang="英文", target_lang="中文")
except KeyError as e:
    print(f"缺少变量: {e}")
```

**部分变量填充**

使用`partial`方法预填充部分变量，生成新的模板。这在构建模板继承体系时非常有用：

```python
en_to_zh_template = template.partial(source_lang="英文", target_lang="中文")

prompt = en_to_zh_template.format(text="Hello World")
print(prompt)
```

### 5.3.3 ChatPromptTemplate：多角色对话模板

ChatPromptTemplate是面向Chat Model的模板，支持构造包含多种消息类型的消息序列。

```python
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate.from_messages([
    ("system", "你是一位专业的{domain}专家，回答要准确、专业、简洁。"),
    ("human", "请解释{concept}的概念。"),
])

messages = chat_template.format_messages(
    domain="机器学习",
    concept="梯度下降",
)

for msg in messages:
    print(f"[{msg.type}]: {msg.content}")
```

消息元组的第一个元素指定消息类型，支持以下值：

| 元组标识 | 消息类型 | 说明 |
|----------|----------|------|
| `"system"` | SystemMessage | 系统指令 |
| `"human"` / `"user"` | HumanMessage | 用户输入 |
| `"ai"` / `"assistant"` | AIMessage | 模型回复 |
| `("placeholder", "{var}")` | MessagesPlaceholder | 动态消息占位 |

**ChatPromptTemplate的内部转换机制**：

当你调用`format_messages()`时，ChatPromptTemplate内部执行以下步骤：

```
1. 解析from_messages的输入
   - 元组 ("system", "...") → SystemMessagePromptTemplate
   - 元组 ("human", "...") → HumanMessagePromptTemplate
   - MessagesPlaceholder → 保持原样

2. 对每个子模板调用format_messages()
   - 将变量值替换到模板字符串中
   - 构造对应的消息对象

3. 合并所有消息对象为一个列表
```

### 5.3.4 MessagesPlaceholder：动态消息占位

MessagesPlaceholder用于在模板中插入动态数量的消息，最典型的场景是插入对话历史。

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

chat_template = ChatPromptTemplate.from_messages([
    ("system", "你是一位友好的AI助手，请根据对话历史继续对话。"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

chat_history = [
    HumanMessage(content="你好，我叫小明。"),
    AIMessage(content="你好小明！很高兴认识你，有什么我可以帮助你的吗？"),
]

messages = chat_template.format_messages(
    chat_history=chat_history,
    input="你还记得我的名字吗？",
)

for msg in messages:
    print(f"[{msg.type}]: {msg.content}")
```

**optional参数**：当对话历史为空时，MessagesPlaceholder可以设置为可选，避免生成空消息：

```python
MessagesPlaceholder(variable_name="chat_history", optional=True)
```

### 5.3.5 FewShotPromptTemplate：少样本提示模板

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

examples = [
    {"input": "高兴", "output": "开心：表示愉快、喜悦的情感"},
    {"input": "悲伤", "output": "难过：表示伤心、失落的情感"},
    {"input": "愤怒", "output": "生气：表示不满、愤怒的情感"},
]

example_prompt = PromptTemplate.from_template(
    "输入: {input}\n输出: {output}"
)

few_shot_template = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="请根据输入的情感词，输出对应的解释：",
    suffix="输入: {input}\n输出:",
    input_variables=["input"],
)

prompt = few_shot_template.format(input="惊讶")
print(prompt)
```

**动态示例选择：SemanticSimilarityExampleSelector**

当示例数量较多时，可以根据输入相似度动态选择最相关的示例：

```python
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

examples = [
    {"input": "海", "output": "海洋，广阔的水域"},
    {"input": "山", "output": "山脉，高耸的地形"},
    {"input": "河", "output": "河流，流动的水道"},
    {"input": "湖", "output": "湖泊，静止的水域"},
    {"input": "沙漠", "output": "荒漠，干旱的地形"},
    {"input": "森林", "output": "林地，茂密的树木"},
]

selector = SemanticSimilarityExampleSelector.from_examples(
    examples=examples,
    embeddings=OpenAIEmbeddings(),
    vectorstore_cls=FAISS,
    k=2,
)

dynamic_template = FewShotPromptTemplate(
    example_selector=selector,
    example_prompt=example_prompt,
    prefix="请解释以下地理概念：",
    suffix="输入: {input}\n输出:",
    input_variables=["input"],
)

prompt = dynamic_template.format(input="溪")
print(prompt)
```

**SemanticSimilarityExampleSelector的工作原理**：

1. 初始化时，将所有示例的`input`字段通过嵌入模型转换为向量
2. 存入FAISS向量库
3. 查询时，将用户输入也转换为向量
4. 通过向量相似度检索最相关的k个示例

这种设计的巧妙之处在于：**示例选择本身就是一个RAG过程**。它将"哪些示例最相关"这个问题，从人工判断转变为向量检索自动完成。

### 5.3.6 组合式模板：partial 预填与 LCEL 管道组合

早期版本提供过 `PipelinePromptTemplate`，用于把多个子模板串成管道、上一个子模板的输出作为下一个模板的变量。该类已在 LangChain 1.x 中移除，并未迁入 `langchain-classic`；等价能力由两种 v1 原生方式承担：模板的部分绑定（`partial`）与 LCEL 管道组合。

**方式一：`partial` 预填固定变量**

`partial` 可以把一部分变量提前绑定到模板上，后续调用只需传入剩余变量；同一角色模板被复用到多个任务时，不必每次重复填写角色与专长。

```python
from langchain_core.prompts import PromptTemplate

role_template = PromptTemplate.from_template(
    "你是一位{role}，擅长{skill}。"
).partial(role="数据科学家", skill="数据分析和机器学习")

task_template = PromptTemplate.from_template(
    "{role_description}\n\n请完成以下任务：{task}"
)

# 先用角色模板生成角色描述，再作为任务模板的变量传入
role_description = role_template.format()
final_prompt = task_template.format(
    role_description=role_description,
    task="分析给定数据集的趋势并给出预测",
)
print(final_prompt)
```

**方式二：LCEL 管道组合模板、模型与解析器**

组合式模板更常见的形态，是在 LCEL 中把提示词模板、聊天模型与输出解析器用 `|` 串联成一条可复用的链；模板之间通过消息序列与变量传递信息，而不再依赖专门的管道模板类。

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "{role_description}"),
    ("human", "{task}"),
])

# chain = chat_prompt | chat | StrOutputParser()
# result = chain.invoke({
#     "role_description": role_description,
#     "task": "分析给定数据集的趋势并给出预测",
# })
```

需要按示例逐条组装提示词时，可使用 `FewShotPromptTemplate` 或 `FewShotPromptWithTemplates`（二者均在 `langchain_core.prompts` 中提供），把示例模板与指令模板组合为完整提示词。

### 5.3.7 自定义模板：从函数到类

当内置模板无法满足需求时，可以通过函数或类创建自定义模板。

**基于函数的自定义模板**

```python
from langchain_core.runnables import RunnableLambda

def custom_formatter(domain: str, concept: str, level: str = "入门") -> str:
    level_desc = {
        "入门": "请用通俗易懂的语言",
        "进阶": "请包含技术细节和原理",
        "高级": "请深入底层实现和源码分析",
    }
    return f"你是一位{domain}专家。{level_desc.get(level, '')}解释{concept}。"

custom_template = RunnableLambda(
    lambda x: custom_formatter(x["domain"], x["concept"], x.get("level", "入门"))
)

result = custom_template.invoke({
    "domain": "Python",
    "concept": "元类",
    "level": "进阶",
})
print(result)
```

**基于类的自定义模板**

```python
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

class CodeReviewPrompt(BaseModel):
    language: str = "Python"
    focus: str = "all"

    class Config:
        arbitrary_types_allowed = True

    def format(self, code: str) -> list:
        focus_map = {
            "all": "代码质量、性能、安全性、可维护性",
            "security": "安全漏洞和风险",
            "performance": "性能瓶颈和优化建议",
            "style": "代码风格和最佳实践",
        }
        system_msg = SystemMessage(content=(
            f"你是一位资深{self.language}开发者，负责代码审查。"
            f"请重点关注：{focus_map.get(self.focus, '全面审查')}。"
            f"请给出具体的改进建议和修改后的代码。"
        ))
        human_msg = HumanMessage(content=f"请审查以下{self.language}代码：\n\n```\n{code}\n```")
        return [system_msg, human_msg]

review_prompt = CodeReviewPrompt(language="Python", focus="security")
messages = review_prompt.format("password = 'admin123'")
for msg in messages:
    print(f"[{msg.type}]: {msg.content}")
```

---

## 5.4 Output Parser：输出解析器

```mermaid
flowchart TB
    P["Output Parser：文本转结构化数据"]
    P --> Q1["StrOutputParser：提取文本返回纯字符串"]
    P --> Q2["JsonOutputParser：解析 JSON 返回字典"]
    P --> Q3["PydanticOutputParser：校验后返回模型实例"]
    P --> Q4["CommaSeparatedListOutputParser"]
    Q4 --> Q4D["逗号分隔字符串转为列表"]
```

<p align="center"><b>图 05-7 常用 Output Parser 的职责分工：四类解析器分别面向纯文本、JSON 字典、Pydantic 实例与列表输出</b></p>

大模型的原始输出是纯文本字符串，但实际应用通常需要结构化数据。Output Parser负责将模型的文本输出转换为程序可直接使用的数据结构，是Model I/O管道的最后一环。

### 5.4.1 Output Parser的设计哲学：非确定性到确定性的桥梁

LLM的输出本质上是非确定性的文本。Output Parser的核心使命是**将非确定性的文本输出转化为确定性的结构化数据**。这是一个充满挑战的转换，因为：

1. 模型可能不遵循格式要求
2. JSON可能缺少字段或类型错误
3. 输出可能包含格式指令之外的多余文本

LangChain的Output Parser采用**两阶段策略**应对这些挑战：

```
阶段1：预防——通过format_instructions告知模型期望的输出格式
阶段2：修复——解析失败时，通过OutputFixingParser自动修复
```

### 5.4.2 StrOutputParser：纯文本解析

StrOutputParser是最简单的解析器，直接提取AIMessage的文本内容，返回纯字符串。

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"))

chain = chat | StrOutputParser()

result = chain.invoke([HumanMessage(content="你好")])
print(type(result))   # <class 'str'>
print(result)
```

StrOutputParser看似简单，但在LCEL管道中非常重要——它将AIMessage对象转换为纯字符串，使后续组件可以直接处理文本，无需关心消息对象的细节。

### 5.4.3 JsonOutputParser：JSON结构化解析

```python
import os
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class MovieReview(BaseModel):
    movie_name: str = Field(description="电影名称")
    rating: int = Field(description="评分，1-10分")
    summary: str = Field(description="一句话评价")
    pros: list[str] = Field(description="优点列表")
    cons: list[str] = Field(description="缺点列表")

parser = JsonOutputParser(pydantic_object=MovieReview)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位电影评论家。{format_instructions}"),
    ("human", "请评价电影：{movie}"),
])

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

chain = prompt | chat | parser

result = chain.invoke({
    "movie": "星际穿越",
    "format_instructions": parser.get_format_instructions(),
})

print(type(result))   # <class 'dict'>
print(result)
```

**get_format_instructions()的内部机制**：

这个方法将Pydantic模型转换为自然语言的格式指令，注入到提示词中。例如，对于上面的`MovieReview`，生成的格式指令大致为：

```
Please output a valid JSON object conforming to the following schema:
{
    "movie_name": {"type": "string", "description": "电影名称"},
    "rating": {"type": "integer", "description": "评分，1-10分"},
    ...
}
```

这是Output Parser"预防"策略的核心——通过明确的格式指令，大幅提高模型输出合规率。

### 5.4.4 PydanticOutputParser：Pydantic模型解析

PydanticOutputParser与JsonOutputParser类似，但返回的是Pydantic模型实例而非字典，提供更强的类型安全和数据验证。

```python
import os
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Optional

class TechArticle(BaseModel):
    title: str = Field(description="文章标题")
    topic: str = Field(description="主题领域")
    difficulty: str = Field(description="难度等级：入门/进阶/高级")
    key_points: list[str] = Field(description="关键要点列表")
    code_related: bool = Field(description="是否包含代码示例")
    summary: str = Field(description="100字以内的摘要")

parser = PydanticOutputParser(pydantic_object=TechArticle)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位技术文章分析专家。{format_instructions}"),
    ("human", "请分析以下技术文章：\n\n{article}"),
])

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
chain = prompt | chat | parser

article_text = """
LangChain 新版本发布：新增LCEL管道操作符、改进流式输出支持、
优化异步性能。主要更新包括Runnable接口增强、Structured Output
原生支持、以及与LangGraph的深度集成。
"""

result = chain.invoke({
    "article": article_text,
    "format_instructions": parser.get_format_instructions(),
})

print(type(result))         # <class 'TechArticle'>
print(result.title)
print(result.key_points)
```

**PydanticOutputParser vs JsonOutputParser**

| 维度 | PydanticOutputParser | JsonOutputParser |
|------|---------------------|------------------|
| 返回类型 | Pydantic模型实例 | 字典（dict） |
| 类型安全 | 强类型，IDE自动补全 | 弱类型，需手动取值 |
| 数据验证 | 自动验证字段类型和约束 | 不验证 |
| 使用场景 | 需要类型安全的业务逻辑 | 需要灵活处理JSON数据 |

### 5.4.5 CommaSeparatedListOutputParser：列表解析

```python
import os
from langchain_core.output_parsers import CommaSeparatedListOutputParser

parser = CommaSeparatedListOutputParser()

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位{domain}专家。{format_instructions}"),
    ("human", "请列出{count}个{topic}。"),
])

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
chain = prompt | chat | parser

result = chain.invoke({
    "domain": "编程语言",
    "count": "5",
    "topic": "流行的编程语言",
    "format_instructions": parser.get_format_instructions(),
})

print(type(result))   # <class 'list'>
print(result)         # ['Python', 'JavaScript', 'Java', 'Go', 'Rust']
```

### 5.4.6 容错解析：OutputFixingParser与RetryWithErrorOutputParser

当模型输出不符合预期格式时，LangChain提供了两种容错机制：

**OutputFixingParser：轻量修复**

当解析失败时，将原始输出和格式要求发送给模型，让模型修复格式错误：

```python
import os
from langchain_core.output_parsers import PydanticOutputParser
# OutputFixingParser 为历史组件，已迁入 langchain-classic，需单独安装
from langchain_classic.output_parsers import OutputFixingParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class ProductInfo(BaseModel):
    name: str = Field(description="产品名称")
    price: float = Field(description="价格")
    category: str = Field(description="分类")

base_parser = PydanticOutputParser(pydantic_object=ProductInfo)

fixing_parser = OutputFixingParser.from_llm(
    parser=base_parser,
    llm=ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0),
)
```

**RetryWithErrorOutputParser：完整重试**

将原始输出、错误信息和格式要求一起发送给模型，请求重新生成：

```python
import os
# RetryWithErrorOutputParser 为历史组件，已迁入 langchain-classic，需单独安装
from langchain_classic.output_parsers import RetryWithErrorOutputParser

retry_parser = RetryWithErrorOutputParser.from_llm(
    parser=base_parser,
    llm=ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0),
)
```

**两种容错机制的对比**：

| 维度 | OutputFixingParser | RetryWithErrorOutputParser |
|------|-------------------|--------------------------|
| 修复策略 | 仅修复格式错误 | 重新生成完整输出 |
| Token消耗 | 较低（仅修复） | 较高（重新生成） |
| 修复速度 | 较快 | 较慢 |
| 适用场景 | 输出轻微偏离格式 | 输出严重偏离格式 |

### 5.4.7 自定义OutputParser开发

当内置解析器无法满足需求时，可以继承`BaseOutputParser`创建自定义解析器。

```python
from langchain_core.output_parsers import BaseOutputParser
from typing import List

class MarkdownTableParser(BaseOutputParser[List[dict]]):
    """将Markdown表格文本解析为字典列表"""

    def parse(self, text: str) -> List[dict]:
        lines = text.strip().split("\n")
        table_lines = [l.strip() for l in lines if l.strip().startswith("|")]

        if len(table_lines) < 2:
            raise ValueError("未找到有效的Markdown表格")

        headers = [
            h.strip()
            for h in table_lines[0].split("|")
            if h.strip()
        ]

        rows = []
        for line in table_lines[2:]:
            cells = [
                c.strip()
                for c in line.split("|")
                if c.strip()
            ]
            if len(cells) == len(headers):
                rows.append(dict(zip(headers, cells)))

        return rows

    @property
    def _type(self) -> str:
        return "markdown_table_parser"

parser = MarkdownTableParser()

markdown_table = """
| 名称 | 类型 | 描述 |
|------|------|------|
| LangChain | 框架 | LLM应用开发框架 |
| LangGraph | 引擎 | 工作流编排引擎 |
| LangSmith | 平台 | 可观测性平台 |
"""

result = parser.parse(markdown_table)
for row in result:
    print(row)
```

**自定义OutputParser的设计原则**：

1. **防御性编程**：模型输出不可预测，parse方法必须处理各种边界情况
2. **清晰的错误信息**：解析失败时，抛出有意义的异常，便于OutputFixingParser修复
3. **类型注解**：使用泛型参数`BaseOutputParser[T]`明确返回类型

---

## 5.5 Structured Output：结构化输出

```mermaid
flowchart LR
    subgraph RAW["原生 API 方式"]
        R1["OpenAI JSON Mode"]
        R2["OpenAI Structured Outputs"]
        R3["Anthropic Tool Use"]
    end
    subgraph LC["LangChain 封装方式"]
        L1["JsonOutputParser"]
        L2["PydanticOutputParser"]
        L3["with_structured_output"]
    end
    RAW -.-> LC
```

<p align="center"><b>图 05-8 结构化输出两类实现路径对比：原生 API 直接调用模型结构化能力，封装层提供解析器与 with_structured_output</b></p>

Structured Output是LangChain提供的更高级的结构化输出方案，与Output Parser不同，它直接利用模型的原生能力（如Function Calling、JSON Mode）来保证输出格式，可靠性远高于"提示词+解析"的方式。

### 5.5.1 with_structured_output()方法详解

`with_structured_output()`是Chat Model的方法，返回一个新的Runnable，该Runnable保证输出符合指定的结构。

```python
import os
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class BookRecommendation(BaseModel):
    title: str = Field(description="书名")
    author: str = Field(description="作者")
    genre: str = Field(description="类型")
    reason: str = Field(description="推荐理由")
    rating: float = Field(description="评分，1-5分")

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

structured_chat = chat.with_structured_output(BookRecommendation)

result = structured_chat.invoke("请推荐一本科幻小说")

print(type(result))       # <class 'BookRecommendation'>
print(result.title)       # 三体
print(result.author)      # 刘慈欣
print(result.rating)      # 4.8
```

**核心优势**：`with_structured_output()`不需要手动添加格式指令到提示词中，也不需要Output Parser。它利用模型的原生结构化输出能力，可靠性接近100%。

### 5.5.2 基于Function Calling的结构化输出

当模型支持Function Calling（函数调用）时，`with_structured_output()`默认使用此方式实现结构化输出。其原理是将Pydantic模型转换为函数定义，模型通过函数调用返回结构化数据。

```python
import os
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Optional

class Address(BaseModel):
    province: str = Field(description="省份")
    city: str = Field(description="城市")
    district: Optional[str] = Field(default=None, description="区县")
    street: Optional[str] = Field(default=None, description="街道")

class Person(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    address: Address = Field(description="地址")
    hobbies: list[str] = Field(description="爱好列表")

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
structured_chat = chat.with_structured_output(Person)

result = structured_chat.invoke(
    "张三今年28岁，住在浙江省杭州市西湖区文三路，喜欢编程和阅读。"
)

print(result.name)              # 张三
print(result.age)               # 28
print(result.address.province)  # 浙江
print(result.address.city)      # 杭州
print(result.hobbies)           # ['编程', '阅读']
```

**Function Calling的工作原理**：

理解Function Calling的内部机制，对于调试结构化输出问题至关重要：

```
┌──────────────────────────────────────────────────────┐
│ 1. Pydantic模型 → JSON Schema转换                     │
│    Person → {                                         │
│      "type": "object",                               │
│      "properties": {                                 │
│        "name": {"type": "string", "description": ...},│
│        "age": {"type": "integer", "description": ...},│
│        ...                                           │
│      },                                              │
│      "required": ["name", "age", ...]                │
│    }                                                 │
└──────────────────────┬───────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────┐
│ 2. JSON Schema → Function Definition                  │
│    {                                                  │
│      "name": "Person",                               │
│      "description": "个人信息",                        │
│      "parameters": <上述JSON Schema>                  │
│    }                                                  │
└──────────────────────┬───────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────┐
│ 3. 发送API请求（tools参数包含函数定义）                  │
│    POST /v1/chat/completions                          │
│    {                                                  │
│      "messages": [...],                               │
│      "tools": [{"type": "function", "function": ...}] │
│    }                                                  │
└──────────────────────┬───────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────┐
│ 4. 模型返回Function Call（而非文本）                    │
│    {                                                  │
│      "choices": [{                                    │
│        "message": {                                   │
│          "tool_calls": [{                             │
│            "function": {                              │
│              "name": "Person",                        │
│              "arguments": "{\"name\":\"张三\",...}"    │
│            }                                          │
│          }]                                           │
│        }                                              │
│      }]                                               │
│    }                                                  │
└──────────────────────┬───────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────┐
│ 5. LangChain提取arguments → 构造Pydantic实例           │
│    Person(name="张三", age=28, ...)                    │
└──────────────────────────────────────────────────────┘
```

关键洞察：**模型并没有"生成文本"**，而是选择了一个函数并填充了参数。这种机制天然保证了输出结构的正确性，因为模型被约束在函数定义的Schema之内。一次完整的工具调用往返时序如图 05-9 所示。

```mermaid
sequenceDiagram
    participant U as 应用程序
    participant M as Chat Model
    participant T as 工具
    U->>M: 消息列表与工具定义
    M-->>U: 返回 tool_calls 结构化参数
    U->>T: 执行工具并回填结果
    T-->>U: 工具返回结果
    U->>M: 追加 ToolMessage
    M-->>U: 生成最终回复
```

<p align="center"><b>图 05-9 工具调用（tool_calls）的往返时序</b></p>
<p align="center">模型先返回结构化的工具调用参数，应用程序在本地执行工具后把结果封装为 `ToolMessage` 回灌，模型再基于工具结果生成最终回复；工具的执行始终发生在应用程序一侧，模型只负责决策调用与组织答复。</p>

### 5.5.3 基于JSON Mode的结构化输出

对于不支持Function Calling但支持JSON Mode的模型，可以使用JSON Mode实现结构化输出：

```python
import os
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class SentimentResult(BaseModel):
    sentiment: str = Field(description="情感倾向：positive/negative/neutral")
    confidence: float = Field(description="置信度，0-1之间")
    keywords: list[str] = Field(description="关键词列表")

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

structured_chat = chat.with_structured_output(
    SentimentResult,
    method="json_mode",
)

result = structured_chat.invoke("这家餐厅的菜品味道不错，但服务态度有待改善。")
print(result.sentiment)    # neutral
print(result.confidence)   # 0.85
print(result.keywords)     # ['菜品味道不错', '服务态度', '改善']
```

**Function Calling vs JSON Mode**

| 维度 | Function Calling | JSON Mode |
|------|-----------------|-----------|
| 可靠性 | 极高（接近100%） | 高（约95%） |
| 支持模型 | 当前一代主流云端模型 | 支持JSON Mode的模型 |
| 嵌套结构 | 完美支持 | 支持，但可靠性略低 |
| 格式约束 | 严格遵循Schema | 可能偏离Schema |
| 推荐程度 | **首选** | 备选 |

### 5.5.4 Pydantic模型定义与验证

Pydantic模型是Structured Output的核心，良好的模型定义直接影响提取的准确性和可靠性。

**字段类型与约束**

```python
import os
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal
from enum import Enum

class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class IssueReport(BaseModel):
    title: str = Field(
        description="问题标题，不超过50字",
        max_length=50,
    )
    description: str = Field(
        description="问题描述，详细说明问题现象",
        min_length=10,
    )
    priority: Priority = Field(
        description="优先级",
    )
    category: Literal["bug", "feature", "improvement"] = Field(
        description="分类：bug缺陷/feature新功能/improvement改进",
    )
    assignee: Optional[str] = Field(
        default=None,
        description="负责人姓名",
    )
    tags: list[str] = Field(
        description="标签列表，至少1个",
        min_length=1,
    )

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_priority(cls, v):
        if isinstance(v, str):
            return v.lower()
        return v

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
structured_chat = chat.with_structured_output(IssueReport)

result = structured_chat.invoke(
    "用户登录页面在点击提交按钮后没有响应，这是一个高优先级的bug，"
    "需要尽快修复。标签：登录、前端、紧急"
)
print(result.title)       # 用户登录页面提交按钮无响应
print(result.priority)    # Priority.HIGH
print(result.category)    # bug
```

**Pydantic模型定义的最佳实践**：

1. **每个Field必须有description**：模型依赖description理解字段含义，缺少description会导致提取不准确
2. **使用Literal/Enum约束枚举值**：限制模型输出在预定义范围内
3. **使用Optional标注可选字段**：避免模型为不存在的字段编造值
4. **添加field_validator做后处理**：标准化模型输出（如大小写、去空格）
5. **嵌套结构拆分为独立模型**：提高可读性和复用性

### 5.5.5 多层嵌套结构化输出

实际业务中，数据结构往往包含多层嵌套。Pydantic模型天然支持嵌套定义：

```python
import os
from pydantic import BaseModel, Field
from typing import Optional
from langchain_openai import ChatOpenAI

class Author(BaseModel):
    name: str = Field(description="姓名")
    affiliation: Optional[str] = Field(default=None, description="所属机构")

class KeyFinding(BaseModel):
    finding: str = Field(description="发现内容")
    evidence: str = Field(description="支持证据")
    confidence: float = Field(description="置信度，0-1", ge=0, le=1)

class ResearchPaper(BaseModel):
    title: str = Field(description="论文标题")
    authors: list[Author] = Field(description="作者列表")
    abstract_summary: str = Field(description="摘要总结，100字以内")
    key_findings: list[KeyFinding] = Field(description="关键发现列表")
    methodology: str = Field(description="研究方法")
    limitations: list[str] = Field(description="局限性列表")
    future_work: Optional[str] = Field(default=None, description="未来工作方向")

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
structured_chat = chat.with_structured_output(ResearchPaper)

paper_text = """
Attention Is All You Need
作者：Ashish Vaswani (Google Brain), Noam Shazeer (Google Brain)
摘要：我们提出了一种新的简单网络架构——Transformer，完全基于注意力机制，
摒弃了循环和卷积。该模型在机器翻译任务上达到了新的最优水平...
"""

result = structured_chat.invoke(f"请分析以下论文：\n{paper_text}")
print(result.title)
for author in result.authors:
    print(f"  作者: {author.name}, 机构: {author.affiliation}")
for finding in result.key_findings:
    print(f"  发现: {finding.finding} (置信度: {finding.confidence})")
```

### 5.5.6 结构化输出的错误处理与降级

结构化输出并非万无一失，网络问题、模型能力不足、复杂结构都可能导致失败。

```python
import os
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, ValidationError
from langchain_core.output_parsers import PydanticOutputParser
# OutputFixingParser 为历史组件，已迁入 langchain-classic，需单独安装
from langchain_classic.output_parsers import OutputFixingParser

class SimpleInfo(BaseModel):
    name: str = Field(description="名称")
    value: str = Field(description="值")

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

# 方案一：try-except捕获解析错误
try:
    structured_chat = chat.with_structured_output(SimpleInfo)
    result = structured_chat.invoke("提取信息：产品型号X200，价格3999元")
except ValidationError as e:
    print(f"数据验证失败: {e}")
except Exception as e:
    print(f"其他错误: {e}")

# 方案二：降级到OutputFixingParser
base_parser = PydanticOutputParser(pydantic_object=SimpleInfo)
fixing_parser = OutputFixingParser.from_llm(
    parser=base_parser,
    llm=ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0),
)

# 方案三：多级降级策略
def robust_extract(text: str) -> dict:
    """带降级的结构化提取"""
    try:
        structured_chat = chat.with_structured_output(SimpleInfo)
        result = structured_chat.invoke(text)
        return result.model_dump()
    except Exception:
        try:
            from langchain_core.output_parsers import JsonOutputParser
            from langchain_core.prompts import ChatPromptTemplate
            parser = JsonOutputParser(pydantic_object=SimpleInfo)
            prompt = ChatPromptTemplate.from_messages([
                ("system", "请从文本中提取信息。{format_instructions}"),
                ("human", "{text}"),
            ])
            chain = prompt | chat | parser
            return chain.invoke({
                "text": text,
                "format_instructions": parser.get_format_instructions(),
            })
        except Exception:
            return {"name": "", "value": ""}
```

### 5.5.7 Output Parser vs Structured Output：技术选型决策

这是开发者在实际项目中必须做出的关键决策。以下是完整的对比分析：

| 维度 | Output Parser | Structured Output |
|------|--------------|-------------------|
| 工作原理 | 提示词指令 + 文本解析 | 模型原生能力（Function Calling/JSON Mode） |
| 可靠性 | 70-90%（取决于模型和Schema复杂度） | 95-100% |
| 模型兼容性 | 所有模型 | 仅支持Function Calling或JSON Mode的模型 |
| Token消耗 | 较高（format_instructions占Token） | 较低（Schema通过API参数传递，不占输入Token） |
| 嵌套结构支持 | 有限（复杂嵌套容易出错） | 完美支持 |
| 流式输出 | 支持 | 部分支持（取决于模型） |
| 自定义格式 | 灵活（自定义Parser） | 受限于JSON Schema |

**选型建议**：

- **首选with_structured_output**：如果模型支持Function Calling，这是最可靠的方案
- **Output Parser作为备选**：对于不支持Function Calling的模型，或需要自定义格式时使用
- **多级降级**：生产环境中，建议with_structured_output → JsonOutputParser → 手动解析

---

## 5.6 LCEL实战：组合Model I/O

```mermaid
flowchart LR
    A["Prompt Template：模板渲染与消息构建"] --> B["Chat Model：模型调用与流式异步处理"]
    B --> C["Output Parser：结构化解析与类型验证"]
    C --> D["LCEL 管道：invoke / stream / batch 生产级应用"]
```

<p align="center"><b>图 05-10 LCEL 组合 Model I/O 的完整管道：三大组件经管道操作符串联，对外提供 invoke、stream、batch 调用形态</b></p>

LCEL（LangChain Expression Language）是LangChain的声明式链构建语法，通过管道操作符`|`将多个Runnable组件串联为处理管道。本节将前面学到的Chat Model、Prompt Template、Output Parser三大组件用LCEL组合为完整的端到端管道。

### 5.6.1 用LCEL构建完整的输入-处理-输出管道

一个完整的Model I/O管道包含三个阶段：输入格式化（Prompt Template）→ 模型调用（Chat Model）→ 输出解析（Output Parser）。

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位{role}，请用专业但易懂的语言回答问题。"),
    ("human", "{question}"),
])

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.7)

parser = StrOutputParser()

chain = prompt | chat | parser

result = chain.invoke({
    "role": "Python编程专家",
    "question": "什么是列表推导式？请举例说明。",
})

print(result)
```

LCEL管道的执行流程：

```
1. prompt接收字典输入，格式化为消息列表
2. chat接收消息列表，调用大模型，返回AIMessage
3. parser接收AIMessage，提取文本内容，返回字符串
```

### 5.6.2 管道操作符（|）详解与底层原理

管道操作符`|`是LCEL的核心语法糖，其底层实现是`RunnableSequence`：

```python
from langchain_core.runnables import RunnableSequence

# 以下两种写法完全等价
chain_a = prompt | chat | parser

chain_b = RunnableSequence(
    first=prompt,
    middle=[chat],
    last=parser,
)
```

`|`操作符的规则：

- `Runnable | Runnable` → `RunnableSequence`（顺序链）
- `Runnable | dict` → `RunnableParallel`（并行链，dict的值都是Runnable）
- `Runnable | function` → 自动包装为`RunnableLambda`

```python
def uppercase(text: str) -> str:
    return text.upper()

chain = prompt | chat | parser | uppercase
# 等价于
from langchain_core.runnables import RunnableLambda
chain = prompt | chat | parser | RunnableLambda(uppercase)
```

**管道操作符的设计哲学**：

LCEL借鉴了Unix管道（`|`）的设计思想：每个组件只做一件事，通过管道组合实现复杂功能。这种设计的优势在于：

1. **可组合性**：任意Runnable都可以通过`|`连接
2. **可替换性**：替换管道中的某个组件不影响其他组件
3. **可测试性**：每个组件可以独立测试

### 5.6.3 RunnableParallel与RunnableSequence

**RunnableSequence：顺序执行**

RunnableSequence是最常见的管道类型，组件按顺序依次执行，前一个的输出作为后一个的输入。

```python
from langchain_core.runnables import RunnableSequence

chain = prompt | chat | parser

chain = RunnableSequence(first=prompt, middle=[chat], last=parser)
```

**RunnableParallel：并行执行**

RunnableParallel允许多个组件同时执行，每个组件接收相同的输入，输出合并为字典。

```python
import os
from langchain_core.runnables import RunnableParallel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

translate_prompt = ChatPromptTemplate.from_template(
    "将以下文本翻译为英文：{text}"
)
summarize_prompt = ChatPromptTemplate.from_template(
    "用一句话总结以下文本：{text}"
)

chain = RunnableParallel(
    translation=translate_prompt | chat | StrOutputParser(),
    summary=summarize_prompt | chat | StrOutputParser(),
)

result = chain.invoke({"text": "LangChain是一个用于开发由大语言模型驱动的应用程序的框架。"})
print(result["translation"])
print(result["summary"])
```

### 5.6.4 RunnableLambda：自定义逻辑嵌入

RunnableLambda将任意Python函数包装为Runnable，允许在LCEL管道中插入自定义逻辑。

```python
import os
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

def add_timestamp(text: str) -> str:
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"[{timestamp}]\n{text}"

def count_words(text: str) -> dict:
    return {
        "text": text,
        "word_count": len(text),
        "char_count": len(text.replace(" ", "")),
    }

prompt = ChatPromptTemplate.from_template("请解释{concept}的概念。")

chain = (
    prompt
    | chat
    | StrOutputParser()
    | RunnableLambda(add_timestamp)
    | RunnableLambda(count_words)
)

result = chain.invoke({"concept": "机器学习"})
print(result["text"][:100])
print(f"字数: {result['word_count']}")
```

### 5.6.5 RunnablePassthrough与RunnablePick：数据透传与选择

**RunnablePassthrough：透传输入**

RunnablePassthrough将输入原样传递到输出，常用于在并行管道中保留原始输入。

```python
import os
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

explanation_prompt = ChatPromptTemplate.from_template(
    "请用简单的话解释：{concept}"
)

chain = RunnableParallel(
    original=RunnablePassthrough(),
    explanation=explanation_prompt | chat | StrOutputParser(),
)

result = chain.invoke({"concept": "量子计算"})
print(f"原始输入: {result['original']}")
print(f"解释: {result['explanation']}")
```

**RunnablePassthrough.assign：追加字段**

`RunnablePassthrough.assign()`在保留原始输入的同时，追加新的计算字段：

```python
from langchain_core.runnables import RunnablePassthrough

chain = RunnablePassthrough.assign(
    explanation=explanation_prompt | chat | StrOutputParser(),
)

result = chain.invoke({"concept": "量子计算"})
print(result["concept"])       # 量子计算（原始输入保留）
print(result["explanation"])   # 模型生成的解释（追加字段）
```

**RunnablePick：选择特定字段**

```python
from langchain_core.runnables import RunnablePick

chain = RunnablePick("concept")

result = chain.invoke({"concept": "量子计算", "level": "入门"})
print(result)  # 量子计算

full_chain = (
    RunnablePick("concept")
    | explanation_prompt
    | chat
    | StrOutputParser()
)

result = full_chain.invoke({"concept": "量子计算", "level": "入门"})
print(result)
```

### 5.6.6 链的批处理（Batch）与流式（Stream）

LCEL管道天然支持批处理和流式操作，无需额外配置。

**批处理**

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

prompt = ChatPromptTemplate.from_template(
    "请用一句话解释：{concept}"
)

chain = prompt | chat | StrOutputParser()

batch_inputs = [
    {"concept": "机器学习"},
    {"concept": "深度学习"},
    {"concept": "强化学习"},
]

results = chain.batch(batch_inputs)
for inp, res in zip(batch_inputs, results):
    print(f"{inp['concept']}: {res}")
```

**流式输出**

```python
for chunk in chain.stream({"concept": "神经网络"}):
    print(chunk, end="", flush=True)
print()
```

**异步批处理与流式**

```python
import asyncio

async def async_operations():
    results = await chain.abatch(batch_inputs)

    async for chunk in chain.astream({"concept": "自然语言处理"}):
        print(chunk, end="", flush=True)

asyncio.run(async_operations())
```

### 5.6.7 LCEL管道的完整实战：多步骤推理链

将前面学到的所有组件组合为一个完整的多步骤推理链：

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from pydantic import BaseModel, Field

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

# 步骤1：分析输入问题
class QuestionAnalysis(BaseModel):
    topic: str = Field(description="问题主题")
    difficulty: str = Field(description="难度等级：简单/中等/困难")
    requires_code: bool = Field(description="是否需要代码示例")

analysis_chain = chat.with_structured_output(QuestionAnalysis)

# 步骤2：生成回答
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位{difficulty}级别的技术专家。"),
    ("human", "请回答以下关于{topic}的问题：{question}"),
])

answer_chain = answer_prompt | chat | StrOutputParser()

# 步骤3：组合为完整管道
def format_analysis(analysis_dict):
    return {
        "difficulty": analysis_dict["analysis"].difficulty,
        "topic": analysis_dict["analysis"].topic,
        "question": analysis_dict["question"],
    }

full_chain = (
    RunnableParallel(
        analysis=analysis_chain,
        question=RunnablePassthrough(),
    )
    | RunnableLambda(format_analysis)
    | answer_chain
)

result = full_chain.invoke("什么是Python的GIL？它对多线程有什么影响？")
print(result)
```

---

![一图看懂：Model I/O 的消息体系与结构化输出](../assets/knowledge/ch05-model-io.png)

<p align="center"><b>图 05-12 Model I/O：消息体系与结构化输出</b></p>

## 5.7 本章小结与避坑指南

```mermaid
flowchart TB
    T["Model I/O 完整管道"]
    subgraph P["五大支柱"]
        P1["Chat Models 统一接口：BaseChatModel 抽象与多模型切换"]
        P2["Prompt Template 模板化：变量化设计与动态注入"]
        P3["Output Parser 结构化解析：文本转结构化数据"]
        P4["Structured Output 精确控制：Schema 定义与类型验证"]
        P5["LCEL 管道组合：声明式输入-处理-输出"]
    end
    B["langchain-core Runnable 接口"]
    T --> P
    P --> B
```

<p align="center"><b>图 05-11 Model I/O 五大支柱回顾：五大组件统一构建在 langchain-core 的 Runnable 接口之上</b></p>

### 核心要点回顾

本章系统讲解了LangChain Model I/O模块的三大核心组件及其组合方式：

**Chat Models**是Model I/O的核心入口，提供了统一的`invoke/stream/batch`接口，支持OpenAI、国产模型、本地模型等多种后端。关键要点包括：temperature控制随机性、流式输出降低感知延迟、异步调用提升吞吐量、with_fallbacks实现降级策略。

**Prompt Template**实现了提示词的工程化管理。PromptTemplate处理单轮文本模板，ChatPromptTemplate处理多角色对话模板，MessagesPlaceholder实现对话历史的动态注入，FewShotPromptTemplate支持少样本提示。

**Output Parser与Structured Output**解决了模型输出的结构化问题。Output Parser通过"提示词+解析"的方式工作，适用于所有模型；Structured Output通过Function Calling或JSON Mode直接获取结构化数据，可靠性更高，是首选方案。

**LCEL管道**通过`|`操作符将三大组件组合为声明式管道，支持顺序执行、并行执行、自定义逻辑嵌入、数据透传与选择，以及批处理和流式操作。

### 关键概念速查
| 概念 | 说明 | 核心API |
|------|------|---------|
| Chat Model | 对话式模型接口 | `ChatOpenAI`, `ChatOllama` |
| LLM | 文本补全接口（Legacy） | `OpenAI` |
| PromptTemplate | 文本提示词模板 | `PromptTemplate.from_template()` |
| ChatPromptTemplate | 对话提示词模板 | `ChatPromptTemplate.from_messages()` |
| MessagesPlaceholder | 动态消息占位 | `MessagesPlaceholder(variable_name=)` |
| StrOutputParser | 纯文本解析 | `StrOutputParser()` |
| JsonOutputParser | JSON解析 | `JsonOutputParser(pydantic_object=)` |
| PydanticOutputParser | Pydantic模型解析 | `PydanticOutputParser(pydantic_object=)` |
| Structured Output | 结构化输出 | `chat.with_structured_output(schema)` |
| LCEL | 声明式链构建 | `prompt \| chat \| parser` |
| RunnableParallel | 并行执行 | `RunnableParallel(a=..., b=...)` |
| RunnablePassthrough | 数据透传 | `RunnablePassthrough()` |

### 常见误区与避坑指南
| 误区 | 正确做法 |
|------|----------|
| 所有场景都用temperature=0.7 | 代码生成/数据提取用0.0，创意写作用0.7-1.0 |
| 使用LLM接口而非Chat Model | 新项目统一使用Chat Model接口 |
| 硬编码提示词字符串 | 使用PromptTemplate实现参数化和复用 |
| 手动解析模型输出为JSON | 优先使用`with_structured_output()`，其次用Output Parser |
| 忽略流式输出的用户体验 | 对话类应用必须实现流式输出 |
| 同步调用阻塞主线程 | Web应用中使用异步调用（ainvoke/astream） |
| 不处理API调用错误 | 必须设置max_retries和timeout，配合with_fallbacks降级 |
| Pydantic模型字段缺少description | 每个Field必须写description，模型依赖它理解字段含义 |
| 在LCEL管道中直接使用Python函数 | 用RunnableLambda包装，或利用`|`的自动包装 |
| 忽略Token消耗和成本 | 设置max_tokens限制输出长度，选择合适的模型 |
| JsonOutputParser和with_structured_output混用 | 优先使用with_structured_output，可靠性更高 |
| 批量调用不控制并发数 | 使用asyncio.Semaphore或abatch的max_concurrency参数 |
| temperature=0期望完全确定性 | temperature=0仍有微小随机性，需应用层缓存保证确定性 |
| 不区分可重试和不可重试错误 | 429/503可重试，401/400不可重试 |
