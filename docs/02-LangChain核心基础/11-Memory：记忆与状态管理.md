# 第11章 Memory：记忆与状态管理

> **章节概述**：大模型天生是无状态的——每次调用都是一次"失忆"的推理。真实应用要求系统具备记忆能力：记住用户说过的话、保持多轮对话连贯、跨会话积累长期知识。本章以 LangChain 1.x / LangGraph 1.x 的 v1 记忆体系为主线：短期记忆由 Checkpointer 配合 `thread_id` 承载，上下文压缩由 `SummarizationMiddleware` 完成，长期记忆由 `Store` 与命名空间隔离承载；同时保留一节对照早期的 Legacy Memory 方案，帮助读者理解演进脉络、维护历史项目。本章还会讨论三类记忆策略的选型决策、多用户会话隔离与生产环境的遗忘、更新与清理机制。
>
> **前置知识**：第5章 Model I/O（Chat Model、消息类型）、第6章 提示词工程、第12章 Chains 与 LCEL
>
> **学习目标**：
> - 理解大模型无状态特性与对话连续性需求之间的矛盾
> - 掌握 v1 短期记忆：`create_agent` + Checkpointer + `thread_id` 的用法与原理
> - 掌握上下文压缩中间件 `SummarizationMiddleware` 的配置与适用边界
> - 掌握长期记忆 `Store` 的写入、检索与命名空间隔离
> - 能够在完整历史、摘要压缩、向量召回三类策略之间做出合理选型
> - 了解 Legacy Memory 的历史定位、迁移路径与多用户会话管理实践

---

## 11.1 为什么需要记忆

### 11.1.1 大模型的无状态特性与对话连续性需求

大语言模型的推理过程是无状态的（Stateless）。每一次 API 调用，模型都从零开始——它不知道上一轮说了什么，也不知道之前讨论过什么话题。模型的"记忆"完全依赖于调用时传入的上下文（Context）。

这就是**无状态问题**：模型本身不保存任何状态，每次调用相互独立。要实现连续对话，必须在每次调用时把历史对话作为上下文传入；记忆管理因此成为应用层必须承担的职责。

**对话连续性需求**在真实应用中无处不在：

| 场景 | 记忆需求 | 缺失记忆的后果 |
|------|----------|----------------|
| 客服对话 | 记住用户问题、已提供的解决方案 | 用户重复描述问题，体验极差 |
| 编程助手 | 记住项目上下文、代码风格偏好 | 每次都要重新解释项目背景 |
| 教育辅导 | 记住学生水平、已学知识点 | 重复教学或跳过基础 |
| 个人助理 | 记住用户习惯、日程、偏好 | 无法提供个性化服务 |

### 11.1.2 对话记忆的类型：短期记忆与长期记忆

借鉴认知科学的分类，大模型应用的记忆同样分为两个层次：

**短期记忆（Short-term Memory）**：当前对话会话中的上下文信息，通常以对话消息列表的形式存在。短期记忆的生命周期与一次会话绑定，会话结束后即不再被主动取用。

**长期记忆（Long-term Memory）**：跨会话持久化的知识，包括用户偏好、历史交互摘要、积累的事实知识等。长期记忆的生命周期跨越多次会话，甚至长期保存。

**两类记忆的对比**：

| 维度 | 短期记忆 | 长期记忆 |
|------|----------|----------|
| 生命周期 | 单次会话 | 跨会话持久化 |
| 存储形式 | 对话消息列表 | Store、向量数据库、知识图谱或摘要记录 |
| 访问方式 | 顺序读取，随会话一并传入 | 按标识读取或按语义检索 |
| 容量限制 | 受上下文窗口长度约束 | 受存储系统容量约束 |
| 更新频率 | 每轮对话更新 | 低频更新 |
| v1 典型实现 | Checkpointer 配合 `thread_id` | `Store` 或应用层向量检索 |

### 11.1.3 记忆的挑战：上下文窗口限制与信息遗忘

实现记忆并非简单地把所有历史对话塞入上下文，而是面临三大核心挑战：

**挑战一：上下文窗口限制**

每个模型都有上下文窗口长度的上限（Token Limit）。当前主流模型的上下文窗口已进入 40 万 Token 量级，部分旗舰长上下文型号达到百万 Token 量级；而早期模型仅 4K–8K。对话历史越长，消耗的 Token 越多、成本越高，且可能超出窗口限制，导致早期消息被截断。

**挑战二：信息遗忘与干扰**

即使上下文窗口足够大，过多的历史信息也会导致模型"注意力稀释"——模型难以从冗长的历史中准确提取关键信息，出现"中间信息遗忘"（Lost in the Middle）现象：位于上下文首尾的内容更容易被注意到，中段内容容易被忽略。

**挑战三：记忆的时效性与一致性**

并非所有历史信息都有同等价值。过时的信息可能误导模型，前后矛盾的信息可能导致不一致的输出。如何判断哪些信息应该保留、哪些应该遗忘，是记忆管理的核心难题；长期记忆还需要处理信息更新与冲突消解。

---

## 11.2 v1 记忆体系（本书主线）

LangChain 1.x / LangGraph 1.x 的记忆能力围绕智能体运行时展开：执行过程中的状态由 Checkpointer 按会话保存，跨会话知识由 `Store` 承载，长上下文的压缩由中间件完成。三者分工明确，是新项目应采用的主线写法。

```mermaid
flowchart TB
    subgraph APP["应用层"]
        U["用户多轮对话"]
    end
    subgraph RT["智能体运行时"]
        AG["create_agent 执行骨架"]
        MW["SummarizationMiddleware 上下文压缩"]
    end
    subgraph MEM["记忆存储层"]
        CP["Checkpointer 短期会话状态"]
        ST["Store 跨会话长期记忆"]
    end
    U --> AG
    AG --> MW
    MW --> CP
    AG --> ST
    CP -->|"thread_id 隔离"| AG
    ST -->|"namespace 隔离"| AG
```

<p align="center"><b>图 11-1 v1 记忆体系分层</b></p>

### 11.2.1 短期记忆：Checkpointer 与 `thread_id`

短期记忆解决的是"同一段对话内上下文连续"的问题。在 v1 体系中，智能体的每一步状态（核心是消息列表）都会被 Checkpointer 落盘；调用时通过 `config` 传入 `thread_id`，运行时据此找回对应会话的历史状态。

**基本用法**：

```python
import os

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

# 模型名从环境变量 OPENAI_MODEL 读取，配置方式见 0.5 节
model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

agent = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个有帮助的助手，请用中文简洁回答。",
    # 短期记忆：按 thread_id 保存会话状态
    checkpointer=InMemorySaver(),
)

# 同一个 thread_id 即为同一段会话；不同 thread_id 之间互不可见
config = {"configurable": {"thread_id": "user-001:session-001"}}

# 第一轮对话
result1 = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫张三，是一名 Python 开发者。"}]},
    config=config,
)
print(result1["messages"][-1].content)

# 第二轮对话：运行时自动找回上一轮消息，模型可以记住前面的信息
result2 = agent.invoke(
    {"messages": [{"role": "user", "content": "你还记得我的名字和职业吗？"}]},
    config=config,
)
print(result2["messages"][-1].content)
```

**工作原理**：

1. 首次以某个 `thread_id` 调用时，Checkpointer 中没有对应记录，状态从空消息列表开始构建。
2. 每一轮执行结束后，运行时把最新的消息列表写入该 `thread_id` 对应的检查点。
3. 下一轮调用时，运行时按 `thread_id` 读出检查点，把历史消息连同新的用户消息一起交给模型。
4. 更换 `thread_id` 即开启一段全新会话，两条会话的消息互不干扰。

**持久化选型**：`InMemorySaver` 仅用于开发与测试，进程重启后记录即丢失。生产环境应使用持久化的 Checkpointer 实现（如基于 Postgres、Redis 的检查点存储，由 `langgraph-checkpoint` 生态提供），使会话状态在多实例部署与服务重启后仍然可恢复。

### 11.2.2 上下文压缩：`SummarizationMiddleware`

长对话直接堆积消息会快速逼近上下文窗口上限。v1 的正统做法是使用 `SummarizationMiddleware` 中间件：当消息总量达到触发阈值时，自动调用模型把较早的历史压缩为摘要，只保留摘要与最近若干条原始消息。它是早期 `ConversationSummaryMemory`、`ConversationSummaryBufferMemory` 在 v1 体系中的对应能力。

**基本用法**：

```python
import os

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

agent = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个有帮助的助手，请用中文简洁回答。",
    checkpointer=InMemorySaver(),
    middleware=[
        # 上下文达到 4000 Token 时触发摘要，压缩后保留最近 20 条消息
        SummarizationMiddleware(
            model=os.getenv("OPENAI_MODEL"),
            trigger=("tokens", 4000),
            keep=("messages", 20),
        ),
    ],
)

config = {"configurable": {"thread_id": "user-001:session-001"}}
result = agent.invoke(
    {"messages": [{"role": "user", "content": "帮我整理一下这个项目的背景。"}]},
    config=config,
)
print(result["messages"][-1].content)
```

**参数取舍**：

- `trigger`：压缩触发条件。按 Token 计数适合控制成本；按消息条数触发则实现简单，但长消息场景下可能失真。阈值应结合模型窗口、单次回答长度与预留生成空间综合设定，不能贴着窗口上限设置。
- `keep`：压缩后保留的近期原始消息数量。保留越多，近期细节越完整，但 Token 节省越少；保留过少，可能丢掉刚讨论的关键约束。
- 压缩本身是一次额外的模型调用，会增加延迟与成本；摘要质量依赖模型能力，且存在信息损失与累积误差，关键事实信息不宜只依赖摘要保留。

### 11.2.3 长期记忆：`Store`、命名空间与多用户隔离

短期记忆绑定单次会话，而用户偏好、长期事实、跨会话结论需要在多次对话之间持续存在。v1 提供 `Store` 作为长期记忆的键值存储，通过**命名空间（namespace）**组织数据，并在智能体创建时通过 `store=` 接入。

**基本用法**：

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()

# 命名空间按用户与类别划分，例如 (user_id, 记忆类别)
namespace = ("user-001", "profile")

# 写入一条长期记忆
store.put(
    namespace,
    "preference",
    {"value": "偏好使用中文回答，回答要简洁", "updated_at": "2026-12-01"},
)

# 按命名空间与键读取
item = store.get(namespace, "preference")
print(item.value)

# 检索某命名空间下的全部记忆
results = store.search(namespace)
for record in results:
    print(record.key, record.value)
```

**接入智能体**：

```python
agent = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个有帮助的助手，请结合用户偏好回答。",
    checkpointer=InMemorySaver(),
    store=store,
)
```

**设计要点**：

- `Store` 与 Checkpointer 分工不同：Checkpointer 保存会话内的消息序列，`Store` 保存跨会话的结构化知识；二者可以同时存在。
- 长期记忆适合保存稳定、复用价值高的信息，如用户职业、常用语气、项目背景结论；易变的临时状态不应放入长期记忆。
- 当记忆规模很大、需要按语义而非按键名取用时，可以在工具或应用层结合向量库实现召回式长期记忆：先检索相关历史片段，再注入当前上下文。
- 长期记忆同样需要更新与淘汰机制，详见 11.5.3 节。

**多用户会话隔离**：多用户场景下，必须保证不同用户的会话数据严格隔离，防止信息泄露。隔离在两个层面同时进行：短期记忆靠 `thread_id` 区分会话，长期记忆靠命名空间首段的用户标识区分归属。

```python
import uuid

def generate_thread_id(user_id: str, conversation_id: str | None = None) -> str:
    """生成会话标识，格式为 {user_id}:{conversation_id}

    - user_id：用户唯一标识，保证跨用户隔离
    - conversation_id：对话唯一标识，同一用户可存在多个并行对话
    """
    if conversation_id is None:
        conversation_id = str(uuid.uuid4())[:8]
    return f"{user_id}:{conversation_id}"

# 同一用户的两段不同对话
thread_a = generate_thread_id("user-001")
thread_b = generate_thread_id("user-001")
# 另一用户的对话，标识首段不同
thread_c = generate_thread_id("user-002")
```

隔离规则如下：同一用户的不同对话使用不同 `thread_id`，避免把无关话题混入同一段上下文；长期记忆的命名空间以 `user_id` 为首段，读写长期记忆时必须从当前请求的用户标识推导命名空间，不能接受前端直接传入的命名空间字符串，否则存在越权读取风险；检索长期记忆时，条件中必须带上用户标识，缺失隔离条件的全局检索在多用户系统中属于安全缺陷。

---

## 11.3 三类记忆的选型决策

完整历史、摘要压缩、向量召回是三种最基本的记忆策略。它们不是互斥关系，而是按会话长度、信息用途与存储规模分层组合。

| 记忆策略 | 适用条件 | 成本 | 失效场景 |
|----------|----------|------|----------|
| 完整历史（Checkpointer 全量消息） | 会话轮数少、需要逐字追溯对话细节 | Token 消耗随轮数线性增长 | 长对话超出窗口、中段信息被注意力稀释 |
| 摘要压缩（`SummarizationMiddleware`） | 长会话、只需保留核心语义与近期细节 | 每次压缩产生额外模型调用 | 摘要丢失细节、多轮压缩后累积误差 |
| 向量检索召回（`Store` 或向量库） | 跨会话积累的海量记忆、按语义按需取用 | 嵌入计算与检索开销 | 时序关系丢失、检索到不相关记忆 |

```mermaid
flowchart TD
    S["新会话的记忆需求"] --> Q1{"会话是否超过数十轮"}
    Q1 -->|"否"| A["完整历史：Checkpointer 全量保存"]
    Q1 -->|"是"| Q2{"是否需要保留近期细节"}
    Q2 -->|"是"| B["摘要压缩：中间件摘要加近期原文"]
    Q2 -->|"否"| Q3{"记忆是否跨会话积累"}
    Q3 -->|"是"| C["向量召回：Store 或向量库按需检索"]
    Q3 -->|"否"| B
```

<p align="center"><b>图 11-2 三类记忆选型决策流程</b></p>

决策时还应注意：策略可以叠加使用，例如短期会话用完整历史，跨会话的用户偏好写入 `Store`，超长对话再叠加摘要压缩；选型的依据是评估数据与成本测算，而不是默认选择最复杂的方案。

---

## 11.4 历史方案：Legacy Memory（需 `langchain-classic`，仅作对照）

> 本节介绍的各类 Legacy Memory 属于历史/过渡方案。LangChain 1.x 核心包已不再内置这些记忆类，它们被移入 `langchain-classic` 独立发行包。阅读本节主要为理解演进脉络、维护旧项目；**新项目请采用 11.2 节的 v1 主线，不推荐在新代码中使用本节写法。**
>
> 使用本节代码前需安装：
>
> ```bash
> pip install langchain-classic
> ```

### 11.4.1 ConversationBufferMemory：完整对话缓冲

`ConversationBufferMemory` 是最基础的记忆实现，将完整对话历史原样保存在内存中，不做截断或压缩。其设计原理简单直接：保存所有消息，每次调用时把全部历史注入提示词。

```python
import os

from langchain_openai import ChatOpenAI
from langchain_classic.chains.conversation.base import ConversationChain
from langchain_classic.memory import ConversationBufferMemory

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

memory = ConversationBufferMemory()

chain = ConversationChain(
    llm=chat,
    memory=memory,
    verbose=True,
)

# 第一轮对话
response1 = chain.invoke("我叫张三，我是一名 Python 开发者。")
print(response1["response"])

# 第二轮对话：模型能记住之前的信息
response2 = chain.invoke("你还记得我的名字和职业吗？")
print(response2["response"])

# 查看记忆中保存的内容
print(memory.buffer)
```

**优缺点分析**：

| 优点 | 缺点 |
|------|------|
| 实现最简单 | Token 消耗随对话轮数线性增长 |
| 信息零损失 | 长对话会超出上下文窗口 |
| 适合短对话场景 | 不适合生产环境的长对话 |

适用场景为对话轮数较少（通常少于 10 轮）的简单场景，或上下文窗口非常充裕的情况。

### 11.4.2 ConversationBufferWindowMemory：滑动窗口记忆

`ConversationBufferWindowMemory` 通过滑动窗口机制，只保留最近 K 轮对话，丢弃更早的历史。其设计原理是用固定大小的窗口截断历史，在保留近期上下文的同时控制 Token 消耗。

```python
from langchain_classic.memory import ConversationBufferWindowMemory

# 只保留最近 2 轮对话（k=2 表示 2 个交互轮次，即 4 条消息）
memory = ConversationBufferWindowMemory(k=2)

chain = ConversationChain(llm=chat, memory=memory, verbose=True)

# 连续 5 轮对话
chain.invoke("第1轮：我叫张三")
chain.invoke("第2轮：我住在北京")
chain.invoke("第3轮：我喜欢编程")
chain.invoke("第4轮：今天天气不错")
chain.invoke("第5轮：你还记得我的名字吗？")

# 由于 k=2，记忆中只保留第 4 轮和第 5 轮的对话
# 第 1 轮的"我叫张三"已被丢弃，模型无法回忆
```

**优缺点分析**：

| 优点 | 缺点 |
|------|------|
| Token 消耗可控 | 丢失早期重要信息 |
| 适合持续对话 | 窗口大小需要调优 |
| 实现简单高效 | 无法区分信息重要性 |

适用场景为只需要近期上下文的场景，如闲聊、简单问答；`k` 值通常设置为 3–5 轮。

### 11.4.3 ConversationSummaryMemory：摘要记忆

`ConversationSummaryMemory` 使用模型对历史对话进行摘要压缩，用摘要替代原始对话历史。其设计原理是随着对话进行，不断把旧对话压缩为摘要，只保留摘要和最近几轮原始对话。

```python
from langchain_classic.memory import ConversationSummaryMemory

memory = ConversationSummaryMemory(llm=chat)

chain = ConversationChain(llm=chat, memory=memory, verbose=True)

# 多轮对话
chain.invoke("我叫张三，我是一名 Python 开发者，住在北京市海淀区。")
chain.invoke("我最近在学习 LangChain 框架，想用它构建一个 RAG 应用。")
chain.invoke("我的项目是一个企业知识库问答系统，需要支持多用户。")

# 查看摘要
print("当前摘要：", memory.buffer)
```

**优缺点分析**：

| 优点 | 缺点 |
|------|------|
| 长对话 Token 消耗可控 | 摘要过程本身消耗 Token（额外模型调用） |
| 保留对话的核心语义 | 摘要可能丢失细节信息 |
| 适合超长对话场景 | 摘要质量依赖模型能力 |
| 信息压缩比高 | 存在摘要累积误差 |

适用场景为需要保留对话核心语义、但对话轮数较多的场景，如长对话客服、心理咨询类应用。

### 11.4.4 ConversationSummaryBufferMemory：混合记忆

`ConversationSummaryBufferMemory` 结合了缓冲与摘要两种策略：近期对话保留原文，远期对话压缩为摘要。其设计原理是设定一个 Token 阈值（`max_token_limit`），当对话历史超过阈值时，把最早的部分压缩为摘要，保留最近的部分原文。

```python
from langchain_classic.memory import ConversationSummaryBufferMemory

# 设置最大 Token 限制为 200
memory = ConversationSummaryBufferMemory(
    llm=chat,
    max_token_limit=200,
)

chain = ConversationChain(llm=chat, memory=memory, verbose=True)

# 短对话：全部保留原文
chain.invoke("你好，我是张三")

# 长对话：早期部分被压缩为摘要
for i in range(20):
    chain.invoke(f"这是第{i + 1}轮对话，讨论关于 Python 的话题{i + 1}")

# 查看记忆内容
print(memory.buffer)
```

**优缺点分析**：

| 优点 | 缺点 |
|------|------|
| 兼顾近期细节和远期概要 | 实现复杂度较高 |
| Token 消耗可控 | 需要调优 `max_token_limit` |
| 最接近人类记忆模式 | 摘要边界可能切断语义完整性 |

在 Legacy 方案内部，混合记忆的折中程度最好；但在 v1 项目中，对应能力应由 `SummarizationMiddleware` 承担。

### 11.4.5 其他 Legacy 记忆类型对照

除上述四种外，早期生态还提供了若干面向特定记忆组织方式的实现。下表用于理解历史设计，不建议在新项目中直接使用。

| 记忆类型 | 组织方式 | 主要局限 | v1 对应思路 |
|----------|----------|----------|-------------|
| ConversationKGMemory | 从对话提取实体与关系，构建知识图谱 | 实体提取依赖模型，每轮额外调用模型，需图数据库支撑 | 结构化事实写入 `Store`，复杂关系交知识图谱应用层实现 |
| VectorStoreRetrieverMemory | 历史写入向量库，按语义检索相关片段 | 时序信息丢失，检索质量依赖嵌入模型 | `Store` 或应用层向量检索工具 |
| ConversationEntityMemory | 为每个实体维护独立档案 | 实体归类依赖模型，实现复杂 | 按实体键名写入 `Store` 命名空间 |
| CombinedMemory | 组合多种记忆策略互补 | 提示词适配复杂，样板代码多 | 中间件组合加 `Store` 分层 |

以向量检索记忆为例，历史写法如下，仅作对照：

```python
from langchain_classic.memory import VectorStoreRetrieverMemory
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()
vectorstore = Chroma(embedding_function=embeddings, collection_name="memory")
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

memory = VectorStoreRetrieverMemory(retriever=retriever)

# 保存一些记忆
memory.save_context(
    {"input": "我最喜欢的编程语言是 Python"},
    {"output": "记住了，您喜欢 Python 编程语言。"},
)

# 检索与编程相关的记忆
relevant = memory.load_memory_variables({"prompt": "编程语言"})
print("与编程相关的记忆：", relevant)
```

**Legacy Memory 到 v1 的迁移对照**：

| 历史写法 | v1 主线替代 |
|----------|-------------|
| `ConversationBufferMemory` + `ConversationChain` | `create_agent(checkpointer=InMemorySaver())` 配合 `thread_id` |
| `ConversationBufferWindowMemory` | Checkpointer 保留近期消息，或由中间件裁剪历史 |
| `ConversationSummaryMemory` / `ConversationSummaryBufferMemory` | `SummarizationMiddleware` 上下文压缩 |
| `VectorStoreRetrieverMemory` | `Store` 或应用层向量检索工具 |
| `CombinedMemory` | 中间件组合加 `Store` 分层记忆 |

迁移时需要注意：Legacy 方案把记忆管理内嵌在 Chain 内部自动注入；v1 方案中，会话状态由运行时按检查点恢复，长期知识由 `Store` 显式读写，记忆策略通过中间件配置，组件之间的职责边界更清晰。

---

## 11.5 LCEL 过渡方案：RunnableWithMessageHistory

### 11.5.1 基本用法与工作原理

`RunnableWithMessageHistory` 属于 langchain-core 中仍然可用的 LCEL 时代方案：它把对话历史的持久化包装在 Runnable 外层，调用时按会话标识取出历史、注入提示词占位符，执行结束后再把新的用户消息与模型回复写回历史。

需要说明的是，在 Agent 化的 v1 应用中，Checkpointer 是推荐主线；`RunnableWithMessageHistory` 更适合纯 LCEL 管道场景，或作为理解"历史如何被包装层管理"的过渡参照。

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

# 提示词模板必须包含历史消息占位符
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个有帮助的 AI 助手，请用中文回答。"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

# 构建 LCEL 链
chain = prompt | chat

# 会话存储：用字典管理多个会话的历史
session_store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """根据 session_id 获取或创建会话历史"""
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]

# 用 RunnableWithMessageHistory 包装链
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# 第一轮对话
response1 = chain_with_history.invoke(
    {"input": "我叫张三，我是一名 Python 开发者。"},
    config={"configurable": {"session_id": "user-001"}},
)
print(f"第一轮回复：{response1.content}")

# 第二轮对话：模型能记住之前的信息
response2 = chain_with_history.invoke(
    {"input": "你还记得我的名字和职业吗？"},
    config={"configurable": {"session_id": "user-001"}},
)
print(f"第二轮回复：{response2.content}")

# 不同会话：互不干扰
response3 = chain_with_history.invoke(
    {"input": "你知道我是谁吗？"},
    config={"configurable": {"session_id": "user-002"}},
)
print(f"不同会话回复：{response3.content}")
```

**工作流程**：

1. 调用方通过 `config` 传入 `session_id`。
2. 包装层从历史存储中取出该会话的消息列表，注入提示词的 `history` 占位符。
3. 执行底层链，获取模型回复。
4. 包装层把用户输入与模型回复追加到会话历史中。
5. 返回模型回复。

### 11.5.2 持久化历史实现

`BaseChatMessageHistory` 是对话历史存储的抽象接口，持久化实现只需提供消息追加、读取与清空能力。不同后端的选型考虑如下：

| 实现 | 存储位置 | 持久化 | 适用场景 |
|------|----------|--------|----------|
| InMemoryChatMessageHistory | 内存 | 否（进程重启丢失） | 开发测试 |
| RedisChatMessageHistory | Redis | 是 | 高并发生产环境 |
| SQLChatMessageHistory | SQL 数据库 | 是 | 中等规模生产环境 |
| FileChatMessageHistory | 本地文件 | 是 | 单机或离线场景 |
| MongoDBChatMessageHistory | MongoDB | 是 | 文档型数据场景 |

Redis 实现示例：

```python
from langchain_community.chat_message_histories import RedisChatMessageHistory

def get_redis_history(session_id: str) -> RedisChatMessageHistory:
    """基于 Redis 的会话历史管理"""
    return RedisChatMessageHistory(
        session_id=session_id,
        url="redis://localhost:6379",
        key_prefix="chat_history:",
        ttl=3600,  # 1 小时后自动过期
    )
```

各持久化方案的对比：

| 方案 | 性能 | 可靠性 | 扩展性 | 运维复杂度 | 推荐场景 |
|------|------|--------|--------|------------|----------|
| InMemory | 极高 | 低 | 无 | 无 | 开发测试 |
| Redis | 高 | 高 | 高 | 中 | 高并发生产环境 |
| SQL | 中 | 高 | 中 | 中 | 中等规模生产环境 |
| File | 低 | 中 | 无 | 低 | 单机/离线场景 |
| MongoDB | 高 | 高 | 高 | 中 | 文档型数据场景 |

### 11.5.3 记忆的遗忘、更新与压缩策略

长期记忆不是只增不减的。无论底层使用 `Store`、向量库还是数据库，应用层都需要设计遗忘、更新与压缩机制。

**策略一：基于时间的遗忘**

为每条记忆记录时间戳，超过保留期限的记忆不再主动召回。适合时效性强、过期价值低的信息，如活动规则、临时承诺。

```python
from datetime import datetime, timedelta

class TimeBasedForgetting:
    """基于时间的记忆遗忘策略"""

    def __init__(self, decay_days: int = 90):
        self.decay_days = decay_days

    def should_forget(self, memory_timestamp: str) -> bool:
        """判断记忆是否应该被遗忘"""
        memory_time = datetime.fromisoformat(memory_timestamp)
        now = datetime.now()
        age_days = (now - memory_time).days
        return age_days > self.decay_days
```

**策略二：基于重要性的遗忘**

综合时间衰减、访问频率与语义关联度评估记忆价值。近期被反复取用的信息价值更高；长期无人访问的信息可优先淘汰。

```python
import math

class MemoryScoring:
    """记忆重要性评分模型"""

    @staticmethod
    def time_decay(timestamp: str, half_life_days: float = 30.0) -> float:
        """时间衰减函数：半衰期模型"""
        from datetime import datetime

        memory_time = datetime.fromisoformat(timestamp)
        age_days = (datetime.now() - memory_time).total_seconds() / 86400
        return math.exp(-0.693 * age_days / half_life_days)

    @staticmethod
    def frequency_score(access_count: int, saturation: int = 20) -> float:
        """访问频率评分：对数饱和模型"""
        if access_count == 0:
            return 0.0
        return math.log(1 + access_count) / math.log(1 + saturation)

    @staticmethod
    def composite_score(time_decay: float, frequency: float, relevance: float,
                       weights: tuple = (0.3, 0.3, 0.4)) -> float:
        """综合评分"""
        w_time, w_freq, w_rel = weights
        return w_time * time_decay + w_freq * frequency + w_rel * relevance
```

**策略三：层级压缩**

当记忆条目数量增长到一定程度时，先分组压缩，再对分组摘要做二次汇总，避免把全部历史片段一次性塞入上下文。压缩时必须保留关键事实，剔除重复与冗余；压缩结果应可回溯到原始条目，便于核对。

---

## 11.6 多用户与分布式会话管理

### 11.6.1 会话隔离与用户标识

多用户场景下，会话数据必须按用户严格隔离。短期记忆以 `thread_id` 为键，长期记忆以命名空间中的用户标识为界；会话标识建议采用 `{user_id}:{conversation_id}` 结构，既区分用户，也支持同一用户的多段并行对话。

隔离实现的要点是：历史读取与写入都必须经过会话标识推导，不能让调用方直接指定底层存储键；长期记忆检索条件中必须包含用户标识，避免跨用户命中。

### 11.6.2 分布式会话管理

生产环境通常部署多个应用实例，会话状态需要在实例间共享。此时短期记忆应落在共享的持久化 Checkpointer 或 Redis/SQL 历史存储中，而不是单实例内存；长期记忆统一写入共享 `Store` 或向量库。

```python
import hashlib
from langchain_community.chat_message_histories import RedisChatMessageHistory

class DistributedSessionManager:
    """分布式会话管理器"""

    def __init__(self, redis_url: str, key_prefix: str = "session:"):
        self.redis_url = redis_url
        self.key_prefix = key_prefix

    def get_history(self, session_id: str) -> RedisChatMessageHistory:
        """获取会话历史（分布式安全）"""
        # 对 session_id 做哈希，防止特殊字符导致存储键问题
        safe_key = hashlib.sha256(session_id.encode()).hexdigest()[:16]
        return RedisChatMessageHistory(
            session_id=f"{self.key_prefix}{safe_key}",
            url=self.redis_url,
            ttl=86400,  # 24 小时过期
        )
```

多实例部署时还需注意：会话亲和性不是必须的，只要共享存储一致，任意实例都能恢复同一会话；但会话写入应避免并发更新同一消息列表造成覆盖。

### 11.6.3 会话过期与清理策略

**基于 TTL 的自动过期**：Redis 等后端支持为会话记录设置过期时间，到期自动清理，适合访客、免费用户等短生命周期会话。

**基于业务规则的清理**：按用户等级区分会话保留时长与最大会话数，超出限额时清理最旧的会话。

```python
from datetime import datetime, timedelta

class SessionCleanupPolicy:
    """会话清理策略"""

    def __init__(self):
        self.policies = {
            "guest": {"max_ttl_hours": 1, "max_sessions": 1},
            "free_user": {"max_ttl_hours": 24, "max_sessions": 5},
            "premium_user": {"max_ttl_hours": 720, "max_sessions": 50},
        }

    def get_ttl(self, user_tier: str) -> int:
        """根据用户等级获取 TTL（秒）"""
        policy = self.policies.get(user_tier, self.policies["guest"])
        return policy["max_ttl_hours"] * 3600

    def should_cleanup(self, user_tier: str, session_count: int) -> bool:
        """判断是否需要清理旧会话"""
        policy = self.policies.get(user_tier, self.policies["guest"])
        return session_count > policy["max_sessions"]
```

定期清理任务应作为后台任务运行，记录清理数量与异常；清理策略需要与业务合规要求一致，涉及用户留存的记忆不能被无条件删除。

---

![一图看懂：记忆与状态管理](../assets/knowledge/ch11-memory.png)

<p align="center"><b>图 11-3 记忆与状态管理全景</b></p>

## 11.7 本章小结与避坑指南

### 核心要点回顾

1. **大模型是无状态的**：记忆管理是大模型应用的必备能力，记忆职责由应用层与运行时共同承担。
2. **短期记忆靠 Checkpointer**：v1 主线是 `create_agent(checkpointer=InMemorySaver())` 配合 `thread_id`，按会话保存消息序列。
3. **上下文压缩靠中间件**：`SummarizationMiddleware` 在长会话中自动摘要历史，是早期摘要记忆类的对应能力。
4. **长期记忆靠 Store**：跨会话的结构化知识写入 `Store`，按命名空间隔离；大规模语义召回可结合向量库。
5. **选型要分层组合**：完整历史、摘要压缩、向量召回各有适用条件、成本与失效场景，应依据评估数据与成本测算选择。
6. **隔离不可忽视**：多用户场景必须在 `thread_id` 与长期记忆命名空间两个层面同时隔离，防止信息泄露。

### 常见误区与避坑指南
**误区一：对话历史越长越好**

错误做法：把所有对话历史都塞入上下文。
正确做法：根据会话长度选择记忆策略——短会话用完整历史，中等以上会话考虑摘要压缩，跨会话知识写入长期记忆。

**误区二：忽略 Token 成本**

错误做法：用全量缓冲处理长对话，不评估每轮的 Token 消耗。
正确做法：把压缩阈值、保留条数、检索召回数量纳入成本测算，监控单次会话的 Token 用量。

**误区三：不区分短期和长期记忆**

错误做法：用同一个存储保存所有记忆，临时状态与长期事实混在一起。
正确做法：分层存储——会话内消息由 Checkpointer 保存，跨会话知识由 `Store` 或向量库保存。

**误区四：忽略会话隔离**

错误做法：所有用户共用同一个会话标识，或长期记忆检索不带用户条件。
正确做法：每个用户会话使用唯一 `thread_id`，长期记忆命名空间以用户标识为首段，检索条件强制带上用户归属。

**误区五：长期记忆只存不取**

错误做法：保存了长期记忆但从不检索使用。
正确做法：每次对话前按需要检索相关长期记忆并注入上下文，同时定期更新与淘汰过期记忆。

**误区六：在新项目中直接使用 Legacy Memory**

错误做法：新代码引入 `ConversationBufferMemory`、`ConversationChain` 等历史类。
正确做法：新项目使用 v1 主线（Checkpointer、`SummarizationMiddleware`、`Store`）；Legacy 类仅在维护旧项目时通过 `langchain-classic` 使用，并标注为过渡方案。
