# 第18章 多智能体协作（LangChain）

![本章知识体系总览](../assets/figures/fig-18-1.webp)

<p align="center"><b>图 18-1 本章知识体系总览</b></p>

> **章节概述**：本章是第三篇"智能体深度"的收官之章。在前两章掌握了单智能体的构建与高级模式之后，本章将视野从"单兵作战"拓展到"团队协作"——系统讲解如何使用 LangChain 构建多智能体系统（Multi-Agent System）。内容覆盖三种主流协作拓扑（主管-工人、层级、并行评审）的适用场景、失败模式与成本特征，智能体间的消息传递、状态共享与上下文回流机制，以及可落地的工程判断：什么情况下应当坚持单智能体方案。本章最后剖析 LangChain 在复杂多智能体编排上的局限，为第四篇"LangGraph 核心"提供过渡动机。
>
> **前置知识**：第16章智能体基础（理解智能体的感知-决策-行动循环）、第17章智能体高级模式（掌握 ReAct、Plan-and-Execute 等设计模式）
>
> **学习目标**：
> - 理解多智能体系统的适用边界，能够判断什么时候不该上多智能体
> - 掌握主管-工人、层级、并行评审三种拓扑的适用场景、失败模式与成本特征
> - 掌握智能体间消息传递、共享状态与独立状态的实现方法，理解上下文隔离与信息回流的设计要点
> - 能够使用 `create_agent` 构建主管智能体与子智能体，并把子智能体包装成主管可调用的工具
> - 理解 LangChain 多智能体方案的局限性，认识 LangGraph 在复杂编排中的必要性

---

## 18.1 多智能体系统概述

```mermaid
flowchart LR
    subgraph L["单智能体的瓶颈"]
        P1["专业深度与广度矛盾"]
        P2["工具数量爆炸 选择准确率衰减"]
        P3["缺少质量保障闭环"]
    end
    subgraph R["多智能体的优势"]
        Q1["专业化分工 提示词工具集聚焦"]
        Q2["降低认知负载 上下文简洁"]
        Q3["生产-审查-修正闭环"]
        Q4["可扩展 新增能力接入新智能体"]
    end
```

<p align="center"><b>图 18-2 单智能体瓶颈与多智能体优势</b></p>

在第16章和第17章中，我们深入学习了单个智能体（Agent）的构建方法。一个智能体能够自主感知环境、做出决策、调用工具，并通过迭代循环完成复杂任务。然而，随着应用场景的复杂化，单智能体的能力边界逐渐显现。正如人类社会中"术业有专攻"的道理一样，大模型应用也需要多个智能体分工协作、各司其职，才能高效解决复杂问题。

### 18.1.1 为什么需要多智能体

**单智能体的能力边界**

单个智能体的核心工作模式是"感知-决策-行动"循环（Perception-Decision-Action Loop）：观察当前状态，决定调用哪个工具或是否给出最终答案，执行行动后将结果反馈到下一轮循环。这种模式在面对单一领域的任务时表现出色，但在以下三类场景中会遇到明显的瓶颈。

**第一，专业深度与广度的矛盾。** 一个智能体的系统提示词（System Prompt）需要同时包含多种角色的行为规范和领域知识。当任务涉及研究、写作、编码、审查等多个专业领域时，提示词变得冗长且互相干扰。大模型的上下文窗口（Context Window）是有限的，塞入过多的角色定义会显著降低模型在每个专业领域的表现质量。

**第二，工具数量爆炸。** 复杂任务可能需要调用数十种工具——搜索引擎、数据库查询、代码执行器、文件操作、API 接口等。当智能体绑定的工具过多时，模型在每一步需要评估的选项急剧增加，决策质量随之下降。实践中可以观察到，工具数量超过一定规模后，模型选择正确工具的准确率会出现明显衰减，具体拐点随模型能力与工具描述质量而变化。

**第三，缺乏质量保障闭环。** 单智能体模式下，一个智能体自行生成结果后直接输出，缺少"第二双眼睛"的审核机制。这在企业级应用中往往不可接受——重要决策需要经过审查、验证和多轮迭代才能输出。

**多智能体协作的优势**

多智能体系统（Multi-Agent System，MAS）通过分工协作缓解了上述问题，其核心优势体现在四个方面。

**专业化分工（Specialization）。** 每个智能体只负责一个明确的专业领域，其提示词、工具集、知识库都围绕该领域深度优化。研究智能体专注于信息检索与整合，写作智能体专注于内容创作与表达，审查智能体专注于质量检查与反馈。这种"小而精"的设计让每个智能体都能在其领域内达到更高的质量水平。

**降低认知负载（Cognitive Load Reduction）。** 每个智能体面对的上下文更加简洁聚焦。研究智能体不需要了解写作规范，写作智能体不需要掌握搜索技巧。上下文窗口的宝贵空间被用于当前领域最相关的信息，而非被无关的角色定义和工具描述占据。

**质量保障闭环（Quality Assurance Loop）。** 多个智能体可以形成"生产-审查-修正"的闭环。编码智能体生成代码，审查智能体检查代码质量并提出修改建议，编码智能体根据建议迭代改进——这种协作模式在软件工程中被称为"代码审查"（Code Review），在大模型应用中同样有效。

**可扩展性（Scalability）。** 当需要增加新的能力维度时，只需新增一个专业智能体并将其接入协作网络，而不需要修改现有智能体的提示词和工具配置。这种松耦合的架构设计使系统具备良好的可维护性和可扩展性。

```mermaid
flowchart LR
    subgraph S1["单智能体"]
        U1["用户输入"] --> A1["一个智能体"]
        A1 --> T1["全部工具与角色"]
    end
    subgraph S2["多智能体"]
        U2["用户输入"] --> S2m["主管智能体"]
        S2m --> W1["专业智能体 A"]
        S2m --> W2["专业智能体 B"]
        S2m --> W3["专业智能体 C"]
    end
```

<p align="center"><b>图 18-3 单智能体与多智能体的结构对比</b></p>

如图 18-3 所示，单智能体把所有职责压在一个节点上，多智能体则把职责拆到多个节点。但分工本身不是目的，能否带来可度量的质量或成本收益，才是是否采用多智能体的判断依据。

### 18.1.2 什么时候不该上多智能体

多智能体不是默认选项。在大量真实项目中，**一个配置良好工具的单智能体往往比一套多智能体团队更稳定、更便宜、更容易调试**。在动手拆分智能体之前，应当先回答以下几个问题；只要有一个问题的答案是否定的，就应当优先考虑单智能体方案。

**判断清单。**

1. **任务是否存在正交的专业领域？** 如果全部工作都在同一领域内完成（例如按固定口径查询数据库并生成摘要），拆出多个角色只是在提示词里重复同一套规范，不会带来质量收益。
2. **是否真的需要独立的审查闭环？** 如果输出质量可以通过清晰的提示词约束、输出校验规则或后置检查脚本保证，就没有必要为"审查"单独引入一个智能体。
3. **子任务能否被清晰切分？** 如果子任务之间的边界模糊、需要频繁交换内部推理细节，拆分会让上下文传递变得脆弱，不如在一个智能体内用工具和中间件组织流程。
4. **团队是否具备调试多智能体链路的能力？** 多智能体的故障可能分布在任意一个子节点上，日志、轨迹和回放的复杂度都高于单智能体。

**单智能体通常更优的场景。**

- 任务流程固定、单轮或少量轮次即可完成，工具数量在可控范围内；
- 对稳定性和可预测性要求高，不允许出现链路级的不确定性放大；
- 预算与延迟受限：多智能体意味着链路变长，每增加一层委派，Token 消耗与端到端延迟通常随之增加；
- 项目处于早期阶段，提示词、工具集和评估集都还没有固化，此时最有价值的工作是打磨单智能体的工具与提示词，而不是先搭团队。

**多智能体的隐性成本。** 引入多智能体之前需要正视以下代价：主管的调度质量直接决定系统上限，主管判断失误会把任务派给错误的子智能体；子智能体之间的接口需要反复约定，否则回流的信息要么不足、要么冗余；整条链路的失败模式分散，定位问题需要沿着轨迹逐层排查；在缺少评估集的情况下，多智能体的质量优势往往难以被量化验证。因此，工程上常见的稳妥路径是：先把单智能体、工具集、评估基线做扎实，只有当单智能体在专业分工或审查闭环上确实触到瓶颈时，再按需引入第二个、第三个智能体。

### 18.1.3 三种主流协作拓扑

多智能体的协作拓扑可以从**控制流结构**和**信息流方向**两个维度划分。生产实践中最常落地的是三种：主管-工人（Supervisor）、层级（Hierarchical）、并行评审（Parallel Reviewer / Debate）。三者的适用场景、失败模式与成本特征如下表所示。

| 拓扑 | 结构特征 | 适用场景 | 典型失败模式 | 成本特征 |
|------|---------|---------|-------------|---------|
| 主管-工人 | 一个主管智能体把任务分派给若干工人智能体，回收结果后汇总 | 任务分解策略不固定、需要动态调度；工人职责单一清晰 | 主管任务分解错误；工人返回的结论不可用；主管反复委派导致空转 | 主管每轮调用都要看到工人结果，Token 与延迟随工人数量线性增长 |
| 层级 | 多层主管嵌套：顶层主管管理组长，组长管理工人 | 子任务数量多、可按领域分组；需要分层收敛控制范围 | 层级过深导致信息逐层衰减；上下层职责重叠；跨层协调困难 | 每层都有一次独立模型调用，链路最长，成本与延迟最高 |
| 并行评审 | 多个智能体从不同角度独立处理同一输入，再由汇总者合并 | 多维度评审、多视角分析、需要交叉验证的场景 | 评审意见冲突时缺少仲裁规则；合并策略粗糙导致结论互相抵消 | 并行执行的总耗时取决于最慢的一路，但模型调用次数成倍增加 |

**主管-工人拓扑。** 主管不直接执行具体任务，而是负责任务分配、进度协调和结果收集；它的"工具"就是各个工人智能体。这种模式在概念上与第17章的 Plan-and-Execute 相似，但更进一步：主管在执行过程中可以根据中间结果动态调整下一步委派。图 18-4 给出了主管-工人拓扑的结构。

```mermaid
flowchart TD
    U["用户请求"] --> Sup["主管智能体"]
    Sup -->|"委派子任务"| WA["检索工人"]
    Sup -->|"委派子任务"| WB["写作工人"]
    Sup -->|"委派子任务"| WC["评审工人"]
    WA -->|"返回结论"| Sup
    WB -->|"返回草稿"| Sup
    WC -->|"返回意见"| Sup
    Sup -->|"汇总输出"| U
```

<p align="center"><b>图 18-4 主管-工人拓扑</b></p>

**层级拓扑。** 当工人数量继续增加、主管直接管理所有工人会超出其调度能力时，可以引入中间层组长：顶层主管只与组长交互，组长各自管理一组工人。层级拓扑是主管-工人模式的纵向扩展，适合按领域分组的大型任务群，但必须控制层数，避免信息在逐层传递中衰减。图 18-5 给出了两层层级拓扑的结构。

```mermaid
flowchart TD
    U["用户请求"] --> Top["顶层主管"]
    Top --> G1["检索组长"]
    Top --> G2["写作组长"]
    G1 --> W1["检索工人 1"]
    G1 --> W2["检索工人 2"]
    G2 --> W3["写作工人 1"]
    G2 --> W4["写作工人 2"]
    W1 --> G1
    W2 --> G1
    W3 --> G2
    W4 --> G2
    G1 --> Top
    G2 --> Top
```

<p align="center"><b>图 18-5 层级拓扑</b></p>

**并行评审拓扑。** 多个评审智能体接收同一份产物，分别从语法、逻辑、事实等独立维度给出意见，最后由汇总智能体合并为一份综合报告。辩论（Debate）是这一拓扑的变体：两方智能体各自论证立场，由裁判智能体仲裁。并行评审的关键设计是评审维度之间保持正交，以及预先定义意见冲突时的仲裁与合并规则。图 18-6 给出了并行评审拓扑的结构。

```mermaid
flowchart TD
    Task["待评审产物"] --> R1["语法评审者"]
    Task --> R2["逻辑评审者"]
    Task --> R3["事实评审者"]
    R1 --> M["汇总评审者"]
    R2 --> M
    R3 --> M
    M --> Out["综合评审报告"]
```

<p align="center"><b>图 18-6 并行评审拓扑</b></p>

除上述三种拓扑外，早期资料中还常见顺序流水线（前一个智能体的输出固定作为后一个的输入）与对等协作（智能体之间平等双向交流、没有中心化调度者）两种描述。顺序流水线本质上是 LCEL 管道的自然延伸，实现简单、易于调试；对等协作灵活性最高，但交互路径不确定、难以控制和调试，生产环境中必须设置最大交互轮数作为兜底，防止智能体之间陷入无意义的循环对话。本书实战章节以三种主流拓扑为主线。

### 18.1.4 智能体间通信机制

无论采用哪种拓扑，智能体之间都需要通过某种机制交换信息。在 LangChain 的语境下，智能体间的通信主要有三种方式。

**消息传递（Message Passing）** 是最基本的通信方式。一个智能体将输出结果封装为消息（Message），直接传递给下一个智能体作为输入。这种方式天然地与消息抽象体系（Message Abstraction）对齐——`AIMessage`、`HumanMessage`、`SystemMessage` 等消息类型既是智能体与大模型交互的载体，也是智能体之间信息交换的载体。消息传递的核心特点是显式和解耦：发送方不需要知道接收方的内部实现，只需要按约定格式发出消息；接收方独立解析并响应。

**共享状态（Shared State）** 是更复杂的通信方式。多个智能体共同访问和修改一个全局状态对象，通过读写其中的字段交换信息，概念上类似于多线程编程中的共享内存（Shared Memory）。在简单实现中，共享状态通常是一个 Python 字典；其优势是信息集中管理，风险在于并发修改可能导致数据竞争，状态变更历史也难以追踪。状态更新策略（Reducer）正是 LangGraph 后续要解决的问题。

**事件驱动（Event-Driven）** 是异步、松耦合的通信方式。智能体不直接调用其他智能体，而是发布事件（Event）到事件总线（Event Bus），订阅（Subscribe）对应事件类型的智能体在事件发生时自动触发处理。事件驱动在 LangChain 原生实现中支持较少，主要通过回调机制（Callbacks）和异步编程（asyncio）模拟；在第四篇 LangGraph 中，图的边（Edge）机制提供了更优雅的替代方案。

三种通信机制的信息流对比如图 18-7 所示，三者的耦合度、复杂度与适用场景见下表。

| 通信机制 | 耦合度 | 复杂度 | 适用场景 | LangChain 原生支持 |
|---------|-------|-------|---------|-----------------|
| 消息传递 | 低 | 低 | 顺序流水线、简单协作 | 原生支持，与消息体系对齐 |
| 共享状态 | 中 | 中 | 复杂状态流转、多智能体读写 | 通过字典手动实现 |
| 事件驱动 | 最低 | 高 | 异步、分布式、松耦合 | 有限支持，LangGraph 更优 |

```mermaid
flowchart TB
    subgraph C1["消息传递"]
        M1["智能体 A"] -->|"消息对象"| M2["智能体 B"]
    end
    subgraph C2["共享状态"]
        B1["公告板状态"]
        B2["智能体 A 读写"]
        B3["智能体 B 读写"]
        B2 --> B1
        B3 --> B1
    end
    subgraph C3["事件驱动"]
        E1["发布事件"] --> E2["事件总线"]
        E2 --> E3["订阅智能体"]
    end
```

<p align="center"><b>图 18-7 三种通信机制的信息流示意</b></p>

---

## 18.2 LangChain 多智能体实现

![四种多智能体协作模式](../assets/figures/fig-18-8.webp)

<p align="center"><b>图 18-8 四种多智能体协作模式</b></p>

理解了理论框架后，本节聚焦 LangChain 中的具体实现方法。LangChain 没有提供专门的"多智能体框架"类（这一职责由 LangGraph 承担），但通过组合式设计和 Runnable 接口，开发者可以灵活构建多种协作架构。本章代码统一使用 LangChain 1.x 的智能体入口 `create_agent`（`from langchain.agents import create_agent`），模型名从环境变量 `OPENAI_MODEL` 读取；环境变量与 `.env` 配置见 0.5 节，版本口径同样见 0.5 节。

### 18.2.1 消息传递

在 LangChain 中，智能体间消息传递依赖**消息抽象体系**和 **Runnable 接口**的组合。每个智能体本质上是一个 Runnable 对象，接收消息列表作为输入，返回消息作为输出，因此智能体之间的串联可以通过消息传递自然实现。

消息传递有两种主要形式。

**直接传递（Direct Passing）**——将智能体 A 的完整输出消息（`AIMessage` 对象）直接传递给智能体 B。这种方式保留了原始消息的角色信息（role）和元数据（metadata），适合需要保持消息上下文的场景。

```python
"""
消息传递模式示例：直接传递
"""
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# 模型名统一从环境变量读取，配置见 0.5 节
researcher_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
writer_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.7)

# 智能体 A：研究员
researcher_messages = [
    SystemMessage(content="你是一位资深技术研究员，擅长检索和整理技术信息。"),
    HumanMessage(content="请简要介绍 LangGraph 的核心概念。"),
]
research_result = researcher_model.invoke(researcher_messages)
# research_result 是一个 AIMessage 对象

# 智能体 B：写作者，接收智能体 A 的输出作为上下文
writer_messages = [
    SystemMessage(content="你是一位专业技术作者，擅长将技术概念转化为通俗易懂的文章。"),
    HumanMessage(content=f"基于以下研究资料，撰写一篇简短的介绍文章：\n\n{research_result.content}"),
]
article = writer_model.invoke(writer_messages)
print(article.content)
```

**格式转换传递（Transformed Passing）**——将智能体 A 的输出经过格式转换（提取关键信息、添加结构化标签）后再传递给智能体 B，适合需要在中间插入加工逻辑的场景。

```python
# 格式转换传递：对智能体 A 的输出进行加工
import json
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()
raw_result = researcher_model.invoke(researcher_messages)
parsed_result = parser.invoke(raw_result)  # 转换为纯字符串

# 对中间结果进行结构化加工
structured_input = json.dumps(
    {"source": "research_agent", "content": parsed_result, "confidence": "high"},
    ensure_ascii=False,
)

# 智能体 B 接收结构化输入
writer_messages_v2 = [
    SystemMessage(content="你是一位技术作者。请基于 JSON 格式的研究资料撰写文章。"),
    HumanMessage(content=structured_input),
]
```

实际系统中直接传递更常用，因为它更简洁且与消息体系天然对齐；格式转换传递适用于数据清洗、格式标准化等预处理环节。

### 18.2.2 共享状态、独立状态与并发

多智能体系统中的状态管理是一个关键设计决策。状态可以分为两类：**共享状态（Shared/Global State）** 和 **独立状态（Private/Local State）**。

**共享状态**是所有智能体都可以读取和修改的全局数据结构，充当多智能体系统的"公告板"（Bulletin Board）。典型实现是一个 Python 字典：

```python
"""
共享状态模式示例
"""
from typing import TypedDict, Optional

class SharedState(TypedDict):
    """多智能体系统的共享状态定义"""
    user_query: str                    # 用户原始查询
    research_data: Optional[str]       # 研究员的检索结果
    draft_content: Optional[str]        # 写作者的初稿
    review_comments: Optional[str]      # 审查者的评审意见
    final_content: Optional[str]        # 最终定稿
    iteration_count: int                 # 当前迭代次数

# 初始化共享状态
state: SharedState = {
    "user_query": "请分析大模型在医疗领域的应用现状",
    "research_data": None,
    "draft_content": None,
    "review_comments": None,
    "final_content": None,
    "iteration_count": 0,
}
```

**独立状态**是每个智能体私有的内部状态，其他智能体无法直接访问，通常包括对话历史、内部推理过程、工具调用记录等。每个智能体使用独立的聊天模型实例、专属提示词和工具集，这些构成了它的独立状态：

```python
"""
独立状态示例：每个智能体拥有自己的系统提示和工具集
"""
import os
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

@tool
def search_web(query: str) -> str:
    """在网络上搜索最新信息。"""
    return f"搜索结果：关于「{query}」的最新资讯..."

@tool
def check_grammar(text: str) -> str:
    """检查文本的语法错误。"""
    return "语法检查通过，无错误。"

# 研究智能体：独立的模型实例、工具集与系统提示
researcher_agent = create_agent(
    model=ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0),
    tools=[search_web],
    system_prompt="你是研究员智能体，专注于信息检索和事实核查，只使用搜索工具获取信息。",
)

# 写作智能体：不同的工具和提示，独立配置
writer_agent = create_agent(
    model=ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.7),
    tools=[check_grammar],
    system_prompt="你是写作智能体，专注于撰写高质量的技术文章。",
)
```

**共享 `messages` 还是各自独立 state**，是拓扑设计时必须明确的第一个状态决策。

- **共享消息列表**：所有子智能体读写同一个 `messages` 列表，前后智能体可以直接看到彼此的发言。它适合强耦合的顺序流水线，但在并行场景下，多个智能体同时追加消息需要明确的合并策略；在 LangChain 字典方案中没有内置的并发合并保障，这正是 LangGraph Reducer 机制要解决的问题。
- **各自独立 state**：每个子智能体维护私有上下文，只通过约定好的结果字段向主管回流信息。它适合并行评审、主管-工人等松耦合拓扑，上下文隔离干净，但接口字段需要事先约定。

**checkpointer 如何按子任务分 thread。** 短期记忆由 checkpointer 加上 `thread_id` 承载：主管智能体的会话使用一个 `thread_id`，保留跨轮次的用户上下文；每个子智能体在执行独立子任务时使用各自的 `thread_id`，使子任务的短期记忆彼此隔离，避免不同子任务的历史互相串扰。跨 `thread` 的长期记忆则使用 `Store`（见第11章相关内容）。

```python
from langgraph.checkpoint.memory import InMemorySaver

# 主管会话与子任务会话使用不同的 thread_id
supervisor_config = {"configurable": {"thread_id": "supervisor-session-001"}}
worker_config = {"configurable": {"thread_id": "worker-research-001"}}

supervisor_agent = create_agent(
    model=ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0),
    tools=[],
    system_prompt="你是主管智能体。",
    checkpointer=InMemorySaver(),
)
```

**共享与独立的设计原则。** 放入共享状态的应当是各智能体产出的关键结果（研究数据、初稿、审查意见）、全局控制信息（迭代次数、任务阶段标记）和跨智能体需要的上下文；保留为独立状态的是内部推理过程、工具调用中间结果、系统提示词和工具描述。过度使用共享状态会导致状态膨胀和同步困难，过度使用独立状态则会形成信息孤岛，降低协作效率。

### 18.2.3 上下文隔离与信息回流

多智能体系统最常见的上下文事故，是把子智能体的**完整消息历史**原样塞回主管，导致主管上下文迅速爆炸。合理的设计必须同时处理"隔离"和"回流"两个方向。

**上下文隔离。** 子智能体在独立上下文内完成推理与工具调用，其内部的思考步骤、工具调用草稿、中间报错都属于私有状态，不需要、也不应当进入主管的消息历史。主管只需要知道子智能体"被委派了什么任务、返回了什么结论"。

**信息回流的压缩策略。** 子智能体向主管回流时，只回传以下一类或几类信息：

1. **最终消息**：子智能体输出的最后一条消息内容，由工具函数取 `result["messages"][-1].content` 返回；
2. **结构化结论**：按约定字段抽取的关键信息，如检索到的事实条目、评审意见列表、生成的代码块；
3. **摘要**：子智能体先对自己的完整轨迹做摘要，再把摘要回流，避免原始长文本占用主管窗口。

回流接口应当在设计阶段约定清楚：字段名、格式、长度上限。如果回流信息不足，主管无法汇总判断；如果回流不加约束，主管的上下文会被各子任务的中间细节淹没。在子智能体内部，可以使用 `SummarizationMiddleware` 在其私有上下文超限时自动摘要，进一步压低回流前的信息体积。

```mermaid
sequenceDiagram
    participant U as 用户
    participant S as 主管智能体
    participant A as 子智能体
    U->>S: 提交任务
    S->>A: 委派子任务与必要上下文
    A->>A: 独立推理与工具调用
    A-->>S: 回传压缩后的结论
    S->>S: 汇总并决定下一步
    S-->>U: 最终回答
```

<p align="center"><b>图 18-9 子智能体消息回流时序</b></p>

如图 18-9 所示，主管传给子智能体的也应只是完成子任务所必需的上下文，而不是主管的全部历史；双向都做裁剪，才能把上下文规模控制在可接受范围内。

### 18.2.4 顺序协作

顺序协作（Sequential Collaboration）是最自然的多智能体实现方式：智能体 A 的输出作为智能体 B 的输入，依此类推形成处理链。在 LCEL（LangChain Expression Language）框架下，顺序协作可以通过管道操作符直接实现。

```python
"""
顺序协作模式：使用 LCEL 管道实现
"""
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
parser = StrOutputParser()

researcher_prompt = ChatPromptTemplate.from_template(
    "你是技术研究员。请针对以下主题进行深入研究，输出结构化的研究要点：\n{topic}"
)
writer_prompt = ChatPromptTemplate.from_template(
    "你是技术作者。请基于以下研究要点，撰写一篇 800 字左右的技术文章：\n{research_notes}"
)
editor_prompt = ChatPromptTemplate.from_template(
    "你是技术编辑。请审阅以下文章，修正语法错误，优化表达，确保专业准确：\n{draft_article}"
)

# 三个独立的智能体链
researcher_chain = researcher_prompt | model | parser
writer_chain = writer_prompt | model | parser
editor_chain = editor_prompt | model | parser

def sequential_pipeline(topic: str) -> str:
    """顺序执行三个智能体，形成研究 → 写作 → 编辑的流水线"""
    research_notes = researcher_chain.invoke({"topic": topic})
    print(f"[研究员] 完成研究，输出 {len(research_notes)} 字")

    draft_article = writer_chain.invoke({"research_notes": research_notes})
    print(f"[写作者] 完成初稿，输出 {len(draft_article)} 字")

    final_article = editor_chain.invoke({"draft_article": draft_article})
    print(f"[编辑] 完成审阅，输出 {len(final_article)} 字")
    return final_article

result = sequential_pipeline("LangGraph 的状态管理机制")
```

顺序协作中需要注意**字段名映射**：每个链的输入变量名可能不同（第一个链输入是 `topic`，第二个是 `research_notes`），需要在链之间显式适配。简单场景下手动传递最为直观；`RunnableLambda` 和 `RunnablePassthrough` 可以处理更复杂的字段转换。

### 18.2.5 并行协作

并行协作让多个智能体同时处理任务，最终合并结果。LCEL 提供 `RunnableParallel` 原语原生支持并行执行：

```python
"""
并行协作模式：使用 RunnableParallel 实现多智能体并行处理
"""
import os
from langchain_core.runnables import RunnableParallel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
parser = StrOutputParser()

grammar_prompt = ChatPromptTemplate.from_template(
    "你是语法审查专家。请检查以下文本的语法错误并给出修改建议：\n{text}"
)
logic_prompt = ChatPromptTemplate.from_template(
    "你是逻辑分析专家。请分析以下文本的论证逻辑是否严密，指出逻辑漏洞：\n{text}"
)
factual_prompt = ChatPromptTemplate.from_template(
    "你是事实核查专家。请核实以下文本中的事实陈述是否准确，标注可疑之处：\n{text}"
)

grammar_chain = grammar_prompt | model | parser
logic_chain = logic_prompt | model | parser
factual_chain = factual_prompt | model | parser

# 三个评审链共享同一输入，并行执行，结果自动合并为字典
parallel_review = RunnableParallel(
    grammar=grammar_chain,
    logic=logic_chain,
    factual=factual_chain,
)

results = parallel_review.invoke({
    "text": "LangGraph 是一个基于图的大模型应用框架。"
            "由于使用了图结构，因此性能一定优于普通链。",
})

print(f"语法审查：{results['grammar'][:100]}...")
print(f"逻辑分析：{results['logic'][:100]}...")
print(f"事实核查：{results['factual'][:100]}...")
```

`RunnableParallel` 下三个链共享同一输入、同时执行，结果自动合并为一个字典；总耗时取决于最慢的一路，而非三路耗时之和。

**并行结果合并策略**是并行协作的关键挑战，常见策略包括：

- **拼接合并**：将各智能体输出直接拼接为完整文本，适合各负责不同维度的场景；
- **投票合并**：多个智能体对同一问题各自给出答案，取多数一致的答案，适合提升准确性；
- **加权合并**：为不同智能体输出赋予权重，按权重综合计算结论，适合智能体可信度不同的场景；
- **总结合并**：由另一个总结智能体综合多路输出，生成最终结论。

```python
# 总结合并策略：用一个总结智能体整合并行评审结果
summary_prompt = ChatPromptTemplate.from_template(
    "你是高级评审主管。请综合以下三个维度的评审意见，给出最终的综合评审报告：\n\n"
    "语法审查意见：\n{grammar}\n\n"
    "逻辑分析意见：\n{logic}\n\n"
    "事实核查意见：\n{factual}\n\n"
    "请输出优先级排序的修改建议清单。"
)
summary_chain = summary_prompt | model | parser

def parallel_review_pipeline(text: str) -> str:
    """并行评审 + 总结合并的完整流水线"""
    parallel_results = parallel_review.invoke({"text": text})
    return summary_chain.invoke(parallel_results)
```

### 18.2.6 嵌套智能体：把子智能体包装成工具

嵌套智能体（Nested Agent）是主管-工人拓扑在代码层面的典型实现：外层主管智能体在执行过程中，把一个完整的子智能体当作工具调用。实现方式是先构造子智能体，再定义一个工具函数，函数内部调用子智能体并把其最终消息作为工具返回值；最后把这些工具绑定到主管智能体的工具集中。

下面给出一套完整可运行的写法：子智能体由 `create_agent(...)` 生成，主管同样由 `create_agent(tools=[...])` 生成，工具函数内部调用子智能体并返回其最终消息内容。

```python
"""
嵌套智能体模式：子智能体作为主管智能体的工具
=============================================
运行前置：
    1. 依赖按 requirements.txt 安装（LangChain 1.x，版本口径见 0.5 节）
    2. 已按 0.5 节在 .env 中配置 OPENAI_API_KEY 与 OPENAI_MODEL
    3. Python 3.13+
"""
import os
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI

# 模型名统一从环境变量读取，配置见 0.5 节
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

# ──────────── 第一步：构造两个子智能体 ────────────

code_agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=(
        "你是 Python 代码生成专家。根据需求编写包含详细注释、遵循 PEP 8 的代码，"
        "只输出代码本身，不要附加解释。"
    ),
)

test_agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=(
        "你是 Python 测试专家。为给定代码编写 pytest 单元测试，"
        "覆盖主要逻辑分支，只输出测试代码。"
    ),
)

# ──────────── 第二步：把每个子智能体包装成工具 ────────────

@tool
def generate_code(requirement: str) -> str:
    """根据需求描述生成 Python 代码。输入为需求描述文本。"""
    result = code_agent.invoke(
        {"messages": [{"role": "user", "content": requirement}]}
    )
    # 只回流子智能体的最终消息，不回传其完整历史
    return result["messages"][-1].content

@tool
def generate_tests(code: str) -> str:
    """为给定的 Python 代码生成 pytest 单元测试。输入为 Python 代码文本。"""
    result = test_agent.invoke(
        {"messages": [{"role": "user", "content": f"为以下代码编写测试：\n```python\n{code}\n```"}]}
    )
    return result["messages"][-1].content

# ──────────── 第三步：构造主管智能体，绑定子智能体工具 ────────────

manager_agent = create_agent(
    model=llm,
    tools=[generate_code, generate_tests],
    system_prompt=(
        "你是软件项目经理智能体。你的职责是理解用户需求，合理安排使用代码生成工具"
        "和测试工具完成任务：先用 generate_code 生成代码，再用 generate_tests 生成测试。"
    ),
)

# 主管智能体自主决定调用顺序，最终汇总输出
final_result = manager_agent.invoke(
    {"messages": [{"role": "user", "content": "请实现计算斐波那契数列的函数，并生成测试。"}]}
)
print(final_result["messages"][-1].content)
```

嵌套模式的核心价值是**关注点分离（Separation of Concerns）**：外层主管专注任务调度和流程控制，内层子智能体专注具体领域执行，各自拥有独立的提示词、工具集和执行逻辑。需要注意的是，主管对子智能体的内部过程不可见，因此工具函数的返回值必须携带主管汇总所需的全部关键信息；同时要为委派链路设置最大步数或最大递归深度，防止子任务反复委派形成死循环。

除上述 `create_agent` 嵌套写法外，复杂编排还可以直接使用 LangGraph 的 `StateGraph` 手写 supervisor、swarm 等拓扑，或通过中间件机制批量挂载子智能体；这些内容在第四篇与第23章展开。

---

## 18.3 实战：用 LangChain 构建多智能体系统

```mermaid
flowchart LR
    subgraph C1["研究员加写作者"]
        C1A["研究智能体检索整理"] --> C1B["写作智能体成文"]
    end
    subgraph C2["编码者加审查者"]
        C2A["编码生成"] --> C2B["审查反馈"] --> C2C["迭代改进"]
    end
    subgraph C3["规划者加执行者"]
        C3A["规划分解子任务"] --> C3B["执行逐一完成"]
    end
```

<p align="center"><b>图 18-10 实战三类协作案例</b></p>

本节进入实战环节，通过三个完整案例演示典型协作模式的落地。每个案例都可直接作为项目起点；依赖统一按 `requirements.txt` 安装，模型名从环境变量读取，配置见 0.5 节。

### 18.3.1 研究员 + 写作者协作

这是最经典的顺序协作案例。研究智能体检索和整合信息，写作智能体基于研究资料撰写结构化文章，形成"研究 → 写作"的流水线。

```python
"""
代码18-1：研究员 + 写作者多智能体协作系统
========================================
功能说明：
    研究智能体通过搜索工具检索信息并整合为结构化研究笔记，
    写作智能体基于研究笔记撰写技术文章，演示顺序协作模式。

环境依赖：
    pip install -r requirements.txt（LangChain 1.x，版本口径见 0.5 节）

运行前置：
    1. 已按 0.5 节在 .env 中配置 OPENAI_API_KEY 与 OPENAI_MODEL
    2. Python 3.13+

用法：
    python multi_agent_researcher_writer.py
"""

import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

# 模型名统一从环境变量读取，配置见 0.5 节
model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
writer_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.7)

# ──────────── 第一步：定义研究智能体的工具 ────────────

@tool
def search_knowledge_base(query: str) -> str:
    """在知识库中搜索与查询相关的技术信息。输入为搜索关键词或问题描述。"""
    knowledge = {
        "langgraph": (
            "LangGraph 是 LangChain 生态中的工作流编排框架，核心概念包括：\n"
            "1. State（状态）：图中所有节点共享的数据结构，使用 TypedDict 定义\n"
            "2. Node（节点）：图中的计算单元，每个节点是一个 Python 函数\n"
            "3. Edge（边）：节点之间的控制流转移关系\n"
            "4. Conditional Edge（条件边）：根据状态动态路由到不同节点\n"
            "LangGraph 支持循环、分支、子图等高级工作流模式。"
        ),
        "multi-agent": (
            "多智能体系统（Multi-Agent System）是多个智能体协作完成任务的架构：\n"
            "1. 顺序协作：智能体按固定顺序依次处理\n"
            "2. 并行协作：多个智能体同时处理不同子任务\n"
            "3. 主管模式：一个主管智能体协调多个专业智能体\n"
            "4. 对等协作：智能体之间平等交流、协商决策\n"
        ),
    }
    for key, value in knowledge.items():
        if key in query.lower():
            return value
    return f"关于「{query}」的搜索结果：找到相关资料若干条。"

@tool
def summarize_findings(findings: str) -> str:
    """对研究发现的原始信息进行摘要和结构化整理，输出结构化研究笔记。"""
    summary_prompt = ChatPromptTemplate.from_template(
        "请将以下研究发现整理为结构化研究笔记，包含「核心概念」「关键特性」"
        "「应用场景」三个部分：\n\n{findings}"
    )
    summary_chain = summary_prompt | model | StrOutputParser()
    return summary_chain.invoke({"findings": findings})

# ──────────── 第二步：构建研究智能体 ────────────

researcher_agent = create_agent(
    model=model,
    tools=[search_knowledge_base, summarize_findings],
    system_prompt=(
        "你是一位资深技术研究员。你的工作是：\n"
        "1. 使用 search_knowledge_base 工具搜索相关信息\n"
        "2. 使用 summarize_findings 工具对搜索结果进行结构化整理\n"
        "3. 输出完整的研究笔记\n\n"
        "注意：务必先搜索再总结，确保信息准确全面。"
    ),
    checkpointer=InMemorySaver(),
)

# ──────────── 第三步：构建写作智能体（LCEL 链，无需工具）────────────

writer_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是一位专业技术作者。你将收到研究员提供的研究笔记，请基于这些资料"
     "撰写结构清晰、通俗易懂的技术文章。\n\n"
     "写作要求：\n"
     "1. 文章包含引言、正文（至少 3 个小节）、总结三部分\n"
     "2. 使用 Markdown 格式排版\n"
     "3. 专业术语首次出现时给出中英文对照\n"
     "4. 语言正式但通俗，避免过度学术化\n"
     "5. 字数控制在 800-1200 字"),
    ("human", "以下是研究员提供的研究笔记，请据此撰写技术文章：\n\n{research_notes}"),
])

writer_chain = writer_prompt | writer_model | StrOutputParser()

# ──────────── 第四步：串联协作流水线 ────────────

def research_and_write(topic: str) -> dict:
    """研究员 + 写作者协作流水线入口。"""
    print(f"{'=' * 60}")
    print(f"  开始多智能体协作：研究主题 = 「{topic}」")
    print(f"{'=' * 60}\n")

    # 阶段 1：研究智能体检索和整合信息（独立 thread 隔离子任务记忆）
    print("[阶段1] 研究智能体开始工作...")
    researcher_config = {"configurable": {"thread_id": "researcher-demo"}}
    researcher_result = researcher_agent.invoke(
        {"messages": [HumanMessage(content=f"请研究以下主题并输出结构化研究笔记：{topic}")]},
        config=researcher_config,
    )
    research_notes = researcher_result["messages"][-1].content

    print(f"\n[研究员] 工作完成，输出研究笔记 {len(research_notes)} 字\n")

    # 阶段 2：写作智能体基于研究笔记撰写文章
    print("[阶段2] 写作智能体开始工作...")
    article = writer_chain.invoke({"research_notes": research_notes})
    print(f"[写作者] 工作完成，输出文章 {len(article)} 字\n")

    return {"topic": topic, "research_notes": research_notes, "article": article}

if __name__ == "__main__":
    result = research_and_write("LangGraph 的核心概念与架构设计")
    print(f"主题：{result['topic']}")
    print(f"研究笔记长度：{len(result['research_notes'])} 字")
    print(f"文章长度：{len(result['article'])} 字")
    print(f"\n--- 研究笔记 ---\n{result['research_notes'][:500]}")
    print(f"\n--- 技术文章 ---\n{result['article'][:800]}")
```

**代码解读**

**研究智能体（第一、二步）**：使用 `create_agent` 构建，具备两个工具——`search_knowledge_base`（搜索知识库）和 `summarize_findings`（摘要整理）。智能体自主决策搜索策略，收集足够信息后再调用摘要工具生成结构化笔记。其会话使用独立的 `thread_id`，子任务记忆不与其他智能体串扰。

**写作智能体（第三步）**：使用简单 LCEL 链构建，不需要工具调用能力，质量主要由系统提示词约束。

**协作流水线（第四步）**：`research_and_write` 串联两个智能体，把研究笔记注入写作链输入；返回值包含中间数据和最终产出，便于事后分析与审计。

### 18.3.2 编码者 + 审查者协作

第二个案例是编码者 + 审查者的**迭代协作模式**。编码智能体生成代码，审查智能体检查代码质量并给出修改建议，编码智能体根据建议迭代改进，直到质量达标或达到最大迭代次数。这个案例展示了多智能体系统中最重要的协作模式之一——**质量保障闭环（Quality Assurance Loop）**。

```python
"""
代码18-2：编码者 + 审查者迭代协作系统
========================================
功能说明：
    编码智能体根据需求生成 Python 代码，审查智能体检查质量并给出建议，
    编码者根据建议迭代改进，形成「编码 → 审查 → 改进」的闭环。

环境依赖：
    pip install -r requirements.txt（LangChain 1.x，版本口径见 0.5 节）

运行前置：
    1. 已按 0.5 节在 .env 中配置 OPENAI_API_KEY 与 OPENAI_MODEL
    2. Python 3.13+
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

# ──────────── 第一步：定义审查结果的结构化模型 ────────────

class CodeReview(BaseModel):
    """审查智能体的输出结构定义"""
    passed: bool = Field(description="代码是否通过审查，True 表示通过，False 表示需要修改")
    score: int = Field(description="代码质量评分，1-10 分", ge=1, le=10)
    issues: list[str] = Field(description="发现的问题列表，每个问题用一句话描述")
    suggestions: list[str] = Field(description="改进建议列表，每条建议具体可操作")
    summary: str = Field(description="总体评审意见，2-3 句话概括")

# ──────────── 第二步：构建编码智能体链 ────────────

coder_system_prompt = """你是一位资深 Python 开发工程师，擅长编写高质量、可维护的 Python 代码。

编码规范：
1. 遵循 PEP 8 编码规范
2. 函数和类都包含完整的 docstring
3. 包含类型标注（Type Hints）
4. 添加必要的异常处理
5. 代码逻辑清晰，避免过度嵌套

当收到审查意见时，你需要：
1. 认真阅读每条修改建议
2. 针对性地改进代码
3. 输出完整的修改后代码（而非仅修改部分）"""

coder_prompt = ChatPromptTemplate.from_messages([
    ("system", coder_system_prompt),
    ("human", "{input}"),
])
coder_chain = coder_prompt | model | StrOutputParser()

# ──────────── 第三步：构建审查智能体链 ────────────

reviewer_system_prompt = """你是一位严格的代码审查专家，负责审查 Python 代码的质量。

你需要从以下维度评估代码质量：
1. 正确性：代码逻辑是否正确，是否覆盖了边界情况
2. 可读性：命名是否清晰，是否有适当的注释和 docstring
3. 健壮性：是否有异常处理，是否考虑了异常情况
4. 规范性：是否遵循 PEP 8，是否使用了类型标注
5. 设计：函数职责是否单一，是否遵循 SOLID 原则

评分标准：
- 9-10 分：生产级别的高质量代码，无需修改
- 7-8 分：质量良好，有少量可改进之处
- 5-6 分：基本可用，存在明显问题需要修改
- 1-4 分：质量不达标，需要大幅重写

7 分及以上视为通过审查，6 分及以下需要修改后重新审查。"""

reviewer_prompt = ChatPromptTemplate.from_messages([
    ("system", reviewer_system_prompt),
    ("human",
     "请审查以下 Python 代码，并按照 JSON 格式输出评审结果：\n\n"
     "```python\n{code}\n```\n\n"
     "如果这是修改后的代码，以下是上一轮的审查意见，请参考这些意见评估改进效果：\n"
     "{previous_review}\n\n"
     "请以如下 JSON 格式输出：\n{format_instructions}"),
])

review_parser = PydanticOutputParser(pydantic_object=CodeReview)
reviewer_chain = reviewer_prompt | model | review_parser

# ──────────── 第四步：实现迭代协作循环 ────────────

def code_and_review(requirement: str, max_iterations: int = 3) -> dict:
    """编码者 + 审查者迭代协作入口。"""
    print(f"{'=' * 60}")
    print(f"  编码者 + 审查者迭代协作系统")
    print(f"  编码需求：{requirement}")
    print(f"  最大迭代次数：{max_iterations}")
    print(f"{'=' * 60}\n")

    current_code = ""
    previous_review = "无（这是首次编码）"
    iteration_history = []
    review_result = CodeReview(
        passed=False, score=5, issues=[], suggestions=[], summary="尚未审查"
    )

    for iteration in range(1, max_iterations + 1):
        print(f"{'─' * 40}")
        print(f"  第 {iteration} 轮迭代")
        print(f"{'─' * 40}")

        # 编码智能体生成或修改代码
        print(f"\n[编码者] 正在{'修改' if current_code else '编写'}代码...")
        if current_code:
            coder_input = (
                f"编码需求：{requirement}\n\n"
                f"当前代码：\n```python\n{current_code}\n```\n\n"
                f"审查意见（请据此修改）：\n{previous_review}\n\n"
                f"请输出修改后的完整代码。"
            )
        else:
            coder_input = f"请根据以下需求编写 Python 代码：\n\n{requirement}"

        current_code = coder_chain.invoke({"input": coder_input})

        # 清理代码中可能存在的 Markdown 标记
        if current_code.startswith("```python"):
            current_code = current_code[len("```python"):].strip()
        if current_code.startswith("```"):
            current_code = current_code[3:].strip()
        if current_code.endswith("```"):
            current_code = current_code[:-3].strip()

        print(f"[编码者] 代码输出完成（{len(current_code)} 字符）")

        # 审查智能体检查代码
        print(f"\n[审查者] 正在审查代码...")
        try:
            review_result = reviewer_chain.invoke({
                "code": current_code,
                "previous_review": previous_review,
                "format_instructions": review_parser.get_format_instructions(),
            })
            print(f"[审查者] 评分：{review_result.score}/10")
            print(f"[审查者] 是否通过：{'是' if review_result.passed else '否'}")
        except Exception as e:
            # 审查输出解析失败时的降级处理
            print(f"[审查者] 输出解析失败：{e}")
            review_result = CodeReview(
                passed=False,
                score=5,
                issues=["审查输出格式异常"],
                suggestions=["请确保代码包含完整的 docstring 和类型标注"],
                summary=f"审查输出解析失败，建议改进代码规范性。错误：{str(e)[:100]}",
            )

        iteration_history.append({
            "iteration": iteration,
            "code_length": len(current_code),
            "score": review_result.score,
            "passed": review_result.passed,
            "issues_count": len(review_result.issues),
        })

        if review_result.passed:
            print(f"\n{'=' * 60}")
            print(f"  代码通过审查！总迭代次数：{iteration}")
            print(f"  最终评分：{review_result.score}/10")
            print(f"{'=' * 60}")
            break

        # 未通过，将审查意见传递给下一轮编码者
        previous_review = (
            f"评分：{review_result.score}/10\n"
            f"问题：{'; '.join(review_result.issues)}\n"
            f"建议：{'; '.join(review_result.suggestions)}\n"
            f"总结：{review_result.summary}"
        )

    return {
        "requirement": requirement,
        "final_code": current_code,
        "final_score": review_result.score,
        "passed": review_result.passed,
        "total_iterations": len(iteration_history),
        "iteration_history": iteration_history,
    }

if __name__ == "__main__":
    result = code_and_review(
        requirement=(
            "请实现一个 Python 函数，用于计算两个日期之间的工作日天数"
            "（排除周六和周日）。函数签名：def count_business_days(start_date, end_date)，"
            "参数为 datetime.date 类型，返回整数。需要包含输入校验和异常处理。"
        ),
        max_iterations=3,
    )
    print(f"\n最终评分：{result['final_score']}/10")
    print(f"是否通过：{'是' if result['passed'] else '否'}")
    print(f"总迭代次数：{result['total_iterations']}")
    print(f"\n--- 最终代码 ---\n{result['final_code']}")
```

**代码解读**

**结构化审查输出**：审查智能体的输出使用 Pydantic 模型（`CodeReview`）约束，通过 `PydanticOutputParser` 确保每次审查都包含评分、问题列表、改进建议等标准化字段，避免审查意见格式混乱，也让编码智能体能够精确解析。

**迭代终止条件**：循环有双重终止条件——审查通过（`passed=True`）或达到最大迭代次数（`max_iterations`），确保系统不会陷入无限循环。

**降级处理**：当审查输出无法解析为 Pydantic 模型时，系统提供默认的降级审查结果，保证流水线不会因单次解析失败而崩溃。

**迭代历史记录**：每次迭代的评分、问题数量、代码长度都被记录下来，便于事后分析和审计。

### 18.3.3 规划者 + 执行者协作

第三个案例是规划者 + 执行者的**分层协作模式**。它借鉴第17章的 Plan-and-Execute 架构：规划智能体把复杂任务分解为可执行的子任务列表，执行智能体逐一完成每个子任务。

```python
"""
代码18-3：规划者 + 执行者协作模式（简化实现）
========================================
环境依赖：
    pip install -r requirements.txt（LangChain 1.x，版本口径见 0.5 节）
运行前置：
    1. 已按 0.5 节在 .env 中配置 OPENAI_API_KEY 与 OPENAI_MODEL
    2. Python 3.13+
"""

import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

class TaskPlan(BaseModel):
    """规划智能体输出的任务计划"""
    goal: str = Field(description="总体目标描述")
    subtasks: list[str] = Field(description="子任务列表，每个子任务用一句话描述")
    dependencies: str = Field(description="子任务之间的依赖关系说明")

planner_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是一位项目管理专家。你的职责是将复杂任务分解为可执行的子任务计划。\n\n"
     "输出要求：\n"
     "1. 每个子任务应该独立可执行\n"
     "2. 明确标注子任务之间的依赖关系\n"
     "3. 子任务数量控制在 3-5 个\n"
     "4. 每个子任务描述清晰具体，包含预期产出"),
    ("human", "请为以下任务制定执行计划：\n\n{task_description}\n\n{format_instructions}"),
])

plan_parser = JsonOutputParser(pydantic_object=TaskPlan)
planner_chain = planner_prompt | model | plan_parser

executor_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是一位高效的执行专家。你将收到一个具体的子任务，请认真完成并输出结果。\n"
     "如果提供了之前子任务的结果作为上下文，请参考这些上下文确保结果的一致性。"),
    ("human",
     "当前子任务：{subtask}\n\n"
     "已完成的前置任务结果：\n{previous_results}\n\n"
     "请执行当前子任务并输出结果。"),
])
executor_chain = executor_prompt | model | StrOutputParser()

def plan_and_execute(task_description: str) -> dict:
    """规划者 + 执行者协作入口。"""
    print("[规划者] 正在分析任务并制定执行计划...")

    plan = planner_chain.invoke({
        "task_description": task_description,
        "format_instructions": plan_parser.get_format_instructions(),
    })

    print(f"[规划者] 计划制定完成，共 {len(plan['subtasks'])} 个子任务：")
    for i, subtask in enumerate(plan["subtasks"], 1):
        print(f"  {i}. {subtask}")

    results = []
    previous_results_text = "无（这是第一个子任务）"

    for i, subtask in enumerate(plan["subtasks"], 1):
        print(f"\n[执行者] 正在执行子任务 {i}/{len(plan['subtasks'])}：{subtask}")
        result = executor_chain.invoke({
            "subtask": subtask,
            "previous_results": previous_results_text,
        })
        results.append({"subtask": subtask, "result": result})
        print(f"[执行者] 子任务 {i} 完成（{len(result)} 字）")
        # 累积已完成结果作为后续子任务上下文，控制上下文长度
        previous_results_text += f"\n\n子任务{i}（{subtask}）的结果：\n{result[:500]}"

    return {"plan": plan, "results": results, "total_subtasks": len(plan["subtasks"])}

if __name__ == "__main__":
    result = plan_and_execute(
        "请帮我设计一个企业级 RAG（检索增强生成）系统的技术方案，"
        "包括架构设计、技术选型、性能优化策略和部署方案。"
    )
    print(f"\n总体目标：{result['plan']['goal']}")
    print(f"子任务数量：{result['total_subtasks']}")
```

规划者 + 执行者模式的核心价值是**将决策与执行分离**：规划智能体专注"做什么"和"按什么顺序做"的战略层面，执行智能体专注"怎么做"的战术层面。一个重要扩展方向是**动态重规划（Dynamic Replanning）**——执行者发现子任务无法按计划完成时反馈给规划者，由规划者调整后续计划；在第20章学习 LangGraph 后，将看到如何用图结构优雅地实现动态重规划。

---

## 18.4 原理剖析：LangChain 多智能体的局限与 LangGraph 的定位

前三节学习了使用 LangChain 构建多智能体系统的方法。通过组合式设计、LCEL 管道和消息传递机制，可以实现顺序、并行、迭代和分层等多种模式。但在企业级应用中，LangChain 的多智能体方案会暴露出一些深层的架构局限。本节坦诚剖析这些局限，为进入 LangGraph 核心做认知准备。

### 18.4.1 状态管理复杂性

在 18.2.2 节中，我们通过 Python 字典实现共享状态。简单场景下可行，但随着智能体数量增加和协作逻辑复杂化，状态管理会迅速成为痛点。

**问题一：缺乏状态更新的原子性保障。** 当多个智能体需要更新同一状态字段时，LangChain 没有内置同步机制。同步 Python 中，受全局解释器锁（GIL）保护，简单的列表追加通常是安全的；但一旦切换到异步执行（`asyncio`），或者状态更新涉及读取-修改-写入的非原子操作，数据竞争问题就会浮现。

**问题二：状态变更历史不可追溯。** 使用字典作为共享状态时，每个字段只保留最新值，历史变更被覆盖。当需要回答"这个值是什么时候被谁修改的""修改前的值是什么"时无从追溯。最终输出不符合预期时，只能手动在每个智能体的输入输出处插入日志，还原状态变更链路。

**问题三：状态 Schema 的演进困难。** `TypedDict` 只是类型标注，不是运行时约束。不同智能体可能对同一字段有不同理解：一个写入字符串，另一个按字典列表遍历，运行时就会出现不符合预期的行为。

这些问题在 2-3 个智能体协作中尚可手动处理；当智能体数量增长、状态字段超过十个、协作逻辑包含循环和条件分支时，手动管理状态的复杂度和出错概率都会急剧上升。

### 18.4.2 流程控制困难

LangChain 的 LCEL 提供顺序（`RunnableSequence`）、并行（`RunnableParallel`）和条件分支（`RunnableBranch`）三种基本流程原语。简单链足够使用，但复杂多智能体场景暴露出两个关键缺陷。

**缺陷一：缺乏原生循环支持。** 18.3.2 节的编码者 + 审查者案例用 Python `for` 循环手动实现迭代。循环逻辑硬编码在函数中，不是声明式的；终止条件硬编码，无法根据中间状态动态调整；循环中插入额外步骤（如第 2 轮后插入安全扫描）会导致代码膨胀。LCEL 范式无法用声明式语法表达"循环执行智能体 A 和 B 直到满足条件"。

**缺陷二：条件分支表达能力有限。** `RunnableBranch` 面向简单的 if-else 场景。多智能体系统中的路由往往更复杂：需要根据执行结果动态选择下一个智能体、基于历史表现调整路由权重、部分分支并行部分串行、分支之间多层嵌套。这些在命令式循环中实现都会让逻辑变得混乱。

**缺陷三：缺乏错误恢复机制。** 单个智能体的失败不应导致整个系统崩溃，但链式执行模型中，一个智能体抛出异常默认会中断整条流水线。`with_fallbacks()` 提供链级降级；智能体级别的细粒度恢复——重试失败智能体、跳过非关键失败、回滚到上一个正常状态——在 LangChain 中没有原生支持。

### 18.4.3 为什么需要 LangGraph

上述局限不是 LangChain 的"缺陷"：LangChain 的设计初衷是提供大模型应用的基础组件和简单编排，复杂多智能体工作流引擎是另一个工具——**LangGraph** 的职责。

**LangGraph 解决状态管理问题。** LangGraph 通过显式的 `State` 定义（`TypedDict` 或 Pydantic 模型）提供强制状态 Schema。每个字段的类型、默认值和更新策略（Reducer）在图定义时声明，运行时强制执行；并行智能体同时写入同一字段时，由 Reducer 自动处理追加、覆盖或自定义合并。

```python
# LangGraph 的状态管理：显式 Schema + Reducer
from typing import TypedDict, Annotated
import operator

class MultiAgentState(TypedDict):
    messages: Annotated[list, operator.add]          # 并行写入时自动追加
    current_draft: str                                # 后写入覆盖先写入
    review_scores: Annotated[list, operator.add]     # 多个评审者评分自动收集
```

**LangGraph 解决循环和条件分支问题。** 图结构天然支持循环：节点之间可以形成环（Cycle），状态在环中流转直到满足终止条件；条件边（Conditional Edge）支持基于状态的任意 Python 函数作为路由条件。18.3.2 节中用 `for` 循环硬编码的迭代协作，在 LangGraph 中可以声明式表达为"编码节点 → 审查节点 → 条件边（通过则到 END，未通过则回到编码节点）"。

**LangGraph 解决错误恢复问题。** 检查点（Checkpoint）机制提供状态持久化：图执行每一步都保存检查点，节点执行失败时可以回滚到上一个正常检查点重新执行，而不必从头开始。这种"断点续传"能力在长时间运行的工作流中至关重要。

如图 18-11 所示，左侧是 LangChain 中手动循环加字典状态的命令式方案，右侧是 LangGraph 声明式节点、类型化状态与条件边检查点的图式方案。

```mermaid
flowchart LR
    subgraph L["LangChain 手动编排"]
        P1["Python 循环"] --> P2["字典状态"]
        P2 --> P3["命令式降级"]
    end
    subgraph R["LangGraph 图式编排"]
        G1["声明式节点"] --> G2["类型化状态"]
        G2 --> G3["条件边与检查点"]
    end
```

<p align="center"><b>图 18-11 手动编排与图式编排的演进对比</b></p>

至此，第三篇"智能体深度"形成完整逻辑链：第16章学习单智能体的构建——感知-决策-行动循环与工具调用；第17章学习单智能体的高级设计模式——ReAct、Plan-and-Execute、反思型智能体；第18章（本章）学习多智能体协作——协作拓扑、通信机制、LangChain 实现及其局限。从第四篇开始，第20章将从 LangGraph 的基础架构讲起，系统学习 State、Node、Edge、Graph 四个核心概念；第23章将深入 LangGraph 的多智能体编排能力，届时可以看到本章每个协作案例在图式编排中的更优雅实现。

---

## 18.5 本章小结

![本章核心要点总结](../assets/figures/fig-18-12.webp)

<p align="center"><b>图 18-12 本章核心要点总结</b></p>

本章完成了从单智能体到多智能体的认知跃迁，核心知识点回顾如下。

**适用边界**：多智能体不是默认选项。任务存在正交专业领域、需要独立审查闭环、子任务可以清晰切分时才适合拆分；单智能体加好工具通常更稳、更便宜、更好调试。引入多智能体必须正视链路延迟、Token 成本、调试复杂度和失败模式分散等隐性代价。

**三种主流拓扑**：主管-工人适合动态分派、工人职责单一；层级适合大规模、按领域分组的任务群，但要控制层数；并行评审适合多维度交叉验证，关键是维度正交和冲突仲裁。顺序流水线与对等协作作为补充模式存在，对等协作必须设置最大交互轮数兜底。

**通信与状态**：智能体间通过消息传递、共享状态、事件驱动三种机制通信。设计状态时要明确共享 `messages` 还是各自独立 state；短期记忆通过 checkpointer 加 `thread_id` 按子任务隔离。子智能体只向主管回流压缩后的最终结论或结构化字段，避免完整历史回填造成上下文爆炸。

**LangChain 实现**：顺序协作用 LCEL 管道，并行协作用 `RunnableParallel`，嵌套协作把 `create_agent` 生成的子智能体包装成工具函数，由主管 `create_agent(tools=[...])` 调用。三个实战案例分别覆盖顺序流水线、迭代闭环和分层协作。

**LangChain 的局限**：状态管理缺乏原子性保障、历史追溯和 Schema 约束；流程控制缺乏原生循环、复杂分支和错误恢复。这些是设计定位的差异——复杂多智能体工作流编排是 LangGraph 的职责。

**关键概念速查表**

| 概念 | 核心要点 | 关联章节 |
|------|---------|---------|
| 多智能体系统（MAS） | 多智能体分工协作，突破单智能体能力边界 | 本章 |
| 主管-工人拓扑 | 主管分派任务、协调调度、回收结果 | 本章 18.1.3 |
| 层级拓扑 | 多层主管嵌套，按领域分组收敛控制范围 | 本章 18.1.3 |
| 并行评审拓扑 | 多路独立评审后汇总，支持交叉验证 | 本章 18.1.3 |
| 消息传递 | 智能体间通过 Message 对象交换信息 | 本章 18.2.1 |
| 共享状态 | 全局字典作为智能体间的信息公告板 | 本章 18.2.2 |
| 上下文回流 | 子智能体只回传压缩结论，避免上下文爆炸 | 本章 18.2.3 |
| 嵌套智能体 | 外层主管把子智能体作为工具调用 | 本章 18.2.6 |
| 迭代协作闭环 | 编码 → 审查 → 改进的循环直到质量达标 | 本章 18.3.2 |
| 状态 Reducer | LangGraph 中并行写入的合并策略 | 第20章 |
| 条件边（Conditional Edge） | LangGraph 中基于状态的动态路由 | 第20章 |
| 检查点（Checkpoint） | LangGraph 中的状态持久化和回滚机制 | 第22章 |

---

## 18.6 常见误区与避坑指南

| 误区 | 正确做法 |
|------|----------|
| 任务还没跑通单智能体，就急着拆成多智能体 | 先打磨单智能体的工具、提示词和评估基线；确认单智能体在专业分工或审查闭环上触到瓶颈后再拆分 |
| 在多智能体系统中让所有智能体共享同一个聊天模型实例 | 每个智能体使用独立的模型实例，配置不同的 temperature 和系统提示，保证行为差异化 |
| 把子智能体的完整消息历史回填给主管 | 只回流最终消息、结构化结论或摘要，约定字段与长度上限，避免主管上下文爆炸 |
| 将智能体输出直接作为另一个智能体的 SystemMessage 传递 | 智能体间传递信息使用 HumanMessage 包装；SystemMessage 只用于定义角色身份，不承载动态数据 |
| 在共享状态中存储智能体的完整对话历史 | 共享状态只存关键结果数据；内部对话历史保留为独立状态，避免状态膨胀 |
| 不设置最大迭代次数就构建迭代协作循环 | 所有循环都必须设置最大迭代次数作为安全兜底，防止无限交互导致 Token 耗尽和超时 |
| 子任务不做 thread 隔离，共用同一个会话记忆 | 主管会话与各子任务使用不同的 `thread_id`，子任务短期记忆彼此隔离；跨 thread 长期记忆使用 Store |
| 试图在 LangChain 中实现复杂条件路由和动态重规划 | 简单顺序和并行协作用 LangChain 足够；涉及循环、复杂分支、动态重规划的场景迁移到 LangGraph |
| 使用 PydanticOutputParser 时不处理解析异常 | 始终配置降级处理（fallback），大模型输出格式不保证完全符合 Schema |
| 在顺序协作中忽略智能体间的字段名映射 | 每个链的输入变量名可能不同，需要显式字段适配，否则会导致 KeyError |
| 认为多智能体一定能提升输出质量 | 多智能体的价值在于专业分工和质量闭环；任务简单到单智能体即可高质量完成时，引入多智能体反而增加延迟和成本 |
