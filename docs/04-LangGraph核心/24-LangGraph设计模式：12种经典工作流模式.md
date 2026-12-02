# 第24章 LangGraph设计模式：12种经典工作流模式

> **章节概述**：本章是第四篇"LangGraph核心"从"经验"上升到"方法论"的关键章节。经过前3章对LangGraph基础语法、复杂工作流和多智能体工作流的深入学习，读者已经掌握了构建各类工作流的技术能力。本章将这些实战经验提炼为12种经过验证的设计模式，每种模式不是简单的代码模板，而是从问题场景出发、经过工程实践反复打磨的解决方案。掌握这些模式，意味着从"能写出LangGraph代码"跃升到"能设计出优秀的LangGraph工作流架构"。
>
> **前置知识**：第21章LangGraph基础（State/Node/Edge核心概念与图构建）、第22章LangGraph进阶（条件边、子图、检查点）、第23章LangGraph高阶（多智能体工作流与Agent集成）
>
> **版本要求**：本章所有代码基于 LangGraph 1.x、LangChain 1.x、Python 3.13+（推荐 3.13 或 3.14；LangChain 1.x / LangGraph 1.x 自身最低要求为 Python 3.11，本书统一在 3.13 上验证；各包版本口径见 0.5 节版本说明）；模型名统一从环境变量 `OPENAI_MODEL` 读取，配置见 0.5 节
>
> **学习目标**：
> - 系统掌握LangGraph的12种经典设计模式，理解每种模式的问题场景、解决方案结构和适用边界
> - 能够根据业务需求选择合适的模式，并灵活组合多种模式构建复杂工作流
> - 理解模式间的组合关系与演进路径，建立LangGraph工作流设计的方法论体系
> - 识别并纠正常见的设计反模式，培养工程化的工作流架构思维

---

## 24.1 模式概述：从经验到方法论

### 24.1.1 什么是设计模式？为什么LangGraph需要设计模式？

在传统软件工程中，**设计模式（Design Pattern）** 是针对特定类型问题的通用、可复用的解决方案。1994年，Erich Gamma等四位作者（被业界称为"GoF四人组"）在经典著作《设计模式：可复用面向对象软件的基础》中系统总结了23种面向对象设计模式——单例、工厂、策略、观察者——这些模式彻底改变了软件工程的思考方式。设计模式的价值不在于代码本身，而在于它提供了一种**共享的架构词汇表**和**经过验证的解决思路**。

LangGraph作为图式工作流编排框架，其开发场景与传统面向对象软件有本质的不同。传统设计模式解决的是"对象之间如何协作"的问题，而LangGraph设计模式解决的是**"节点、边和状态如何组织才能高效完成复杂AI任务"**的问题。具体而言，两者的差异体现在三个层面：

**第一，控制流的不确定性。** 传统软件的控制流在编译时就已经确定，而LangGraph工作流中的条件边依赖于大模型的输出——模型可能返回不同的分类结果、不同的工具调用请求、不同的质量评估分数——这使得工作流的执行路径本质上是概率性的。设计模式必须为这种不确定性提供结构化的应对策略。

**第二，状态的动态演进。** 传统软件的状态通常是确定性的数据结构变更，而LangGraph工作流的状态可能在每次迭代中被大模型"创造性地"修改。反思模式中的"生成—评估—改进"循环、循环模式中的迭代收敛——这些都需要精心设计的状态管理策略。

**第三，多智能体的协作复杂性。** 当工作流涉及多个Agent时，协调它们之间的任务分配、信息传递、冲突解决成为核心挑战。这远远超出了传统设计模式中"观察者模式"或"中介者模式"所能覆盖的范畴。

因此，LangGraph需要一套**专属的设计模式体系**——它借鉴了传统设计模式的方法论思想（问题→解决方案→适用条件→反模式），但针对大模型应用的特点进行了全面的重新定义。

### 24.1.2 12种模式的分类框架

本书提炼的12种LangGraph设计模式按照**控制流复杂度**和**协作维度**分为四大类：

**基础模式（Foundation Patterns）**——解决工作流中最基本的控制流组织问题。顺序模式处理线性流水线，路由模式处理条件分发，并行模式处理并发执行。这三种模式是构建一切复杂工作流的基石，几乎每个LangGraph项目都会用到其中至少一种。

**迭代模式（Iteration Patterns）**——解决需要重复执行的工作流场景。循环模式实现迭代优化，重试模式处理失败恢复，反思模式实现自我改进。迭代模式的核心挑战是**终止保证**——如何确保循环不会无限执行。

**编排模式（Orchestration Patterns）**——解决复杂任务的分解与协调问题。编排器模式实现中心调度，级联模式实现逐层精炼，Map-Reduce模式实现分而治之。编排模式的核心挑战是**任务划分**——如何将一个大任务切分为多个可独立处理的子任务。

**协作模式（Collaboration Patterns）**——解决多Agent之间的协作与冲突问题。监督者模式实现层级管理，对等协作模式实现自主协作，仲裁者模式实现冲突裁决。协作模式的核心挑战是**决策权分配**——谁有权做什么决定。

如图 24-1 所示，12 种模式按控制流形态归入四类：线性类处理无分支的顺序流转，分支类处理条件分发与并发扇出，循环类处理迭代、重试与反思，协作类处理多角色分工与裁决。

![12 种工作流模式选型总览](../assets/figures/fig-24-1.webp)

<p align="center"><b>图 24-1 12 种工作流模式选型总览</b></p>

### 24.1.3 模式间的组合关系与演进路径

12种模式并非孤立存在，它们之间存在清晰的**组合关系（Composition Relationship）** 和**演进路径（Evolution Path）**。

**组合关系**指的是多种模式可以在同一个工作流中共存。一个典型的例子是：使用编排器模式作为顶层架构，每个子任务使用顺序模式执行，子任务失败时使用重试模式恢复，子任务结果不满意时使用反思模式改进。这种组合不是随意的拼凑，而是有结构的嵌套——编排模式负责"谁来做什么"，迭代模式负责"做到什么程度"，基础模式负责"具体怎么做"。

**演进路径**指的是随着项目复杂度的增长，工作流设计会自然地从简单模式向复杂模式演进。一个典型的演进路径是：从顺序模式起步（线性处理）→ 引入路由模式（条件分支）→ 引入并行模式（性能优化）→ 引入循环模式（迭代改进）→ 引入编排器模式（多任务协调）→ 引入监督者模式（多Agent管理）。每次演进都是由业务需求驱动的——不是因为复杂模式更好，而是因为简单的模式已经无法满足需求。

```mermaid
flowchart LR
    S["顺序模式"] --> R["路由模式"]
    R --> P["并行模式"]
    P --> C["循环模式"]
    C --> O["编排器模式"]
    O --> K["监督者模式"]
```

<p align="center"><b>图 24-2 模式复杂度演进路径</b></p>

理解模式间的组合关系和演进路径，有助于读者在实际项目中做出合理的模式选择——既不过度设计（简单场景硬套复杂模式），也不设计不足（复杂场景强用简单模式）。

---

## 24.2 基础模式

基础模式是LangGraph工作流设计的地基。掌握这三种模式，就掌握了构建绝大多数工作流的基本能力。

### 24.2.1 顺序模式（Sequential Pattern）：线性流水线

**定义与核心结构**

在许多大模型应用场景中，任务的处理流程是固定的、线性的：先做A，再做B，最后做C。例如，一个标准的RAG问答系统：先检索相关文档，再构建提示词，最后调用模型生成回答。这三个步骤的执行顺序是确定的，每一步的输出是下一步的输入，无需条件分支，无需循环。

在传统软件工程中，这对应**管道模式（Pipeline Pattern）**——数据沿着一系列处理阶段顺序流动。在LangChain中，LCEL的管道操作符`|`天然支持这种线性编排。LangGraph的顺序模式是这一思想的图化表达。

顺序模式的结构极其简洁：节点按照固定的线性顺序排列，每两个相邻节点之间通过普通边（Normal Edge）连接。数据从`START`开始，依次流经每个节点，最终到达`END`。其参与者角色包括：入口节点接收初始输入执行第一步；中间节点接收上游输出执行中间处理并向下游传递；终端节点执行最后一步处理并产生最终输出。

**结构图**

如图 24-3 所示，顺序模式是一条无分支、无回环的节点链，相邻节点以普通边相连。

```mermaid
flowchart LR
    ST["START"] --> A["Node_A"]
    A --> B["Node_B"]
    B --> C["Node_C"]
    C --> ED["END"]
```

<p align="center"><b>图 24-3 顺序模式线性流水线</b></p>

**状态定义与实现要点**

```python
"""
顺序模式（Sequential Pattern）核心代码模板
演示：文档摘要生成的三阶段线性流水线
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class SequentialState(TypedDict):
    raw_text: str          # 原始文档文本
    key_points: str        # 提取的关键要点
    summary: str           # 最终摘要
    quality_score: float   # 质量评分

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def extract_key_points(state: SequentialState) -> dict:
    """阶段1：从原始文档中提取关键要点"""
    response = model.invoke([
        {"role": "system", "content": "你是一个专业的文档分析师。请从以下文档中提取5个关键要点，每个要点一句话。"},
        {"role": "user", "content": state["raw_text"]}
    ])
    return {"key_points": response.content}

def generate_summary(state: SequentialState) -> dict:
    """阶段2：基于关键要点生成结构化摘要"""
    response = model.invoke([
        {"role": "system", "content": "你是一个专业的摘要撰写者。基于关键要点，撰写200字以内的结构化摘要。"},
        {"role": "user", "content": f"关键要点：\n{state['key_points']}\n\n原始文档：\n{state['raw_text']}"}
    ])
    return {"summary": response.content}

def evaluate_quality(state: SequentialState) -> dict:
    """阶段3：评估摘要质量"""
    response = model.invoke([
        {"role": "system", "content": "你是质量评审员。对摘要质量打分（0-1之间的小数），只返回数字。"},
        {"role": "user", "content": f"原始文档：\n{state['raw_text']}\n\n摘要：\n{state['summary']}"}
    ])
    return {"quality_score": float(response.content.strip())}

builder = StateGraph(SequentialState)
builder.add_node("extract", extract_key_points)
builder.add_node("summarize", generate_summary)
builder.add_node("evaluate", evaluate_quality)
builder.add_edge(START, "extract")
builder.add_edge("extract", "summarize")
builder.add_edge("summarize", "evaluate")
builder.add_edge("evaluate", END)
graph = builder.compile()
```

**适用场景与反例**

适用条件：（1）处理步骤固定且数量较少（通常2-5步）；（2）每一步的输入完全来自上游输出或共享状态；（3）不需要条件分支或循环。

反例（反模式）：将分支逻辑硬编码到顺序模式的节点中（例如在节点内部使用 if-else 决定调用不同模型），导致节点职责不单一；需要分流时应改用路由模式。

与 LCEL Chain 的对比：

| 对比维度 | LCEL Chain | LangGraph顺序模式 |
|---------|-----------|-----------------|
| 数据流 | 上一步完整输出作为下一步完整输入 | 通过共享State传递，节点可读取和更新任意字段 |
| 状态管理 | 无状态，每步只能传递单一数据 | 有状态，State中累积所有中间结果 |
| 可扩展性 | 扩展为条件分支或循环需要重构 | 只需添加新节点和边，无需修改现有结构 |
| 可观测性 | LangSmith追踪粒度为整个Chain | LangSmith追踪粒度为每个节点，可单独调试 |
| 适用场景 | 简单线性处理管道（2-4步） | 可能演进的线性流程，或需要保留中间状态的场景 |

### 24.2.2 路由模式（Router Pattern）：条件分发

**定义与核心结构**

在实际应用中，工作流经常需要根据输入内容或中间结果动态选择不同的处理路径。例如，客服系统需要根据用户问题的类型路由到不同的处理流程；代码助手需要根据代码语言选择不同的分析工具。核心需求是**条件分发（Conditional Dispatching）**。在传统软件工程中对应**策略模式（Strategy Pattern）**的思想：定义一系列算法，将它们封装起来，并使它们可互换。在LangGraph中，路由模式通过**条件边（Conditional Edge）**实现。

路由模式由三个核心角色组成：路由判断节点分析当前状态，产出路由决策（通常是分类标签或路由键）；路由函数根据路由决策返回下一个目标节点的名称；分支节点承载每条分支的处理逻辑，彼此独立、互不干扰。

路由模式与传统 if-else 的关键区别在于：**路由决策是图的结构级行为，而非节点内部的代码级行为。** 这意味着路由走向在 LangGraph Studio 中可视化可见，在 LangSmith 中可独立追踪，在代码层面可独立测试每条分支。路由函数应满足三条设计原则：完备性（覆盖所有可能输入，含一条默认路由）、确定性（相同状态输入返回相同结果）、简洁性（只做判断，不做处理）。

**结构图**

如图 24-4 所示，路由判断节点经路由函数分发到技术、账单、投诉三条独立分支，各分支处理完毕后汇聚到 END。

```mermaid
flowchart TB
    ST["START"] --> R["Router 路由判断"]
    R --> A["Branch_A 技术问题"]
    R --> B["Branch_B 账单问题"]
    R --> C["Branch_C 投诉建议"]
    A --> ED["END"]
    B --> ED
    C --> ED
```

<p align="center"><b>图 24-4 路由模式条件分发</b></p>

**状态定义与实现要点**

```python
"""
路由模式（Router Pattern）核心代码模板
演示：客服系统的多路问题分发
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class RouterState(TypedDict):
    user_question: str
    question_type: str
    response: str

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def classify_question(state: RouterState) -> dict:
    """路由判断节点：对用户问题进行分类"""
    response = model.invoke([
        {"role": "system", "content": (
            "你是一个问题分类器。将用户问题分类为以下类型之一：\n"
            "technical - 技术问题\nbilling - 账单问题\ncomplaint - 投诉建议\n"
            "只返回类型名称。"
        )},
        {"role": "user", "content": state["user_question"]}
    ])
    return {"question_type": response.content.strip().lower()}

def handle_technical(state: RouterState) -> dict:
    """技术分支：处理技术问题"""
    response = model.invoke([
        {"role": "system", "content": "你是技术支持专家。详细解答技术问题，提供排查步骤。"},
        {"role": "user", "content": state["user_question"]}
    ])
    return {"response": response.content}

def handle_billing(state: RouterState) -> dict:
    """账单分支：处理账单问题"""
    response = model.invoke([
        {"role": "system", "content": "你是账单客服。解答账单问题。"},
        {"role": "user", "content": state["user_question"]}
    ])
    return {"response": response.content}

def handle_complaint(state: RouterState) -> dict:
    """投诉分支：处理投诉建议"""
    response = model.invoke([
        {"role": "system", "content": "你是客户关系经理。倾听投诉并给出跟进方案。"},
        {"role": "user", "content": state["user_question"]}
    ])
    return {"response": response.content}

def route_question(state: RouterState) -> Literal["technical", "billing", "complaint"]:
    """路由函数：完备性保证——含默认路由"""
    qt = state.get("question_type", "technical")
    if qt not in ("technical", "billing", "complaint"):
        return "technical"  # 默认路由
    return qt

builder = StateGraph(RouterState)
builder.add_node("classify", classify_question)
builder.add_node("technical", handle_technical)
builder.add_node("billing", handle_billing)
builder.add_node("complaint", handle_complaint)
builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route_question, {
    "technical": "technical", "billing": "billing", "complaint": "complaint"
})
builder.add_edge("technical", END)
builder.add_edge("billing", END)
builder.add_edge("complaint", END)
graph = builder.compile()
```

**适用场景与反例**

适用条件：（1）存在明确的分类判断点；（2）不同分类对应不同处理逻辑；（3）分类结果可确定产出；（4）分支数量 2-5 个。分支较多时可嵌套路由——在分支内再次路由（如技术问题→网络/软件/硬件），但嵌套层数不宜超过 3 层，否则应重构为编排器模式。

反例（反模式）：在路由判断节点中直接执行处理逻辑（如分类时顺便生成回复），违反职责分离原则。

### 24.2.3 并行模式（Parallel Pattern）：并发执行

**定义与核心结构**

许多AI应用需要对同一输入执行多个独立处理任务。例如一篇文档需要同时生成摘要、提取关键词、进行情感分析。这些任务之间没有数据依赖，可并行执行降低总耗时。对应传统软件工程中的**扇出/扇入模式（Fan-out/Fan-in Pattern）**。在LangChain中`RunnableParallel`提供基础并行能力，LangGraph的并行模式在此基础上提供更强大的状态管理和结果合并策略。LangGraph 的 `Send` API 实现**动态并行（Dynamic Parallelism）**——运行时根据输入决定并行分支数量和参数。

**结构图**

如图 24-5 所示，并行模式分为扇出分发、并行执行、扇入合并三个阶段：上游输入同时进入多个 Worker，各自独立处理后在 Merge 节点汇合。

```mermaid
flowchart LR
    ST["START"] --> WA["Worker_A"]
    ST --> WB["Worker_B"]
    ST --> WC["Worker_C"]
    WA --> MG["Merge 合并"]
    WB --> MG
    WC --> MG
    MG --> ED["END"]
```

<p align="center"><b>图 24-5 并行模式 Fan-out/Fan-in</b></p>

**状态定义与实现要点**

```python
"""
并行模式（Parallel Pattern）核心代码模板
演示：多维度文档分析——同时执行摘要、关键词提取、情感分析
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langgraph.constants import Send
from langchain_openai import ChatOpenAI

class ParallelState(TypedDict):
    document: str
    analyses: Annotated[list, operator.add]  # 追加合并策略
    merged_result: str

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def summary_worker(state: ParallelState) -> dict:
    """并行分支1：生成文档摘要"""
    response = model.invoke([
        {"role": "system", "content": "请用3句话总结文档核心内容。"},
        {"role": "user", "content": state["document"]}
    ])
    return {"analyses": [{"type": "summary", "result": response.content}]}

def keyword_worker(state: ParallelState) -> dict:
    """并行分支2：提取关键词"""
    response = model.invoke([
        {"role": "system", "content": "提取10个最重要的关键词，逗号分隔。"},
        {"role": "user", "content": state["document"]}
    ])
    return {"analyses": [{"type": "keywords", "result": response.content}]}

def sentiment_worker(state: ParallelState) -> dict:
    """并行分支3：情感分析"""
    response = model.invoke([
        {"role": "system", "content": "分析文档情感倾向，返回正面/中性/负面及理由。"},
        {"role": "user", "content": state["document"]}
    ])
    return {"analyses": [{"type": "sentiment", "result": response.content}]}

def merge_results(state: ParallelState) -> dict:
    """合并节点：整合分析报告"""
    analyses = state["analyses"]
    parts = [f"【{item['type']}】\n{item['result']}" for item in analyses]
    return {"merged_result": "\n\n".join(parts)}

builder = StateGraph(ParallelState)
builder.add_node("summary", summary_worker)
builder.add_node("keywords", keyword_worker)
builder.add_node("sentiment", sentiment_worker)
builder.add_node("merge", merge_results)
# Fan-out
builder.add_edge(START, "summary")
builder.add_edge(START, "keywords")
builder.add_edge(START, "sentiment")
# Fan-in
builder.add_edge("summary", "merge")
builder.add_edge("keywords", "merge")
builder.add_edge("sentiment", "merge")
builder.add_edge("merge", END)
graph = builder.compile()
```

**结果合并策略**

并行模式核心难点在于**"如何合并"**。LangGraph通过**Reducer机制**提供三种合并策略：

**追加合并（Append Reducer）**：`Annotated[list, operator.add]`，多分支值自动追加。最常用。

**覆盖合并（Overwrite，默认）**：后写入覆盖先写入。并行场景下覆盖顺序不确定，**不建议使用**。

**自定义合并（Custom Reducer）**：如投票、去重等复杂逻辑。

```python
from collections import Counter
def vote_reducer(existing: list, new_value: list) -> list:
    """自定义Reducer：多数投票合并"""
    combined = (existing or []) + new_value
    votes = Counter(item["vote"] for item in combined)
    winner = votes.most_common(1)[0][0]
    return [item for item in combined if item["vote"] == winner]
```

**适用场景与反例**

适用条件：（1）多个独立处理任务；（2）共享相同输入或同一上游；（3）顺序不影响结果；（4）性能是关注点。

反例（反模式）：在并行分支间引入隐式依赖；若存在依赖应使用顺序模式。

---

## 24.3 迭代模式

迭代模式为LangGraph工作流引入**循环执行**能力。在AI应用中，许多任务需要反复迭代、重试、反思，直到结果满足质量要求。迭代模式是LangGraph区别于LangChain Chain的核心优势之一。

### 24.3.1 循环模式（Loop Pattern）：迭代优化

**定义与核心结构**

许多AI任务需通过迭代逐步提升质量。如代码生成Agent反复修改代码直到通过测试；文档写作Agent反复润色直到达到发布标准。共同特点是**无法预知迭代次数，但可在每次迭代后判断是否满足终止条件**。对应传统软件的**迭代器模式（Iterator Pattern）**与**模板方法模式（Template Method Pattern）**结合。

终止条件推荐**三级终止策略**：（1）质量阈值：评估达标即退出；（2）最大迭代次数：安全兜底，`recursion_limit` 提供框架级保护；（3）收敛检测：连续 N 次迭代分数变化小于阈值时退出。

**结构图**

如图 24-6 所示，循环模式由处理节点与评估节点构成回环：评估满足条件则走向 END，不满足则回到处理节点继续迭代。

```mermaid
flowchart LR
    ST["START"] --> P["Process 处理"]
    P --> E["Evaluate 评估"]
    E --> Q{"终止条件"}
    Q -->|"满足"| ED["END"]
    Q -->|"不满足"| P
```

<p align="center"><b>图 24-6 循环模式迭代闭环与三级终止</b></p>

**状态定义与实现要点**

```python
"""
循环模式（Loop Pattern）核心代码模板
演示：代码生成Agent——迭代修改代码直到通过测试
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class LoopState(TypedDict):
    requirement: str       # 代码需求描述
    code: str              # 当前代码
    test_result: str       # 测试结果
    is_passing: bool       # 测试是否通过
    iteration: int         # 当前迭代次数
    feedback: str          # 测试反馈信息

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
MAX_ITERATIONS = 5

def generate_code(state: LoopState) -> dict:
    """处理节点：生成或修改代码"""
    if state.get("iteration", 0) == 0:
        prompt = f"请根据需求编写Python代码：\n{state['requirement']}\n只返回代码。"
    else:
        prompt = (f"需求：{state['requirement']}\n当前代码：\n{state['code']}\n"
                  f"反馈：{state['feedback']}\n请修复问题，只返回代码。")
    response = model.invoke([
        {"role": "system", "content": "你是Python开发者。按要求编写或修改代码。"},
        {"role": "user", "content": prompt}
    ])
    code = response.content.strip()
    if code.startswith("```"):
        code = code.split("\n", 1)[-1].rsplit("```", 1)[0]
    return {"code": code, "iteration": state.get("iteration", 0) + 1}

def run_tests(state: LoopState) -> dict:
    """评估节点：评估代码质量"""
    response = model.invoke([
        {"role": "system", "content": "你是代码审查员。正确返回PASSING，有问题返回FAILING并给修复建议。"},
        {"role": "user", "content": f"需求：{state['requirement']}\n代码：\n{state['code']}"}
    ])
    is_passing = "PASSING" in response.content.upper()
    return {"test_result": response.content, "is_passing": is_passing,
            "feedback": response.content if not is_passing else ""}

def should_continue(state: LoopState) -> str:
    """三级终止策略"""
    if state.get("is_passing", False): return "end"
    if state.get("iteration", 0) >= MAX_ITERATIONS: return "end"
    return "continue"

builder = StateGraph(LoopState)
builder.add_node("generate", generate_code)
builder.add_node("test", run_tests)
builder.add_edge(START, "generate")
builder.add_edge("generate", "test")
builder.add_conditional_edges("test", should_continue, {
    "continue": "generate", "end": END
})
graph = builder.compile()
```

**适用场景与反例**

适用条件：（1）需迭代提升质量；（2）有可量化评估标准；（3）无法预知迭代次数；（4）每次迭代能基于上次结果改进。收敛保证通过单调递减误差度量、有界状态空间、时间/资源预算实现终止，与理论计算机科学的**停机问题（Halting Problem）**相关。

反例（反模式）：在循环体内累积全部历史状态（如所有中间结果追加到消息列表），导致上下文溢出和 Token 暴涨；应只保留最近迭代状态。

### 24.3.2 重试模式（Retry Pattern）：失败重试

**定义与核心结构**

大模型应用不稳定性高。模型可能返回格式错误、API 限流 429 错误、工具调用超时。**瞬态故障（Transient Failure）**是常态。重试模式常与**断路器模式（Circuit Breaker Pattern）**配合使用：失败后指数退避等待，未超重试上限则回到操作节点，超上限则进入降级分支。

**结构图**

如图 24-7 所示，重试模式先执行操作；成功即结束，失败则退避等待，按重试上限判断回到操作还是走 Fallback 降级。

```mermaid
flowchart TB
    ST["START"] --> OP["Operation 操作"]
    OP --> R{"结果判断"}
    R -->|"成功"| ED["END"]
    R -->|"失败"| BO["Backoff 退避等待"]
    BO --> Q{"重试 < 上限?"}
    Q -->|"是"| OP
    Q -->|"否"| FB["Fallback 降级"]
    FB --> ED
```

<p align="center"><b>图 24-7 重试模式退避与降级</b></p>

**状态定义与实现要点**

```python
"""
重试模式（Retry Pattern）核心代码模板
演示：带指数退避的API调用重试与降级处理
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
import time, random
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class RetryState(TypedDict):
    task: str
    result: str
    error: str
    retry_count: int
    max_retries: int
    should_retry: bool
    used_fallback: bool

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
fallback_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def execute_operation(state: RetryState) -> dict:
    """受保护操作节点"""
    try:
        response = model.invoke([
            {"role": "system", "content": "你是精确的任务执行者。完成任务并以JSON返回。"},
            {"role": "user", "content": state["task"]}
        ])
        return {"result": response.content, "error": "",
                "should_retry": False, "retry_count": state.get("retry_count", 0)}
    except Exception as e:
        return {"result": "", "error": str(e),
                "should_retry": True, "retry_count": state.get("retry_count", 0) + 1}

def backoff_wait(state: RetryState) -> dict:
    """退避等待：指数退避 delay = min(base * 2^retry, max) + jitter"""
    rc = state.get("retry_count", 0)
    delay = min(1.0 * (2 ** (rc - 1)), 30.0)
    jitter = random.uniform(0, delay * 0.1)
    time.sleep(delay + jitter)
    return {}

def should_retry_or_fallback(state: RetryState) -> str:
    if not state.get("should_retry", False): return "success"
    if state.get("retry_count", 0) < state.get("max_retries", 3): return "retry"
    return "fallback"

def fallback_handler(state: RetryState) -> dict:
    """降级处理：使用更小更稳定的模型"""
    try:
        response = fallback_model.invoke([
            {"role": "system", "content": "你是任务执行者。尽力完成任务。"},
            {"role": "user", "content": state["task"]}
        ])
        return {"result": response.content, "used_fallback": True, "should_retry": False}
    except Exception as e:
        return {"result": f"降级也失败：{str(e)}", "used_fallback": True, "should_retry": False}

builder = StateGraph(RetryState)
builder.add_node("execute", execute_operation)
builder.add_node("backoff", backoff_wait)
builder.add_node("fallback", fallback_handler)
builder.add_edge(START, "execute")
builder.add_conditional_edges("execute", should_retry_or_fallback, {
    "success": END, "retry": "backoff", "fallback": "fallback"})
builder.add_edge("backoff", "execute")
builder.add_edge("fallback", END)
graph = builder.compile()
```

**适用场景与反例**

适用条件：（1）瞬态故障可能；（2）操作幂等或副作用可接受；（3）有降级方案。被重试操作必须幂等：对工具调用（发邮件、写数据库）需通过唯一请求 ID 去重或事务操作；同时应设置**重试预算（Retry Budget）**，限制时间窗口内总重试量，避免雪崩。

反例（反模式）：对永久性错误（参数错误、权限不足）也重试。

### 24.3.3 反思模式（Reflection Pattern）：自我改进

**定义与核心结构**

大模型单次输出质量难达生产标准。反思模式引入**自我批评（Self-Critique）**和**反馈驱动改进（Feedback-Driven Improvement）**，使工作流具备"反思—改进"认知能力。与循环模式的关键区别在于：循环只判断通过/不通过，反思产出**详细改进建议**，形成"批评→改进"闭环。

**结构图**

如图 24-8 所示，生成器产出草稿，评估器打分并给出意见；达标则定稿，不达标则把反馈交回生成器继续修改。

```mermaid
flowchart LR
    ST["START"] --> G["Generator 生成器"]
    G --> E["Evaluator 评估器"]
    E --> Q{"是否达标"}
    Q -->|"不达标"| G
    Q -->|"达标"| ED["END"]
```

<p align="center"><b>图 24-8 反思模式生成-评估闭环</b></p>

**状态定义与实现要点**

```python
"""
反思模式（Reflection Pattern）核心代码模板
演示：博客文章生成——生成器写文章，评估器审稿，迭代改进
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class ReflectionState(TypedDict):
    topic: str
    outline: str
    draft: str
    critique: str
    score: int
    iteration: int
    final_article: str

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.7)

def generate_draft(state: ReflectionState) -> dict:
    """生成器节点"""
    iteration = state.get("iteration", 0)
    if iteration == 0:
        prompt = (f"撰写技术博客。主题：{state['topic']}\n"
                  f"大纲：{state.get('outline','自由发挥')}\n1500字，含代码示例。")
    else:
        prompt = (f"主题：{state['topic']}\n草稿：\n{state['draft']}\n\n"
                  f"评审：\n{state['critique']}\n评分：{state['score']}/10\n请修改。")
    response = model.invoke([
        {"role":"system","content":"你是资深技术博客作者。"},
        {"role":"user","content":prompt}
    ])
    return {"draft": response.content, "iteration": iteration + 1}

def evaluate_draft(state: ReflectionState) -> dict:
    """评估器节点"""
    response = model.invoke([
        {"role":"system","content":"你是技术评审员。从技术准确性、深度、可读性、实用性评分(1-10)。格式：SCORE: X，然后详细意见。"},
        {"role":"user","content":f"主题：{state['topic']}\n文章：\n{state['draft']}"}
    ])
    content = response.content
    score = 5
    for line in content.split("\n"):
        if "SCORE:" in line.upper():
            try: score = int(line.split(":")[-1].strip())
            except ValueError: pass
            break
    return {"critique": content, "score": score}

def reflection_gate(state: ReflectionState) -> str:
    """反思门控"""
    if state.get("score", 0) >= 8 or state.get("iteration", 0) >= 3:
        return "accept"
    return "revise"

def finalize(state: ReflectionState) -> dict:
    return {"final_article": state["draft"]}

builder = StateGraph(ReflectionState)
builder.add_node("generate", generate_draft)
builder.add_node("evaluate", evaluate_draft)
builder.add_node("finalize", finalize)
builder.add_edge(START, "generate")
builder.add_edge("generate", "evaluate")
builder.add_conditional_edges("evaluate", reflection_gate, {
    "revise": "generate", "accept": "finalize"})
builder.add_edge("finalize", END)
graph = builder.compile()
```

**适用场景与反例**

评估维度应具体可量化，反馈可操作（指出问题和改进方向），评分保持一致（评估器使用 `temperature=0`）。Self-Refine、Reflexion 等研究均验证了反思机制在代码生成和推理任务上的有效性。

反例（反模式）：评估器只给二元判断不给改进建议——没有反馈的反思退化为简单重试。

---

## 24.4 编排模式

编排模式解决**复杂任务的分解与协调**问题。当任务过于复杂，无法由单个节点或单条流水线完成时，需要将任务拆分为多个子任务并协调执行顺序和数据流。

### 24.4.1 编排器模式（Orchestrator Pattern）：中心调度

**定义与核心结构**

在复杂 AI 应用中，顶层任务需分解为多个有依赖关系的子任务。如"研究报告生成"需文献检索→数据分析→撰写各章节→整合报告。对应传统软件的**协调者模式（Mediator Pattern）**。编排器 Agent 类似项目经理——负责规划和调度，不亲自执行；工作节点完成后回到编排器决定下一步。

**结构图**

如图 24-9 所示，编排器处于星形调度中心：向各 Worker 分发子任务，Worker 执行完毕后回传编排器，直至任务全部完成。

```mermaid
flowchart TB
    ST["START"] --> OC["Orchestrator 编排器"]
    OC --> WA["Worker_A"]
    OC --> WB["Worker_B"]
    OC --> WC["Worker_C"]
    WA --> OC
    WB --> OC
    WC --> OC
    OC --> ED["END"]
```

<p align="center"><b>图 24-9 编排器模式中心调度</b></p>

**状态定义与实现要点**

```python
"""
编排器模式（Orchestrator Pattern）核心代码模板
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
import json
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class OrchestratorState(TypedDict):
    research_topic: str
    plan: list
    current_task: str
    task_results: dict
    completed_tasks: list
    final_report: str
    is_complete: bool

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def orchestrator_node(state: OrchestratorState) -> dict:
    completed = state.get("completed_tasks", [])
    if not state.get("plan"):
        response = model.invoke([
            {"role":"system","content":"你是研究项目经理。制定任务计划，返回JSON数组：[{\"id\":\"task_id\",\"name\":\"任务名\",\"depends_on\":[]}]"},
            {"role":"user","content":state["research_topic"]}
        ])
        try: plan = json.loads(response.content)
        except: plan = [{"id":"search","name":"文献检索","depends_on":[]},{"id":"analyze","name":"数据分析","depends_on":["search"]},{"id":"write","name":"撰写报告","depends_on":["analyze"]}]
        return {"plan": plan}
    pending = [t for t in state["plan"] if t["id"] not in completed]
    if not pending: return {"is_complete": True}
    for task in pending:
        if all(d in completed for d in task.get("depends_on",[])):
            return {"current_task": task["id"]}
    return {"is_complete": True}

def search_literature(state):
    r = model.invoke([{"role":"system","content":"研究助理，列10个关键发现"},{"role":"user","content":state["research_topic"]}])
    return {"task_results":{**state.get("task_results",{}),"search":r.content},"completed_tasks":state.get("completed_tasks",[])+["search"]}

def analyze_data(state):
    sr = state.get("task_results",{}).get("search","")
    r = model.invoke([{"role":"system","content":"数据分析师，深度分析"},{"role":"user","content":f"主题：{state['research_topic']}\n文献：{sr}"}])
    return {"task_results":{**state.get("task_results",{}),"analyze":r.content},"completed_tasks":state.get("completed_tasks",[])+["analyze"]}

def write_report(state):
    ar = state.get("task_results",{})
    r = model.invoke([{"role":"system","content":"报告撰写者"},{"role":"user","content":f"主题：{state['research_topic']}\n数据：{ar}"}])
    return {"task_results":{**ar,"write":r.content},"completed_tasks":state.get("completed_tasks",[])+["write"],"final_report":r.content}

def route_task(state):
    if state.get("is_complete"): return "end"
    return {"search":"search","analyze":"analyze","write":"write"}.get(state.get("current_task",""),"end")

builder = StateGraph(OrchestratorState)
for n,f in [("orchestrator",orchestrator_node),("search",search_literature),("analyze",analyze_data),("write",write_report)]:
    builder.add_node(n, f)
builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", route_task, {"search":"search","analyze":"analyze","write":"write","end":END})
for w in ["search","analyze","write"]: builder.add_edge(w, "orchestrator")
graph = builder.compile()
```

**适用场景与反例**

适用条件：（1）任务可分解为有依赖关系的子任务；（2）执行顺序需动态决策。

反例（反模式）：编排器承担执行逻辑——编排器只决策不执行。

### 24.4.2 级联模式（Cascade Pattern）：逐层处理

**定义与核心结构**

需多层逐步精炼。如文档过滤：第一层快速筛选，第二层精细评估，第三层深度分析。每层数据量递减，处理深度递增。对应**责任链模式（Chain of Responsibility）**变体。

**结构图**

如图 24-10 所示，级联是一条逐层收窄的漏斗：粗筛、精筛、深度分析依次串联，每层只把通过的条目交给下一层。

```mermaid
flowchart LR
    ST["START"] --> L1["Layer_1 粗筛"]
    L1 --> L2["Layer_2 精筛"]
    L2 --> L3["Layer_3 深度分析"]
    L3 --> ED["END"]
```

<p align="center"><b>图 24-10 级联模式三层漏斗</b></p>

**状态定义与实现要点**

```python
"""
级联模式（Cascade Pattern）核心代码模板
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
import json
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class CascadeState(TypedDict):
    query: str
    candidates: list
    layer1_results: list
    layer2_results: list
    final_results: list

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def layer1_quick_filter(state):
    cands = state["candidates"]
    r = model.invoke([{"role":"system","content":"评估文档相关性(0-10)，返回JSON[{\"id\":0,\"score\":8}]"},{"role":"user","content":f"查询：{state['query']}\n{json.dumps([{'id':i,'t':c.get('title','')[:50]} for i,c in enumerate(cands)])}"}])
    try:
        scores = json.loads(r.content)
        passed = [cands[s["id"]] for s in scores if s.get("score",0)>=5 and s["id"]<len(cands)]
    except: passed = cands[:len(cands)//2]
    return {"layer1_results": passed}

def layer2_fine_filter(state):
    docs = state["layer1_results"]
    r = model.invoke([{"role":"system","content":"评估深度支持度，返回JSON[{\"id\":0,\"quality\":\"high\"}]"},{"role":"user","content":f"查询：{state['query']}\n{json.dumps([{'id':i,'c':d.get('content','')[:200]} for i,d in enumerate(docs)])}"}])
    try:
        q = json.loads(r.content)
        passed = [docs[x["id"]] for x in q if x.get("quality")=="high" and x["id"]<len(docs)]
    except: passed = docs[:max(1,len(docs)//3)]
    return {"layer2_results": passed}

def layer3_deep_analysis(state):
    analyzed = []
    for doc in state["layer2_results"]:
        r = model.invoke([{"role":"system","content":"提取关键信息，分析与查询的关系"},{"role":"user","content":f"查询：{state['query']}\n文档：{doc.get('content','')[:500]}"}])
        analyzed.append({"doc":doc,"analysis":r.content})
    return {"final_results": analyzed}

builder = StateGraph(CascadeState)
builder.add_node("layer1", layer1_quick_filter)
builder.add_node("layer2", layer2_fine_filter)
builder.add_node("layer3", layer3_deep_analysis)
builder.add_edge(START, "layer1"); builder.add_edge("layer1", "layer2")
builder.add_edge("layer2", "layer3"); builder.add_edge("layer3", END)
graph = builder.compile()
```

**适用场景与反例**

适用条件：（1）数据量大需逐层缩减；（2）处理成本逐层递增。

反例（反模式）：第一层过滤过激导致有价值数据被误淘汰。

### 24.4.3 Map-Reduce模式：分而治之

**定义与核心结构**

需处理大量独立数据项并汇总。如对 100 篇论文分别提取摘要后合并为文献综述。Map-Reduce 是最经典的并行处理范式：先拆分数据项，再对各项并行 Map，最后 Reduce 合并。

**结构图**

如图 24-11 所示，Map-Reduce 由 Split 扇出多个 Map 并行分支，各分支结果汇入 Reduce 统一合并。

```mermaid
flowchart LR
    ST["START"] --> SP["Split 拆分"]
    SP --> M1["Map chunk_1"]
    SP --> M2["Map chunk_2"]
    SP --> MN["Map chunk_n"]
    M1 --> RD["Reduce 合并"]
    M2 --> RD
    MN --> RD
    RD --> ED["END"]
```

<p align="center"><b>图 24-11 Map-Reduce 分而治之流程</b></p>

**状态定义与实现要点**

代码24-1：Map-Reduce 完整实现——多主题技术趋势分析

```python
"""
代码24-1：Map-Reduce完整实现——多主题技术趋势分析
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langgraph.constants import Send
from langchain_openai import ChatOpenAI

class OverallState(TypedDict):
    topics: list
    reports: Annotated[list, operator.add]
    final_report: str

class MapState(TypedDict):
    topic: str
    report: str

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.3)

def split_topics(state: OverallState) -> list:
    """Send API动态并行：运行时根据topics数量创建并行实例"""
    return [Send("analyze_topic", {"topic": t}) for t in state["topics"]]

def analyze_topic(state: MapState) -> dict:
    """Map节点：对单个主题深度分析"""
    r = model.invoke([
        {"role":"system","content":"技术趋势分析师。撰写300字分析报告：1.概述 2.发展阶段 3.应用场景 4.趋势预测"},
        {"role":"user","content":f"技术主题：{state['topic']}"}
    ])
    return {"reports": [{"topic": state["topic"], "report": r.content}]}

def merge_reports(state: OverallState) -> dict:
    """Reduce节点：合并为综合报告"""
    combined = "\n".join(f"【{item['topic']}】\n{item['report']}" for item in state["reports"])
    r = model.invoke([
        {"role":"system","content":"高级分析师。基于多份报告撰写综合趋势报告：1.共性趋势 2.协同/竞争关系 3.投资建议。800字内。"},
        {"role":"user","content":combined}
    ])
    return {"final_report": r.content}

builder = StateGraph(OverallState)
builder.add_node("split", lambda s: s)
builder.add_node("analyze_topic", analyze_topic)
builder.add_node("reduce", merge_reports)
builder.add_edge(START, "split")
builder.add_conditional_edges("split", split_topics, ["analyze_topic"])
builder.add_edge("analyze_topic", "reduce")
builder.add_edge("reduce", END)
graph = builder.compile()

if __name__ == "__main__":
    result = graph.invoke({
        "topics": ["大型语言模型", "检索增强生成(RAG)", "多智能体系统", "AI Agent工具调用", "小模型微调"],
        "reports": [], "final_report": ""
    })
    print("=== 综合技术趋势报告 ===")
    print(result["final_report"])
    print(f"\n共分析 {len(result['reports'])} 个主题")
```

**适用场景与反例**

适用条件：（1）数据可独立拆分；（2）各块处理互不依赖；（3）有明确合并逻辑。Map 阶段并行化以 `Send` API 为核心——运行时根据数据量动态决定并行数；Reduce 阶段本例用模型合成，更复杂的策略包括分层合并、加权合并、去重合并。

反例（反模式）：Reduce 阶段丢失 Map 结果的元数据。

---

## 24.5 协作模式

协作模式解决**多Agent之间的协作与冲突**问题。当工作流涉及多个具有不同角色和能力的Agent时，如何分配任务、协调行动、解决分歧，是协作模式需要回答的核心问题。

### 24.5.1 监督者模式（Supervisor Pattern）：层级管理

**定义与核心结构**

在多 Agent 系统中，需要一个"管理者"Agent 来协调多个"工作者"Agent 的工作。监督者与编排器模式有相似之处，但**核心区别**在于：编排器做**调度**（按预设计划执行），监督者做**决策**（根据实时情况动态管理）。监督者如同团队经理——不仅分配任务，还评估质量、决定是否返工、处理异常。

**结构图**

如图 24-12 所示，监督者处于层级中心：向研究员、写手、审查员分发任务，工作者完成后回到监督者，由它决定继续协作还是定稿。

```mermaid
flowchart TB
    ST["START"] --> SP["Supervisor 监督者"]
    SP --> A["Agent_A 研究员"]
    SP --> B["Agent_B 写手"]
    SP --> C["Agent_C 审查员"]
    A --> SP
    B --> SP
    C --> SP
    SP --> ED["END"]
```

<p align="center"><b>图 24-12 监督者模式层级管理</b></p>

**状态定义与实现要点**

代码24-2：Supervisor+Reflection 组合模式——多 Agent 协作内容生产系统

```python
"""
代码24-2：Supervisor+Reflection组合模式——多Agent协作内容生产系统
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL

本示例组合了监督者模式和反思模式：
- 监督者Agent管理研究员、写手、审查员三个工作者Agent
- 审查员对写手输出进行反思式评审，不合格则要求返工
- 监督者根据审查反馈决定是否需要写手修改
"""
import os
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class SupervisorState(TypedDict):
    task: str                                # 用户任务描述
    research: str                            # 研究员调研结果
    draft: str                               # 写手当前草稿
    review: str                              # 审查员评审意见
    review_score: int                        # 评审分数（1-10）
    messages: Annotated[list, operator.add]  # Agent通信记录
    iteration: int                           # 当前修改轮次
    final_output: str                        # 最终输出
    next_agent: str                          # 监督者决定的下一个Agent

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def supervisor_agent(state: SupervisorState) -> dict:
    """监督者节点：分析状态，决定下一步行动
    监督者核心职责是决策，不是执行
    """
    iteration = state.get("iteration", 0)
    score = state.get("review_score", 0)
    if not state.get("research"):
        decision = "researcher"
    elif not state.get("draft"):
        decision = "writer"
    elif score < 7 and iteration < 3:
        decision = "writer"       # 审查未通过，写手修改
    elif score >= 7 or iteration >= 3:
        decision = "done"
    else:
        decision = "reviewer"
    return {"next_agent": decision,
            "messages": [{"agent":"supervisor","action":decision,"score":score}]}

def researcher_agent(state: SupervisorState) -> dict:
    """研究员Agent：调研背景信息"""
    r = model.invoke([
        {"role":"system","content":"你是研究员。收集任务相关的背景信息、关键要点、事实和数据。"},
        {"role":"user","content":state["task"]}
    ])
    return {"research": r.content,
            "messages": [{"agent":"researcher","action":"completed"}]}

def writer_agent(state: SupervisorState) -> dict:
    """写手Agent：基于调研撰写或根据反馈修改"""
    iteration = state.get("iteration", 0)
    if iteration == 0 or not state.get("draft"):
        prompt = f"任务：{state['task']}\n调研：\n{state['research']}\n请撰写800字专业文章。"
    else:
        prompt = f"任务：{state['task']}\n草稿：\n{state['draft']}\n审查：\n{state['review']}\n评分：{state['review_score']}/10\n请修改。"
    r = model.invoke([
        {"role":"system","content":"你是专业写手。撰写或修改文章，确保准确深入可读。"},
        {"role":"user","content":prompt}
    ])
    return {"draft": r.content,
            "iteration": max(iteration, 1) + (1 if state.get("review") else 0),
            "messages": [{"agent":"writer","action":"write/revise"}]}

def reviewer_agent(state: SupervisorState) -> dict:
    """审查员Agent（反思模式的评估器角色）"""
    r = model.invoke([
        {"role":"system","content":"严格审查员。从事实准确性、深度、结构、表达评分(1-10)。格式：SCORE: X 然后详细建议。"},
        {"role":"user","content":f"任务：{state['task']}\n文章：\n{state['draft']}"}
    ])
    score = 5
    for line in r.content.split("\n"):
        if "SCORE:" in line.upper():
            try: score = int(line.split(":")[-1].strip())
            except: pass
            break
    return {"review": r.content, "review_score": score,
            "messages": [{"agent":"reviewer","action":"review","score":score}]}

def supervisor_route(state: SupervisorState) -> str:
    m = {"researcher":"researcher","writer":"writer","reviewer":"reviewer","done":"finalize"}
    return m.get(state.get("next_agent","researcher"), "finalize")

def finalize(state: SupervisorState) -> dict:
    return {"final_output": state.get("draft","")}

builder = StateGraph(SupervisorState)
for n,f in [("supervisor",supervisor_agent),("researcher",researcher_agent),
            ("writer",writer_agent),("reviewer",reviewer_agent),("finalize",finalize)]:
    builder.add_node(n, f)
builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", supervisor_route, {
    "researcher":"researcher","writer":"writer","reviewer":"reviewer","finalize":"finalize"})
for w in ["researcher","writer","reviewer"]:
    builder.add_edge(w, "supervisor")
builder.add_edge("finalize", END)
graph = builder.compile()

if __name__ == "__main__":
    result = graph.invoke({
        "task": "撰写关于LangGraph设计模式的技术文章，面向有Python基础的开发者",
        "research":"","draft":"","review":"","review_score":0,
        "messages":[],"iteration":0,"final_output":"","next_agent":""
    })
    print("=== 最终输出 ===")
    print(result["final_output"][:500] + "...")
    print(f"\n审查分数：{result['review_score']}/10")
    print(f"迭代轮次：{result['iteration']}")
    for msg in result["messages"]:
        print(f"  [{msg['agent']}] → {msg['action']}")
```

此示例展示了**监督者+反思的组合**：监督者做宏观调度，审查员触发反思循环——写手根据反馈修改直到达标。这种组合在生产环境中极为常见。

**监督者与编排器的区别**：编排器按预设计划执行，监督者根据实时状态动态决策。当执行路径高度不确定时，监督者更合适。

**适用场景与反例**

适用条件：（1）多 Agent 需协调；（2）执行路径高度不确定；（3）需动态质量控制。编排器按预设计划执行，监督者根据实时状态动态决策；当执行路径高度不确定时，监督者更合适。

反例（反模式）：监督者过度微管理，频繁覆盖 Agent 输出。

### 24.5.2 对等协作模式（Swarm Pattern）：自主协作

**定义与核心结构**

多 Agent 以**对等（Peer-to-Peer）**方式自主协作。每个 Agent 有自己的专长，当任务超出自身能力时通过**交接协议（Handoff Protocol）**传递给更合适的 Agent。对应传统软件的**微服务架构**中的服务间调用。

**结构图**

如图 24-13 所示，对等协作中 Agent 之间通过 handoff 形成交接网络：任务在专业 Agent 间传递，直到问题解决或达到交接次数上限。

```mermaid
flowchart LR
    ST["START"] --> A["Agent_A"]
    A -->|"handoff"| B["Agent_B"]
    B -->|"handoff"| C["Agent_C"]
    A -->|"handoff"| C
    C --> ED["END"]
```

<p align="center"><b>图 24-13 对等协作 Handoff 交接网络</b></p>

**状态定义与实现要点**

```python
"""
对等协作模式（Swarm Pattern）核心代码模板
演示：客服系统中的Agent间自主交接
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class SwarmState(TypedDict):
    user_message: str
    current_agent: str
    response: str
    handoff_to: str
    resolved: bool
    handoff_count: int

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
MAX_HANDOFFS = 5

def triage_agent(state: SwarmState) -> dict:
    """分诊Agent：分析意图，分发给专业Agent"""
    r = model.invoke([
        {"role":"system","content":"客服分诊员。分析消息，返回AGENT: billing_agent/tech_agent/general_agent"},
        {"role":"user","content":state["user_message"]}
    ])
    agent = "general_agent"
    for line in r.content.split("\n"):
        if "AGENT:" in line.upper():
            name = line.split(":")[-1].strip().lower()
            if "billing" in name: agent = "billing_agent"
            elif "tech" in name: agent = "tech_agent"
    return {"current_agent":"triage","handoff_to":agent,"handoff_count":0}

def make_agent_node(role, sys_prompt):
    """工厂函数：创建专业Agent节点"""
    def agent_node(state: SwarmState) -> dict:
        r = model.invoke([
            {"role":"system","content":f"{sys_prompt} 如非你的专长返回HANDOFF: xxx_agent。解决则返回RESOLVED。"},
            {"role":"user","content":state["user_message"]}
        ])
        content = r.content
        count = state.get("handoff_count", 0) + 1
        if "HANDOFF:" in content.upper() and count < MAX_HANDOFFS:
            target = content.split("HANDOFF:")[-1].strip().lower().split()[0]
            return {"handoff_to":target,"current_agent":role,"response":content.split("HANDOFF:")[0].strip(),"handoff_count":count}
        return {"current_agent":role,"response":content,"resolved":True,"handoff_to":""}
    return agent_node

billing_node = make_agent_node("billing","你是账单专员。解答账单问题。")
tech_node = make_agent_node("tech","你是技术专员。解答技术问题。")
general_node = make_agent_node("general","你是通用客服。解答一般问题。")

def swarm_router(state: SwarmState) -> str:
    if state.get("resolved") or state.get("handoff_count",0) >= MAX_HANDOFFS:
        return "end"
    m = {"billing_agent":"billing","tech_agent":"tech","general_agent":"general",
         "billing":"billing","tech":"tech","general":"general"}
    return m.get(state.get("handoff_to",""), "end")

builder = StateGraph(SwarmState)
builder.add_node("triage", triage_agent)
builder.add_node("billing", billing_node)
builder.add_node("tech", tech_node)
builder.add_node("general", general_node)
builder.add_edge(START, "triage")
for n in ["triage","billing","tech","general"]:
    builder.add_conditional_edges(n, swarm_router, {
        "billing":"billing","tech":"tech","general":"general","end":END})
graph = builder.compile()
```

**交接协议（Handoff Protocol）**：每个Agent判断任务超出能力时，通过`HANDOFF:`标记传递。交接时应附带上下文信息。

**去中心化的风险**：可能出现Agent间"踢皮球"（循环交接），应设`MAX_HANDOFFS`上限保护。

**适用场景与反例**

适用条件：（1）多 Agent 各有专长；（2）任务类型多样难预分类；（3）交接逻辑清晰。交接时应附带上下文信息；去中心化存在 Agent 间"踢皮球"的循环交接风险，应设 `MAX_HANDOFFS` 上限保护。

反例（反模式）：无限循环交接，应设交接次数上限。

### 24.5.3 仲裁者模式（Arbiter Pattern）：冲突裁决

**定义与核心结构**

多 Agent 对同一问题给出不同意见时需仲裁者裁决。如安全审查 Agent 建议"拒绝"而性能审查 Agent 建议"接受"。对应传统软件的**仲裁模式（Arbitration Pattern）**和**共识算法（Consensus Algorithm）**简化版。

**结构图**

如图 24-14 所示，多个审查 Agent 并行给出意见，全部汇入仲裁者节点，由它综合各方理由做出最终裁决。

```mermaid
flowchart TB
    ST["START"] --> A["Agent_A 观点1"]
    ST --> B["Agent_B 观点2"]
    ST --> C["Agent_C 观点3"]
    A --> AR["Arbiter 仲裁者"]
    B --> AR
    C --> AR
    AR --> ED["END"]
```

<p align="center"><b>图 24-14 仲裁者模式并行审查与裁决</b></p>

**状态定义与实现要点**

```python
"""
仲裁者模式（Arbiter Pattern）核心代码模板
演示：多Agent代码审查——安全/性能/规范三维审查与仲裁
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class ArbiterState(TypedDict):
    code: str
    reviews: Annotated[list, operator.add]
    verdict: str

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def security_reviewer(state):
    r = model.invoke([{"role":"system","content":"安全审查员。分析安全风险。返回VERDICT: APPROVE/REJECT和理由。"},{"role":"user","content":state["code"]}])
    v = "APPROVE" if "APPROVE" in r.content.upper() else "REJECT"
    return {"reviews":[{"reviewer":"security","verdict":v,"reason":r.content}]}

def performance_reviewer(state):
    r = model.invoke([{"role":"system","content":"性能审查员。分析性能问题。返回VERDICT: APPROVE/REJECT和理由。"},{"role":"user","content":state["code"]}])
    v = "APPROVE" if "APPROVE" in r.content.upper() else "REJECT"
    return {"reviews":[{"reviewer":"performance","verdict":v,"reason":r.content}]}

def style_reviewer(state):
    r = model.invoke([{"role":"system","content":"规范审查员。检查代码风格。返回VERDICT: APPROVE/REJECT和理由。"},{"role":"user","content":state["code"]}])
    v = "APPROVE" if "APPROVE" in r.content.upper() else "REJECT"
    return {"reviews":[{"reviewer":"style","verdict":v,"reason":r.content}]}

def arbiter(state):
    r = model.invoke([
        {"role":"system","content":"仲裁者。综合三位审查意见做最终裁决。多数APPROVE则通过，否则驳回并汇总建议。返回FINAL VERDICT: APPROVE/REJECT。"},
        {"role":"user","content":f"代码：{state['code']}\n审查意见：{state['reviews']}"}
    ])
    return {"verdict": r.content}

builder = StateGraph(ArbiterState)
builder.add_node("security", security_reviewer)
builder.add_node("performance", performance_reviewer)
builder.add_node("style", style_reviewer)
builder.add_node("arbiter", arbiter)
builder.add_edge(START, "security")
builder.add_edge(START, "performance")
builder.add_edge(START, "style")
builder.add_edge("security", "arbiter")
builder.add_edge("performance", "arbiter")
builder.add_edge("style", "arbiter")
builder.add_edge("arbiter", END)
graph = builder.compile()
```

**仲裁逻辑**：可以是规则函数（多数投票）或Agent（综合分析做nuanced决定）。Agent仲裁能理解各方理由做更精细裁决。

**适用场景与反例**

适用条件：（1）多 Agent 可能给出不同判断；（2）需可信的最终裁决；（3）需综合考虑多方意见。仲裁逻辑可以是规则函数（多数投票）或 Agent（综合分析做精细决定）；Agent 仲裁能理解各方理由做出更细裁决。

反例（反模式）：简单选"多数意见"而不分析少数意见的合理性。

---

## 24.6 模式选择指南与组合策略

### 24.6.1 模式组合与选型决策

真实任务很少只落在单一模式上，通常由 **2–3 个模式组合**而成：一个主模式承担主干控制流，其余模式作为局部环节嵌入。选型时按以下顺序逐级判断，避免一上来就套用最复杂的协作模式：

**第一步：先看是否有分支。** 输入或中间结果需要走不同处理路径吗？有分支则引入路由模式；多个彼此独立、无数据依赖的任务需要并发，则引入并行模式或 Map-Reduce；没有分支则主干先取顺序模式。

**第二步：再看是否需要循环。** 主干是否需要反复迭代、重试或反思直到达标？需要迭代优化用循环模式，需要处理瞬态故障用重试模式，需要"生成—评估—改进"闭环用反思模式；不需要循环则保持单向流转。

**第三步：最后看是否需要多角色。** 任务是否需要多个具有不同专长的 Agent 分工协作？需要统一调度用监督者模式，需要 Agent 自主交接用对等协作模式，多方意见存在冲突需要裁决用仲裁者模式；单角色即可完成的任务不引入多 Agent。

按这个顺序，一个典型的研究报告任务的选型过程是：主干有分支（不同子主题分别处理）→ 需要并行（多主题并发调研，Map-Reduce）→ 需要循环（写作环节按评审意见迭代，反思）→ 涉及多角色（研究员、写手、审查员分工，监督者）。最终组合为"Map-Reduce + 反思 + 监督者"，而不是从零设计一个全新拓扑。

### 24.6.2 12种模式的决策矩阵

| 模式名称 | 适用场景 | 控制流复杂度 | Agent数量 | 典型应用 |
|---------|---------|------------|----------|---------|
| 顺序模式 | 固定流程线性处理 | 低 | 1 | RAG问答、文档摘要 |
| 路由模式 | 基于分类的条件分发 | 低 | 1 | 客服分流、意图识别 |
| 并行模式 | 多独立任务并发执行 | 中 | 1 | 多维分析、多源检索 |
| 循环模式 | 迭代优化直到达标 | 中 | 1 | 代码生成、文档润色 |
| 重试模式 | 处理瞬态故障 | 中 | 1 | API调用、工具执行 |
| 反思模式 | 生成-评估-改进闭环 | 中 | 1-2 | 内容创作、代码审查 |
| 编排器模式 | 复杂任务动态调度 | 高 | 1+ | 研究报告、项目管理 |
| 级联模式 | 多层逐步精炼 | 中 | 1 | 文档过滤、漏斗分析 |
| Map-Reduce | 大数据集并行处理合并 | 高 | 1 | 批量分析、分布式计算 |
| 监督者模式 | 多Agent层级管理 | 高 | 2+ | 团队协作、多角色系统 |
| 对等协作模式 | Agent间自主交接 | 高 | 2+ | 多技能客服、微服务 |
| 仲裁者模式 | 多Agent冲突裁决 | 中 | 2+ | 多方审查、投票决策 |

**选择决策流程**：（1）是否有分支或并发需求？→ 路由 / 并行 / Map-Reduce；（2）是否需要循环迭代？→ 循环 / 重试 / 反思；（3）是否需要任务分解？→ 编排器或级联；（4）是否多 Agent 分工？→ 监督者 / 对等协作；（5）多方意见存在冲突？→ 仲裁者。

### 24.6.3 模式组合策略

**策略一：编排器+顺序+重试（稳健执行型）** ——顶层编排器分解任务，子任务顺序执行，关键操作包裹重试。适用于高可靠性场景。

**策略二：监督者+反思+并行（质量优先型）** ——顶层监督者管理多Agent，写手审查员反思闭环，研究阶段并行多源检索。代码24-2是此组合的完整实现。

**策略三：Map-Reduce+级联+路由（大规模处理型）** ——Map-Reduce并行处理大量数据，Map内级联逐层精炼，结果路由到不同后处理。适用于大规模数据处理。

### 24.6.4 反模式：常见的设计错误与纠正

**反模式1：过度设计** ——简单场景用复杂模式。纠正：从最简模式开始，需求驱动升级。

**反模式2：巨型State** ——State含数十个字段。纠正：按职责拆分，用子图隔离。

**反模式3：无保护循环** ——无最大迭代保护。纠正：始终设MAX_ITERATIONS + recursion_limit。

**反模式4：路由不完备** ——不覆盖所有返回值。纠正：含默认路由，用Literal约束。

**反模式5：并行隐式依赖** ——并行节点有数据依赖。纠正：梳理数据流，有依赖用顺序模式。

**反模式6：评估器无反馈** ——只给分数不给建议。纠正：评估器必须产出可操作建议。

**反模式7：永久错误重试** ——不区分错误类型。纠正：分类错误，只重试瞬态错误。

**反模式8：监督者微管理** ——过度覆盖Agent输出。纠正：做宏观调度，信任专业判断。

---

## 24.7 本章小结

本章将LangGraph工作流设计的实战经验提炼为12种经典设计模式，建立了从"经验"到"方法论"的桥梁。

**基础模式（3种）**——顺序模式处理线性流水线，路由模式处理条件分发，并行模式处理并发执行。它们是构建一切工作流的地基。

**迭代模式（3种）**——循环模式实现迭代优化（三级终止），重试模式处理失败恢复（指数退避+降级），反思模式实现自我改进（生成-评估-改进闭环）。它们赋予工作流"持续改进"能力。

**编排模式（3种）**——编排器模式实现中心调度，级联模式实现逐层精炼，Map-Reduce实现分而治之。它们解决复杂任务的分解与协调。

**协作模式（3种）**——监督者模式实现层级管理，对等协作实现自主交接，仲裁者实现冲突裁决。它们解决多Agent协作与冲突。

**核心原则**：从简单开始，按需升级。理解模式组合——基础模式"怎么做"，迭代模式"做到什么程度"，编排模式"分解协调"，协作模式"谁来做"。

**关键概念速查表**

| 模式 | 核心机制 | 关键API | 终止保证 | GoF类比 |
|------|---------|---------|---------|---------|
| 顺序模式 | 线性边连接 | add_edge | 天然终止 | 管道模式 |
| 路由模式 | 条件边分发 | add_conditional_edges | 天然终止 | 策略模式 |
| 并行模式 | Fan-out/Fan-in | Send, Reducer | 天然终止 | 扇出扇入 |
| 循环模式 | 条件边回指 | add_conditional_edges | 三级终止 | 迭代器+模板方法 |
| 重试模式 | 错误检测+退避 | try/except+条件边 | 重试预算 | 重试+断路器 |
| 反思模式 | 生成-评估闭环 | 条件边回指+反馈 | 质量阈值+最大迭代 | Self-Refine |
| 编排器模式 | 中心Agent调度 | 条件边+循环 | 任务完成检测 | 协调者+门面 |
| 级联模式 | 逐层过滤 | 顺序边+过滤逻辑 | 天然终止 | 责任链变体 |
| Map-Reduce | 并行Map+合并Reduce | Send+Reducer | 天然终止 | 分治策略 |
| 监督者模式 | 管理者Agent决策 | 条件边+循环 | 任务完成/质量达标 | 管理者模式 |
| 对等协作模式 | Handoff交接 | 条件边网络 | 交接次数上限 | 微服务架构 |
| 仲裁者模式 | 并行审查+综合裁决 | 并行边+合并节点 | 天然终止 | 共识算法简化 |

---

## 24.8 常见误区与避坑指南

| 误区 | 正确做法 |
|------|---------|
| 认为模式越复杂越好，简单任务也用监督者模式 | 从顺序/路由等基础模式起步，仅在需求驱动时升级 |
| State设计过大，包含所有可能字段 | 按职责拆分State，使用子图隔离关注点，State只含必要字段 |
| 循环模式不设最大迭代次数保护 | 始终设MAX_ITERATIONS业务级保护 + recursion_limit框架级保护 |
| 路由函数不覆盖所有可能返回值 | 路由函数必须含默认路由，使用Literal类型约束返回值 |
| 并行分支间存在隐式数据依赖 | 仔细梳理节点间数据流，有依赖的分支使用顺序模式 |
| 反思模式评估器只返回分数不给改进建议 | 评估器必须产出具体、可操作的改进建议，否则反思退化为重试 |
| 重试模式不区分瞬态错误和永久错误 | 在错误检测阶段分类错误类型，只对瞬态错误执行重试 |
| 监督者Agent过度干预覆盖专业Agent输出 | 监督者做宏观调度和质量把关，信任专业Agent在其领域的判断 |
