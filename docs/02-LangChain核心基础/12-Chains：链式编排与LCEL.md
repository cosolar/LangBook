# 第12章 Chains：链式编排与LCEL

> **章节概述**：链（Chain）是LangChain最核心的编排抽象——它将多个组件串联成一条数据处理管道，实现从输入到输出的端到端转换。LangChain的链式编排经历了从Legacy Chain到LCEL（LangChain Expression Language）的重大演进。LCEL以声明式语法、统一接口、原生流式支持等优势，成为现代LangChain开发的基石。本章将深入剖析LCEL的核心原语、经典链模式的LCEL实现、错误处理与容错机制、批处理与流式输出，帮助读者从"会用LCEL"进阶到"理解LCEL设计哲学"。
>
> **前置知识**：第5章 Model I/O、第6章 提示词工程、第11章 Memory
>
> **学习目标**：
> - 理解从Legacy Chain到LCEL的演进逻辑与设计哲学
> - 掌握LCEL十大核心原语的原理与用法
> - 熟练使用LCEL实现经典链模式（LLM Chain、Router Chain、Map-Reduce等）
> - 掌握链的错误处理、降级、重试等容错机制
> - 理解invoke/batch/stream/astream统一接口的设计思想

![Chains 与 LCEL 的知识结构](../assets/figures/fig-12-1.webp)

<p align="center"><b>图 12-1 Chains 与 LCEL 的知识结构</b></p>

---

## 12.1 Chain的演进：从Legacy Chain到LCEL

![Legacy Chain 五类链到 v1 写法的迁移映射](../assets/figures/fig-12-2.webp)

<p align="center"><b>图 12-2 Legacy Chain 五类链到 v1 写法的迁移映射</b></p>

### 12.1.1 Legacy Chain回顾与常见类型

LangChain早期版本提供了多种预定义的Chain实现，每种Chain针对特定场景：

| Legacy Chain | 功能 | 状态 |
|--------------|------|------|
| LLMChain | 单模型调用链 | 历史方案，已移入 langchain-classic |
| SequentialChain | 顺序执行链 | 历史方案，已移入 langchain-classic |
| RouterChain | 路由链 | 历史方案，已移入 langchain-classic |
| TransformChain | 数据转换链 | 历史方案，已移入 langchain-classic |
| ConversationChain | 对话链 | 历史方案，已移入 langchain-classic |

**Legacy Chain的核心问题**：

1. **接口不统一**：每种Chain有不同的调用方式和参数约定
2. **不可组合**：Chain之间难以灵活组合，缺乏统一的组合原语
3. **流式支持差**：大多数Legacy Chain不支持流式输出
4. **调试困难**：Chain内部逻辑不透明，难以追踪中间步骤
5. **扩展性差**：自定义Chain需要继承BaseChain，实现大量样板代码

### 12.1.2 为什么LCEL是未来

LCEL（LangChain Expression Language）是LangChain从0.1.x版本引入的声明式编排语言，用管道操作符（|）将Runnable组件串联起来。

**LCEL的设计哲学**：

1. **声明式**：描述"做什么"而非"怎么做"，代码即文档
2. **统一接口**：所有组件实现Runnable协议，接口一致
3. **可组合**：任意Runnable都可以通过管道组合
4. **流式优先**：从底层支持流式输出，而非事后补丁
5. **透明可观测**：每一步的输入输出都可追踪

**LCEL vs Legacy Chain对比**：

| 维度 | Legacy Chain | LCEL |
|------|-------------|------|
| 语法风格 | 命令式（类继承） | 声明式（管道组合） |
| 接口统一 | 否 | 是（Runnable协议） |
| 流式支持 | 有限 | 原生支持 |
| 可组合性 | 低 | 高 |
| 调试体验 | 差 | 好（LangSmith集成） |
| 代码量 | 多 | 少 |

### 12.1.3 Legacy Chain 到 LCEL 迁移指南

`LLMChain`、`SequentialChain`、`RouterChain` 等早期预定义链在 LangChain 1.x 中已移入 `langchain-classic` 独立发行包，属于历史/过渡方案：新项目不要直接引入，维护旧项目时需先执行 `pip install langchain-classic`。v1 推荐的编排方式分两类：纯数据处理管道使用 LCEL；需要工具循环、状态管理、人工审批等能力的场景使用 `create_agent`，由 LangGraph 运行时完成编排。

**LLMChain 迁移（旧→新并列对照）**：

```python
# ===== 迁移前：Legacy LLMChain（历史方案，需 pip install langchain-classic）=====
from langchain_classic.chains import LLMChain

llm_chain = LLMChain(llm=chat, prompt=prompt)
# 注意：旧版链式调用的 run 方法已不再使用，统一改为 invoke(...)
result = llm_chain.invoke({"input": "什么是 Python？"})

# ===== 迁移后：LCEL 管道（v1 推荐写法）=====
chain = prompt | chat | StrOutputParser()
result = chain.invoke({"input": "什么是 Python？"})
```

**SequentialChain 迁移**：

```python
# ===== 迁移前：Legacy SequentialChain（历史方案，langchain-classic）=====
from langchain_classic.chains import SequentialChain

legacy_chain = SequentialChain(chains=[chain1, chain2, chain3])

# ===== 迁移后：LCEL 顺序管道 =====
chain = chain1 | chain2 | chain3
result = chain.invoke({"input": "value"})
```

**为什么现在推荐 LCEL 或 Graph，而不是 Legacy Chain**：

1. **接口统一**：LCEL 中每个组件都实现 Runnable 协议，`invoke` / `batch` / `stream` / `astream` 接口一致；Legacy Chain 各自定义调用约定。
2. **原生流式与并发**：LCEL 从底层支持流式输出与批量并发，Legacy Chain 的流式能力多为事后补丁。
3. **组合透明**：管道结构即代码本身，每一步的输入输出可追踪、可观测；嵌套的 Legacy Chain 内部逻辑不透明。
4. **复杂编排交给 Graph**：当流程包含工具调用循环、条件分支、状态持久化或人工介入时，应使用 `create_agent` 配合 LangGraph 编排，而不是在 LCEL 管道中手写循环。

**Legacy Chain 到 v1 的迁移对照**（旧 Chain 类已移入 `langchain-classic`，需 `pip install langchain-classic`）：

| 旧写法（langchain-classic） | 新写法（v1） | 迁移注意 |
|------------------------------|--------------|----------|
| `LLMChain(llm=..., prompt=...)` | `prompt \| chat \| StrOutputParser()` | 对齐输入键名；输出由解析器取文本，不再取字典字段 |
| `SequentialChain(chains=[...])` | `chain1 \| chain2 \| chain3` 顺序管道 | 中间步骤需保留多个字段时，用 `RunnableParallel` 与 `RunnablePassthrough` 组装字典 |
| `RouterChain` | `RunnableBranch` 条件分支 | 分支条件函数接收字典输入；必须提供默认分支兜底 |
| `TransformChain` | `RunnableLambda` 包装转换函数 | 转换函数尽量纯函数化；阻塞 IO 移出管道，避免拖慢链路 |
| `ConversationChain` | `create_agent(checkpointer=...)` 配合 `thread_id` | 记忆由 Checkpointer 承载，不再内嵌在 Chain 内部自动注入 |
| 工具循环智能体 | `create_agent(model=..., tools=...)` | 循环、状态、审批与多步协作交给 LangGraph 运行时编排 |

### 12.1.4 Chain、LCEL 与 Graph：能力边界与选型

读者最常问的一个问题是：我到底该写 Chain、写 LCEL，还是写 Graph？回答这个问题，需要先看清三类抽象各自建立在什么假设之上。

**Legacy Chain 的线性假设及其失效点**。早期 Chain 的底层假设是一条线性流水线：输入进入，按固定顺序经过若干步骤，输出离开。这个假设在三类场景下会失效。第一是分支：输入需要按内容走向不同路径，线性链只能在内部手写条件判断，步骤不透明、难以复用。第二是循环：需要反复调用工具、根据观察结果决定下一步动作（典型的工具调用循环），线性结构没有回路，只能靠外部代码模拟。第三是跨步骤状态：需要在多步之间持久化中间状态、插入人工审批、支持中断后恢复，Chain 内部没有统一的状态层。

**LCEL 解决了什么，边界在哪里**。LCEL 把每个组件统一为 Runnable，用管道操作符声明式组合，提供一致的 `invoke` / `batch` / `stream` / `astream` 接口，并从底层支持流式与并发。它解决了 Legacy Chain 接口不统一、不可组合、流式薄弱的问题。但 LCEL 本身仍是无环的数据管道：它擅长"输入 → 若干变换 → 输出"的一次性流程，不内置循环、状态持久化与中断恢复。把有回路的流程硬塞进 LCEL 管道，最终还是要在管道外部手写循环，既破坏了声明式结构，也丢掉了可观测性。

**Graph 解决什么**。Graph（LangGraph 编排）以节点和边构成工作流，支持循环、条件路由、状态检查点、人工介入与多智能体协作；v1 中通过 `create_agent` 暴露这套能力。当流程需要"根据工具结果决定下一步""暂停等待审批""把状态落盘后恢复""多个角色分工协作"时，这些都是 Graph 的边界之内，而不是 LCEL 的职责。

**选型判断口径**：

| 流程特征 | 推荐抽象 | 说明 |
|----------|----------|------|
| 一次性数据变换：提示词 → 模型 → 解析 | LCEL | 无环、单趟完成，管道声明式表达 |
| 按内容选择不同路径 | LCEL（`RunnableBranch`） | 分支后不再回到循环；需要回环则上 Graph |
| 工具调用循环、多轮状态、审批中断 | Graph / `create_agent` | 有环流程、持久状态与人机协同 |
| 多智能体分工协作 | Graph | 角色间消息与共享状态由运行时管理 |

一句话口径：**流程是直线，用 LCEL；流程有回路，用 Graph**。两者不是替代关系——Graph 节点内部仍然可以是一条 LCEL 管道，LCEL 负责单步变换，Graph 负责任务级编排。

```mermaid
flowchart LR
    C["Legacy Chain 线性命令式"] --> L["LCEL 声明式无环管道"]
    L --> G["Graph 有环状态编排"]
    C -.->|"接口统一与组合"| L
    L -.->|"循环与状态"| G
```

<p align="center"><b>图 12-3 Chain → LCEL → Graph 能力边界演进</b></p>

---

## 12.2 LCEL核心原语深度解析

![LCEL 十大原语的职责分组](../assets/figures/fig-12-4.webp)

<p align="center"><b>图 12-4 LCEL 十大原语的职责分组</b></p>

### 12.2.1 RunnableSequence：顺序执行链

**RunnableSequence**是LCEL最基础的组合方式，用管道操作符（|）将多个Runnable串联，前一个的输出作为后一个的输入。

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 模型名从环境变量 OPENAI_MODEL 读取，配置方式见 0.5 节
chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个Python编程专家。"),
    ("human", "{question}"),
])

chain = prompt | chat | StrOutputParser()

result = chain.invoke({"question": "Python的GIL是什么？"})
print(result)
```

**RunnableSequence的内部执行流程**：

```
输入 {"question": "Python的GIL是什么？"}
  -> prompt.invoke() -> [SystemMessage, HumanMessage]
  -> chat.invoke() -> AIMessage("GIL是全局解释器锁...")
  -> StrOutputParser().invoke() -> "GIL是全局解释器锁..."
输出 "GIL是全局解释器锁..."
```

```mermaid
flowchart LR
    A["输入字典"] --> B["Prompt 模板"]
    B --> C["Chat 模型"]
    C --> D["输出解析器"]
    D --> E["最终结果"]
```

<p align="center"><b>图 12-5 LCEL 管道数据流</b></p>

**管道中的数据传递契约**：`|` 把上游组件的输出原样作为下游组件的输入，链路各步之间靠类型与键名衔接。提示词模板接收字典并输出消息列表；聊天模型接收消息列表并输出消息对象；输出解析器接收消息对象并输出字符串。如果上游输出的字段与下游模板占位符对不上，运行时会在该步报错；类型不匹配时，需要在中间插入 `RunnablePick` 取字段或 `RunnableLambda` 做格式转换。理解这条契约后，排查管道报错的顺序就很明确：从报错步骤向上回溯一步，检查上游输出的类型与键名是否满足下游要求。

### 12.2.2 RunnableParallel：并行执行链

**RunnableParallel**将输入同时传递给多个Runnable，并行执行，结果以字典形式返回。

```python
from langchain_core.runnables import RunnableParallel

parallel_chain = RunnableParallel({
    "joke": joke_prompt | chat | StrOutputParser(),
    "poem": poem_prompt | chat | StrOutputParser(),
})

result = parallel.invoke({"topic": "猫"})
# 结果：{"joke": "为什么猫不喜欢电脑？...", "poem": "猫咪静卧月光下..."}
```

**RunnableParallel的实际应用：RAG中的检索与生成并行**：

```python
setup_and_retrieval = RunnableParallel(
    {"context": retriever, "question": RunnablePassthrough()}
) | prompt | chat | StrOutputParser()
```

并行分支在执行时同时接收同一份输入，各分支独立运行，结果按字典键合并后交给下游。合并后的字典结构就是下游提示词模板的输入：键名必须与模板占位符一一对应。需要注意并行的失败语义：任一分支抛出异常，整个并行节点失败，下游不会拿到部分结果；对可能失败的分支，应在分支内部做好降级，或在外层用 `with_fallbacks` 兜底。

```mermaid
flowchart TB
    IN["输入字典"] --> P["RunnableParallel"]
    P --> A["分支 A：检索上下文"]
    P --> B["分支 B：透传问题"]
    A --> M["字典合并"]
    B --> M
    M --> N["下游 Prompt 与模型"]
```

<p align="center"><b>图 12-6 并行分支与合并的数据流</b></p>

### 12.2.3 RunnablePassthrough：数据透传

**RunnablePassthrough**将输入原样传递到输出，常用于在RunnableParallel中保留原始输入。

透传的价值在于并行组装时保留原始字段：检索分支消费问题并产出上下文，透传分支把原始问题一并带进结果字典，下游提示词同时拿到 `context` 与 `question`。`RunnablePassthrough.assign()` 则在透传字典的基础上追加或覆盖字段，适合补充派生数据；需要注意 `assign` 传入的函数同样接收完整字典，函数内读取的键必须在当前输入中存在。

```python
from langchain_core.runnables import RunnablePassthrough

# 在RAG链中保留原始问题
chain = RunnableParallel(
    {"context": retriever, "question": RunnablePassthrough()}
) | prompt | chat | StrOutputParser()

# RunnablePassthrough.assign()：在透传的同时添加新字段
chain = RunnablePassthrough.assign(
    context=lambda x: retriever.invoke(x["question"])
) | prompt | chat | StrOutputParser()
```

### 12.2.4 RunnablePick：数据选择

**RunnablePick**从字典输入中选择指定的键，类似于Python的字典取值。

```python
from langchain_core.runnables import RunnablePick

# 从并行结果中只选择特定字段
chain = RunnableParallel({
    "context": retriever,
    "question": RunnablePassthrough()
}) | RunnablePick("context") | format_docs | prompt | chat
```

### 12.2.5 RunnableLambda：自定义函数

**RunnableLambda**将任意Python函数包装为Runnable，是LCEL与自定义逻辑的桥梁。

```python
from langchain_core.runnables import RunnableLambda

def parse_length(text: str) -> int:
    """计算文本长度"""
    return len(text)

def format_context(docs: list) -> str:
    """格式化检索结果"""
    return "\n\n".join(doc.page_content for doc in docs)

# 在管道中直接使用函数（自动包装为RunnableLambda）
chain = prompt | chat | StrOutputParser() | parse_length

# 在RAG链中使用
rag_chain = (
    {"context": retriever | RunnableLambda(format_context), "question": RunnablePassthrough()}
    | prompt
    | chat
    | StrOutputParser()
)
```

### 12.2.6 RunnableBranch：条件分支

**RunnableBranch**根据条件选择不同的执行路径，类似于编程语言中的if-elif-else。

```python
from langchain_core.runnables import RunnableBranch

def is_code_question(x: dict) -> bool:
    return "代码" in x["question"] or "编程" in x["question"]

def is_math_question(x: dict) -> bool:
    return "数学" in x["question"] or "计算" in x["question"]

branch_chain = RunnableBranch(
    (is_code_question, code_prompt | chat),
    (is_math_question, math_prompt | chat),
    default_prompt | chat,  # 默认分支
)

result = branch_chain.invoke({"question": "Python代码怎么写？"})
```

### 12.2.7 RunnableConfig：运行时配置传递

**RunnableConfig**允许在调用时传递运行时配置，这些配置会自动传播到链中的所有子组件。

```python
import os

from langchain_core.runnables import ConfigurableField

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0).configurable_fields(
    model_name=ConfigurableField(
        id="model_name",
        name="Model Name",
        description="选择使用的模型"
    )
)

# 运行时切换模型
result = chain.invoke(
    {"input": "你好"},
    config={"configurable": {"model_name": os.getenv("OPENAI_MODEL")}}
)
```

### 12.2.8 RunnableGenerator：生成器支持

**RunnableGenerator**将Python生成器函数包装为Runnable，用于实现自定义的流式输出逻辑。

```python
from langchain_core.runnables import RunnableGenerator

def streaming_transform(input_iter):
    """流式转换生成器"""
    for chunk in input_iter:
        yield chunk.upper() + " "

chain = prompt | chat | StrOutputParser() | streaming_transform

async for chunk in chain.astream({"input": "你好"}):
    print(chunk, end="", flush=True)
```

### 12.2.9 RunnableEach：批量映射

**RunnableEach**将一个Runnable应用到输入列表的每个元素，类似于Python的map函数。

```python
from langchain_core.runnables.base import RunnableEach

summarize_chain = prompt | chat | StrOutputParser()
batch_chain = RunnableEach(bound=summarize_chain)

results = batch_chain.invoke([
    {"text": "文章1内容..."},
    {"text": "文章2内容..."},
    {"text": "文章3内容..."},
])
```

### 12.2.10 RunnableBinding：运行时绑定

**RunnableBinding**允许在运行时绑定参数到Runnable，而不修改Runnable本身。

```python
# 绑定停止词
chain = prompt | chat.bind(stop=["\n\n"]) | StrOutputParser()

# 绑定函数调用
chain = prompt | chat.bind_tools([search_tool, calculator_tool])

# 绑定模型参数
chain = prompt | chat.bind(temperature=0.7, max_tokens=500)
```

### 12.2.11 组合语义与常见误用

把前述原语组合成完整管道时，有几条语义规则需要在设计阶段就明确，避免在运行时才暴露问题。

**数据形状沿管道传递**：顺序管道中，前一步的输出形状决定后一步的输入要求。字典流通常保持键结构向下传递；一旦某一步把字典压缩成字符串，后续步骤就不能再按字典取字段。需要在中途拆分、重组字段时，使用 `RunnableParallel`、`RunnablePassthrough.assign()` 与 `RunnablePick`，而不是在 lambda 里手工拼字典。

**常见误用与规避**：

1. **在 `RunnableLambda` 中做阻塞 IO**：同步 HTTP 请求、数据库重查询、长耗时计算放进 lambda，会把整条管道阻塞；批量并发时这类 lambda 还会把并发执行串行化。规避方式是把 IO 移到工具或独立服务，lambda 内只做轻量格式转换；必须异步处理时，提供异步函数并走异步链路。
2. **lambda 内抛出裸异常导致整条链失败**：转换函数中的未捕获异常会沿管道向上传播，中断后续步骤。预期内的转换失败应在函数内捕获并返回降级结果；不可恢复的错误再向上抛出，并由 `with_fallbacks` 或外层错误处理兜底。
3. **假设输入类型**：不确认上游输出是字典、消息对象还是纯文本就直接取字段，是最常见的管道报错来源。在跨类型衔接处显式用 `RunnablePick` 提取字段，或用 lambda 标注并校验输入结构。
4. **流式传播不完整**：`stream` 能逐块产出的前提是链路中各组件都支持流式透传；如果某个转换节点把整段输入攒齐再处理，流式会在该节点"断流"，表现为长时间无输出后一次性返回。自定义流式转换应使用生成器（`RunnableGenerator`）逐块透传，而不是先收集全部结果再产出。
5. **批处理与并发失控**：`batch` 把同一链应用到多个输入，并发度由 `config` 中的 `max_concurrency` 控制；不限制并发时，批量请求可能触发模型或检索服务的限流。`RunnableEach` 用于对列表元素逐元素映射，不要与 `batch` 的整批并发语义混淆。
6. **异步链路混用同步阻塞组件**：异步链路（`ainvoke` / `abatch` / `astream`）中，同步组件会被放到线程池中执行；组件内部若再做阻塞等待，会占用线程并拉低吞吐。IO 密集组件应提供异步方法。

---

## 12.3 经典Chain模式实现

```mermaid
flowchart LR
    subgraph LLM["LLM Chain：单模型调用"]
        L1["输入"] --> L2["PromptTemplate"]
        L2 --> L3["ChatModel"]
        L3 --> L4["OutputParser"]
        L4 --> L5["输出文本"]
    end
    subgraph ROUTER["Router Chain：按输入路由"]
        R1["Router"] --> R2{"问题类型"}
        R2 -->|"专业问题"| R3["专业 Prompt 与模型"]
        R2 -->|"闲聊问题"| R4["闲聊 Prompt 与模型"]
        R2 -->|"代码问题"| R5["代码 Prompt 与模型"]
    end
    subgraph MAPRED["Map-Reduce：分片并行后汇总"]
        M1["文档分片"] --> M2["并行 Map 处理"]
        M2 --> M3["Reduce 合并"]
        M3 --> M4["最终输出"]
    end
```

<p align="center"><b>图 12-7 三种经典链模式的结构对比</b></p>

### 12.3.1 LLM Chain：单模型调用链

经典链模式是把常见业务流程抽象成的固定编排骨架。选择模式时先判断数据走向：单趟提示词与模型交互用 LLM Chain；多步顺序加工用 Sequential；按内容分流用 Router；只做格式清洗用 Transformation；长文本拆分并行处理再汇总用 Map-Reduce。这些模式在 LCEL 中都是原语的组合，而不是独立的重型框架，因此可以按需要裁剪，不必为了一次简单调用背上整套骨架。

LLM Chain是最基本的链模式：提示词模板 + 模型 + 输出解析器。

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

llm_chain = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}。"),
    ("human", "{input}"),
]) | chat | StrOutputParser()

result = llm_chain.invoke({"role": "Python专家", "input": "解释装饰器"})
```

### 12.3.2 Sequential Chain：顺序链

顺序链将多个步骤串联，前一步的输出作为后一步的输入。

```python
# 翻译链：中文 -> 英文 -> 法文
translate_to_english = ChatPromptTemplate.from_messages([
    ("system", "将以下中文翻译为英文，只输出翻译结果。"),
    ("human", "{chinese_text}"),
]) | chat | StrOutputParser()

translate_to_french = ChatPromptTemplate.from_messages([
    ("system", "将以下英文翻译为法文，只输出翻译结果。"),
    ("human", "{english_text}"),
]) | chat | StrOutputParser()

sequential_chain = (
    RunnableParallel({"english_text": translate_to_english})
    | translate_to_french
)

result = sequential_chain.invoke({"chinese_text": "人工智能正在改变世界"})
```

### 12.3.3 Router Chain：路由链

路由链根据输入内容选择不同的处理路径。

```python
from langchain_core.runnables import RunnableBranch

code_expert = ChatPromptTemplate.from_messages([
    ("system", "你是编程专家，回答编程相关问题。"),
    ("human", "{input}"),
]) | chat | StrOutputParser()

math_expert = ChatPromptTemplate.from_messages([
    ("system", "你是数学专家，回答数学相关问题。"),
    ("human", "{input}"),
]) | chat | StrOutputParser()

general_assistant = ChatPromptTemplate.from_messages([
    ("system", "你是一个通用AI助手。"),
    ("human", "{input}"),
]) | chat | StrOutputParser()

def route_by_keyword(x: dict) -> bool:
    input_text = x["input"].lower()
    if any(kw in input_text for kw in ["代码", "编程", "python", "java", "函数"]):
        return "code"
    elif any(kw in input_text for kw in ["数学", "计算", "方程", "微积分"]):
        return "math"
    return "general"

router_chain = RunnableBranch(
    (lambda x: route_by_keyword(x) == "code", code_expert),
    (lambda x: route_by_keyword(x) == "math", math_expert),
    general_assistant,
)

result = router_chain.invoke({"input": "Python装饰器怎么用？"})
```

### 12.3.4 Transformation Chain：数据转换链

数据转换链在管道中对数据进行预处理或后处理。

```python
from langchain_core.runnables import RunnableLambda

def clean_input(x: dict) -> dict:
    """输入预处理：去除多余空格、统一格式"""
    x["input"] = x["input"].strip()
    x["input"] = " ".join(x["input"].split())
    return x

def truncate_output(text: str, max_length: int = 500) -> str:
    """输出后处理：截断过长文本"""
    if len(text) > max_length:
        return text[:max_length] + "..."
    return text

chain = (
    RunnableLambda(clean_input)
    | prompt
    | chat
    | StrOutputParser()
    | RunnableLambda(truncate_output)
)

result = chain.invoke({"input": "  请解释  机器学习  的基本概念  "})
```

### 12.3.5 Map-Reduce Chain：分而治之

Map-Reduce模式将大任务拆分为小任务并行处理，然后汇总结果。

```python
from langchain_core.runnables.base import RunnableEach

map_prompt = ChatPromptTemplate.from_messages([
    ("system", "用一句话总结以下文本的核心内容。"),
    ("human", "{text}"),
])
map_chain = map_prompt | chat | StrOutputParser()

reduce_prompt = ChatPromptTemplate.from_messages([
    ("system", "将以下多个摘要整合为一段连贯的总结。"),
    ("human", "{summaries}"),
])
reduce_chain = reduce_prompt | chat | StrOutputParser()

def map_reduce_summarize(texts: list[str]) -> str:
    # Map：并行摘要每段文本
    summaries = RunnableEach(bound=map_chain).invoke(
        [{"text": t} for t in texts]
    )
    # Reduce：汇总摘要
    combined = "\n\n".join(summaries)
    result = reduce_chain.invoke({"summaries": combined})
    return result

long_texts = ["第一段长文本...", "第二段长文本...", "第三段长文本..."]
summary = map_reduce_summarize(long_texts)
```

### 12.3.6 自定义Chain开发

当LCEL的原语无法满足需求时，可以通过继承Runnable基类开发自定义组件。

```python
from langchain_core.runnables import Runnable, RunnableConfig
from typing import Iterator

class ConditionalRouter(Runnable):
    """自定义条件路由器"""

    def __init__(self, routes: dict, default: Runnable = None):
        self.routes = routes
        self.default = default

    def invoke(self, input: dict, config: RunnableConfig = None) -> str:
        condition = input.get("route_key", "default")
        if condition in self.routes:
            return self.routes[condition].invoke(input, config)
        elif self.default:
            return self.default.invoke(input, config)
        raise ValueError(f"Unknown route: {condition}")

    def stream(self, input: dict, config: RunnableConfig = None) -> Iterator[str]:
        condition = input.get("route_key", "default")
        if condition in self.routes:
            yield from self.routes[condition].stream(input, config)
        elif self.default:
            yield from self.default.stream(input, config)
        else:
            raise ValueError(f"Unknown route: {condition}")

router = ConditionalRouter(
    routes={"tech": tech_chain, "finance": finance_chain},
    default=general_chain,
)
result = router.invoke({"route_key": "tech", "input": "AI最新进展"})
```

---

## 12.4 链的错误处理与容错

```mermaid
flowchart TB
    IN["用户请求"] --> DET["错误检测：识别异常类型"]
    DET --> T1["模型调用失败或网络超时"]
    DET --> T2["输出格式解析错误"]
    DET --> T3["依赖服务不可用"]
    T1 --> M1["with_retry：按指数退避重试"]
    T2 --> M2["捕获异常后返回默认值"]
    T3 --> M3["with_fallbacks：切换备选链"]
    M1 --> OUT["统一响应返回"]
    M2 --> OUT
    M3 --> OUT
    OUT --> LOG["降级与重试事件写入日志"]
```

<p align="center"><b>图 12-8 错误类型与容错手段的对应关系</b></p>

### 12.4.1 with_fallbacks：降级策略

**with_fallbacks**允许定义备选链，当主链执行失败时自动切换到备选链。

```python
import os

from langchain_openai import ChatOpenAI, AzureChatOpenAI

primary_chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
fallback_chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)  # 备选模型可在配置中另行指定

chain = prompt | primary_chat | StrOutputParser()

chain_with_fallbacks = chain.with_fallbacks(
    fallbacks=[
        prompt | fallback_chat | StrOutputParser(),
    ],
    exceptions_to_handle=(Exception,),
)

result = chain_with_fallbacks.invoke({"input": "你好"})
```

```mermaid
flowchart TD
    A["主链执行"] --> B{"是否抛出可处理异常"}
    B -->|"否"| C["返回主链结果"]
    B -->|"是"| D["切换备选链"]
    D --> E{"备选链是否成功"}
    E -->|"是"| F["返回备选结果并记录降级"]
    E -->|"否"| G["按重试策略再次执行"]
    G --> H["超过次数后向上抛出异常"]
```

<p align="center"><b>图 12-9 降级与重试的容错流程</b></p>

**降级策略的设计原则**：

1. **降级链的功能应等价**：备选链应能完成与主链相同的任务
2. **降级顺序按质量排列**：质量最高的放前面
3. **捕获特定异常**：只捕获预期的异常，避免吞掉意外错误
4. **记录降级事件**：降级发生时应记录日志，便于监控

### 12.4.2 with_retry：重试机制与退避策略

**with_retry**在链执行失败时自动重试，支持指数退避策略。

```python
chain_with_retry = chain.with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True,
    max_wait=10,
    retry_if_exception_type=(ConnectionError, TimeoutError),
)

result = chain_with_retry.invoke({"input": "你好"})
```

**退避策略的工作原理**：

```
第1次失败 -> 等待 1秒 + 随机抖动
第2次失败 -> 等待 2秒 + 随机抖动
第3次失败 -> 等待 4秒 + 随机抖动
第4次失败 -> 抛出异常（超过最大重试次数）
```

### 12.4.3 自定义错误处理

当with_fallbacks和with_retry无法满足需求时，可以使用RunnableLambda实现自定义错误处理。

```python
from langchain_core.runnables import RunnableLambda
import logging

logger = logging.getLogger(__name__)

def robust_invoke(input_data: dict) -> str:
    try:
        return chain.invoke(input_data)
    except ConnectionError:
        logger.warning("连接失败，使用缓存结果")
        return get_cached_result(input_data)
    except TimeoutError:
        logger.warning("请求超时，返回简化回复")
        return "服务繁忙，请稍后再试"
    except Exception as e:
        logger.error(f"未知错误：{e}")
        return "系统异常，请联系管理员"

robust_chain = RunnableLambda(robust_invoke)
```

### 12.4.4 链的超时控制

```python
import asyncio

async def with_timeout(chain, input_data, timeout_seconds: int = 30):
    try:
        result = await asyncio.wait_for(
            chain.ainvoke(input_data),
            timeout=timeout_seconds
        )
        return result
    except asyncio.TimeoutError:
        return "请求超时，请稍后再试"

result = await with_timeout(chain, {"input": "你好"}, timeout_seconds=10)
```

---

## 12.5 链的批处理与流式

```mermaid
flowchart TB
    API["Runnable 统一接口"]
    API --> A["invoke：单次同步调用"]
    API --> B["batch：批量并发调用"]
    API --> C["stream：同步流式逐块输出"]
    API --> D["astream：异步流式逐块输出"]
    A --> A1["适用单条请求与调试"]
    B --> B1["适用离线批处理 需控制 max_concurrency"]
    C --> C1["适用长文本生成与实时反馈"]
    D --> D1["适用异步服务与高并发"]
```

<p align="center"><b>图 12-10 invoke、batch、stream 与 astream 的接口分工</b></p>

### 12.5.1 invoke / batch / stream / astream统一接口

LCEL为所有Runnable定义了统一的调用接口：

| 方法 | 说明 | 返回类型 | 适用场景 |
|------|------|----------|----------|
| invoke | 单次同步调用 | 结果 | 简单场景 |
| batch | 批量同步调用 | 结果列表 | 批量处理 |
| stream | 单次流式调用 | 迭代器 | 流式输出 |
| ainvoke | 单次异步调用 | 协程结果 | 异步场景 |
| abatch | 批量异步调用 | 协程结果列表 | 异步批量 |
| astream | 异步流式调用 | 异步迭代器 | 异步流式 |

```python
# invoke：单次调用
result = chain.invoke({"input": "你好"})

# batch：批量调用（自动并发）
results = chain.batch([
    {"input": "你好"},
    {"input": "再见"},
    {"input": "谢谢"},
])

# stream：流式输出
for chunk in chain.stream({"input": "写一首诗"}):
    print(chunk, end="", flush=True)

# astream：异步流式输出
async for chunk in chain.astream({"input": "写一首诗"}):
    print(chunk, end="", flush=True)
```

六个方法对应同一套 Runnable 协议，区别只在调用形态：`invoke` 面向单次同步调用，返回完整结果；`batch` 面向一批输入，内部按并发度调度，返回结果列表；`stream` 面向单次调用的流式产出，返回同步迭代器；带 `a` 前缀的三个方法是对应异步版本，用于事件循环内的非阻塞场景。选择方法时先判断两件事：是单次请求还是批量请求，是同步环境还是异步环境；流式展示需求再叠加 `stream` / `astream`。同一管道在不同调用形态下语义一致，只是执行与返回方式不同。

### 12.5.2 批处理优化与并发控制

```python
# 控制批处理并发数
results = chain.batch(
    [{"input": f"问题{i}"} for i in range(100)],
    config={"max_concurrency": 5}
)
```

批处理的吞吐与限流之间需要平衡：并发度过高会触发模型 API、检索服务或下游工具的限流，表现为 429 错误与重试堆积；并发度过低则批量等待时间拉长。`max_concurrency` 应依据下游服务的配额与链路中最慢组件的能力设定，并在批量任务前后监控成功率与延迟。批量输入之间彼此独立，不要在同一个链实例上依赖共享可变状态；需要归集结果时，按输入顺序与结果对应关系做回填。

### 12.5.3 流式输出的多种模式

```python
# 模式一：同步流式
for chunk in chain.stream({"input": "写一首诗"}):
    print(chunk, end="", flush=True)

# 模式二：异步流式
async def stream_response():
    async for chunk in chain.astream({"input": "写一首诗"}):
        print(chunk, end="", flush=True)

# 模式三：流式事件（包含中间步骤信息）
async def stream_events():
    async for event in chain.astream_events({"input": "写一首诗"}, version="v2"):
        if event["event"] == "on_chat_model_stream":
            print(event["data"]["chunk"].content, end="", flush=True)
```

---

![一图看懂：LCEL 管道与三态接口](../assets/knowledge/ch12-lcel.png)

<p align="center"><b>图 12-12 LCEL 管道与三态接口</b></p>

## 12.6 本章小结与避坑指南

```mermaid
flowchart TB
    subgraph W1["组合方式"]
        P1["新代码优先用 LCEL 声明式管道"]
        P2["管道操作符串联 Runnable"]
        P3["Parallel 并行 与 Passthrough 透传"]
        P4["Lambda 桥接自定义逻辑"]
    end
    subgraph W2["可靠性"]
        Q1["with_fallbacks 降级"]
        Q2["with_retry 重试"]
        Q3["batch 控制 max_concurrency"]
        Q4["stream 与 astream 流式输出"]
    end
    subgraph W3["能力边界"]
        R1["工具循环与状态交给 create_agent"]
        R2["Graph 节点内部仍可是 LCEL 管道"]
    end
    W1 --> W2 --> W3
```

<p align="center"><b>图 12-11 本章八条要点与 LCEL 的能力边界</b></p>

### 核心要点回顾

1. **LCEL是LangChain的现代组合方式**：新代码优先使用 LCEL 声明式管道，Legacy Chain 仅作历史对照
2. **管道操作符是核心**：| 将Runnable串联为声明式管道，数据形状沿步骤传递
3. **RunnableParallel处理并行**：多路并行执行，结果以字典返回，任一分支失败则整体失败
4. **RunnablePassthrough透传数据**：在并行链中保留原始输入，配合 assign 补充字段
5. **RunnableLambda桥接自定义逻辑**：将Python函数包装为Runnable，但避免在其中做阻塞 IO
6. **with_fallbacks和with_retry保障可靠性**：降级和重试是生产必备
7. **统一接口简化调用**：invoke/batch/stream/astream覆盖所有场景
8. **有环流程交给 Graph**：工具循环、状态持久化、审批中断等场景使用 `create_agent`，不要在 LCEL 管道中手写回路

### 常见误区与避坑指南
**误区一：在LCEL中使用Legacy Chain**
错误做法：混合使用LCEL和Legacy Chain
正确做法：全部使用LCEL语法，将Legacy Chain迁移为LCEL

**误区二：RunnableLambda中忽略输入类型**
错误做法：假设RunnableLambda的输入类型
正确做法：明确上游输出类型，必要时用RunnablePick提取字段

**误区三：不处理链的异常**
错误做法：裸调用chain.invoke()，不处理异常
正确做法：使用with_fallbacks和with_retry，或自定义错误处理

**误区四：批处理不控制并发**
错误做法：chain.batch(100个输入) 可能触发API限流
正确做法：chain.batch(100个输入, config={"max_concurrency": 5})

**误区五：流式输出使用invoke**
错误做法：result = chain.invoke() 等待完整结果
正确做法：for chunk in chain.stream() 逐块输出

**误区六：把有环流程硬写成 LCEL 管道**
错误做法：在管道中用外部循环反复调用链，模拟工具调用回路
正确做法：识别循环、状态与审批需求，改用 `create_agent` 配合 LangGraph 编排；节点内部仍可用 LCEL 管道表达单步变换
