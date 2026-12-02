# 第21章 LangGraph基础：构建第一个工作流

> **章节概述**：本章是LangGraph实战系列的起点，将带领读者从零开始，完整掌握LangGraph工作流的构建、运行与调试全流程。在第20章理解了LangGraph的架构设计哲学与核心概念之后，本章将这些概念落地为可运行的代码——从定义状态、注册节点、连接边，到编译运行图，再到深入理解状态更新机制（Reducer）的底层原理。通过本章的学习，读者将具备独立构建中等复杂度LangGraph工作流的能力，为第22章的高阶工作流模式（子图、人机协同、MapReduce等）打下坚实基础。
>
> **前置知识**：第20章LangGraph架构与设计哲学（理解State、Node、Edge、Graph四大核心概念，理解有限状态机模型，了解LangGraph与LangChain的协作关系）
>
> **版本要求**：本章所有代码基于 LangGraph 1.x、LangChain 1.x、Python 3.13+（各包版本口径见 0.5 节版本说明）
>
> **学习目标**：
> - 掌握StateGraph的完整构建流程，能使用TypedDict和Pydantic两种方式定义状态，并理解其设计权衡
> - 深入理解Reducer机制——覆盖更新与追加更新的底层原理，掌握内置Reducer和自定义Reducer的实战用法
> - 掌握图的四种执行模式（同步、流式、异步、批量），理解各stream_mode的适用场景与输出差异
> - 能独立构建一个包含多节点、条件路由、状态追加的完整问答工作流
> - 建立LangGraph工作流的设计直觉，能识别常见的设计陷阱并规避

---

## 21.1 StateGraph：状态图

第20章从架构层面阐述了LangGraph的核心思想——将工作流表达为由节点（Node）和边（Edge）构成的有向图，状态（State）在图中流转。本章的第一个任务是将这一思想转化为具体的代码。

**环境准备**：Python 3.13+；依赖通过 `pip install -r requirements.txt` 安装，主要包括 `langchain>=1.5,<2`、`langgraph>=1.2,<2`、`langchain-openai>=1.8,<2`。模型接入需要先按 0.5 节配置 `.env` 中的 `OPENAI_API_KEY` 与 `OPENAI_MODEL`；本章所有代码中的模型名均通过 `os.getenv("OPENAI_MODEL")` 读取，不在代码里硬编码具体型号。

LangGraph提供了`StateGraph`类作为构建工作流的入口。一个完整的StateGraph构建流程包含五个步骤：**定义State -> 添加Node -> 添加Edge -> 设置入口与结束 -> 编译运行**。这五个步骤对应有限状态机（Finite State Machine）设计中的"定义状态空间 -> 定义动作函数 -> 定义转移函数 -> 定义初始状态与终止状态 -> 实例化运行"。

```python
# StateGraph 构建流程概览
from langgraph.graph import StateGraph, START, END

builder = StateGraph(StateClass)       # 第一步：定义状态类型
builder.add_node("name", node_func)    # 第二步：注册计算节点
builder.add_edge(source, target)       # 第三步：连接控制流
builder.add_edge(START, "first_node")  # 第四步：设置入口与结束
graph = builder.compile()              # 第五步：编译为可执行图
```

以下逐一深入每个步骤。

### 21.1.1 定义State：TypedDict与Pydantic方式

状态（State）是LangGraph工作流的核心数据结构。它定义了图中所有节点共享的信息空间——每个节点可以读取State的字段作为输入，也可以返回字段更新作为输出。State的设计质量直接决定了工作流的可维护性和可扩展性。

LangGraph支持两种定义State的方式：**TypedDict**和**Pydantic BaseModel**。两种方式在功能上等价，但在类型检查、运行时验证和使用便利性上存在差异。

**方式一：TypedDict方式**

TypedDict是Python标准库`typing`模块提供的类型标注工具，用于为字典定义类型化的键。它是LangGraph中定义State最常用、也是官方推荐的方式：

```python
from typing import TypedDict, Annotated
import operator

class QnAState(TypedDict):
    """问答工作流的状态定义"""
    question: str                                    # 用户原始问题
    messages: Annotated[list, operator.add]          # 对话历史（追加模式）
    context: str                                     # 检索到的上下文
    answer: str                                      # 最终回答
    iteration_count: int                             # 当前迭代轮次
```

TypedDict方式的优势在于**轻量、简洁、与Python字典天然兼容**。节点函数接收到的State就是一个普通的Python字典，可以通过`state["question"]`直接访问字段，返回字段更新时也只需返回一个字典。这种"字典即状态"的设计降低了认知负担，使得节点函数的编写非常直观。

**方式二：Pydantic BaseModel方式**

对于需要运行时数据验证的场景，LangGraph也支持使用Pydantic的`BaseModel`定义State：

```python
from pydantic import BaseModel, Field
from typing import Annotated
import operator

class QnAStatePydantic(BaseModel):
    """问答工作流的状态定义（Pydantic版本）"""
    question: str = Field(description="用户原始问题")
    messages: Annotated[list, operator.add] = Field(
        default_factory=list,
        description="对话历史，采用追加模式"
    )
    context: str = Field(default="", description="检索到的上下文")
    answer: str = Field(default="", description="最终回答")
    iteration_count: int = Field(default=0, description="当前迭代轮次")
```

Pydantic方式的优势在于**运行时验证和默认值管理**。当节点返回的字段值类型不匹配时，Pydantic会在运行时抛出`ValidationError`，提前暴露数据问题。`Field`描述符还可以为每个字段添加描述信息和默认值，提升代码的自文档化程度。

**两种方式的对比与选择**

| 对比维度 | TypedDict | Pydantic BaseModel |
|---------|-----------|-------------------|
| 运行时验证 | 无（仅静态类型检查） | 有（类型不匹配时抛出ValidationError） |
| 默认值支持 | 不支持（字段未赋值时KeyError） | 支持（通过Field或类型默认值） |
| 性能 | 高（原生字典操作） | 中（Pydantic序列化/反序列化开销） |
| 代码简洁度 | 高（语法简洁） | 中（需要额外的Field声明） |
| 序列化兼容性 | 原生dict，天然可序列化 | 需要调用`.model_dump()`转为dict |
| 适用场景 | 大多数工作流（推荐首选） | 需要严格数据验证的复杂工作流 |

**实践建议**：对于大多数工作流，优先使用TypedDict方式。当State包含嵌套结构、需要严格的运行时校验、或需要在节点之间强制数据格式约束时，再考虑Pydantic方式。两种方式可以混合使用——例如用TypedDict定义图的主State，在特定节点内部使用Pydantic模型进行数据验证。

**Annotated标注的深层含义**

在上述两种State定义中，都出现了`Annotated[list, operator.add]`这一标注形式。这是LangGraph状态管理中最精妙的设计之一，其含义远超表面所见。

从Python类型系统的角度看，`Annotated`是Python 3.9引入的类型标注扩展机制（PEP 593），允许在类型提示的基础上附加任意元数据。`Annotated[list, operator.add]`的语义是："这个字段的类型是`list`，并且附带一个元数据`operator.add`"。在标准的Python类型检查（如mypy）看来，`operator.add`元数据会被忽略，不影响类型检查行为。

但LangGraph在运行时会**读取这个元数据**，并将其解释为该字段的**Reducer函数**（状态合并策略）。具体来说：当节点返回`{"messages": [new_message]}`时，LangGraph检查到`messages`字段带有`operator.add`标注，就会执行`state["messages"] = state["messages"] + [new_message]`（追加），而不是`state["messages"] = [new_message]`（覆盖）。

这种设计的精妙之处在于：**利用Python类型系统的标准扩展点来承载框架特定的运行时语义，既不破坏类型检查工具的兼容性，又实现了声明式的行为配置。** 开发者无需调用任何API来注册Reducer，只需在类型标注中"声明"即可。这种声明式（Declarative）而非命令式（Imperative）的配置方式，是LangGraph API设计中一贯追求的理念。

21.3节将深入讲解Reducer机制的全部细节。

**状态字段的设计原则**

良好的State设计遵循以下原则：

**第一，最小完备性原则。** State应包含工作流中所有节点需要共享和传递的信息，但不应包含仅在某一个节点内部使用的临时数据。临时数据应作为节点函数的局部变量处理，避免污染全局状态空间。

**第二，语义明确性原则。** 每个字段应有清晰的语义定义和类型约束。避免使用含义模糊的字段名（如`data`、`info`、`result`），使用具有业务语义的命名（如`retrieved_documents`、`classification_label`、`generated_answer`）。

**第三，更新策略前置原则。** 对于需要追加而非覆盖的字段（如消息历史、累积日志），必须在State定义时就通过`Annotated`标注Reducer，而非在节点函数中手动处理合并逻辑。

如图 21-1 所示，两种 State 定义方式对应两种使用形态：TypedDict 产出原生字典，轻量且性能高；Pydantic 产出模型实例，带来运行时校验与默认值管理。

```mermaid
flowchart LR
    A["State 定义"] --> B["TypedDict"]
    A --> C["Pydantic BaseModel"]
    B --> B1["原生字典 性能高"]
    C --> C1["运行时校验 默认值"]
```

<p align="center"><b>图 21-1 TypedDict 与 Pydantic 两种 State 定义方式</b></p>

多数工作流首选 TypedDict；当字段嵌套复杂、需要在运行时强制校验格式时，再使用 Pydantic。

如图 21-2 所示，一个 StateGraph 从定义到可执行严格经过五个步骤，与有限状态机的"定义状态空间—定义动作—定义转移—定义边界—实例化运行"一一对应。

```mermaid
flowchart LR
    A["1 定义 State"] --> B["2 注册 Node"]
    B --> C["3 添加 Edge"]
    C --> D["4 设置 START 与 END"]
    D --> E["5 compile 编译"]
```

<p align="center"><b>图 21-2 StateGraph 五步构建流程</b></p>

五步顺序不能颠倒：先有 State 才能注册节点，节点与边齐备后 compile 才会做结构验证并产出可执行图。

### 21.1.2 添加Node：注册计算节点

节点（Node）是图中的计算单元，承载工作流中的实际业务逻辑。在LangGraph中，节点通过`add_node`方法注册到图中。

**节点函数的签名**

LangGraph对节点函数的签名有明确的要求。最标准的签名形式是：接收当前State（字典或Pydantic模型实例），返回一个包含状态更新的字典：

```python
def my_node(state: QnAState) -> dict:
    """
    节点函数标准签名。

    参数:
        state: 当前图的共享状态，类型为State定义中指定的类型。
               对于TypedDict方式，state是一个字典。

    返回:
        dict: 包含需要更新的状态字段的字典。
              只有返回的字段会被更新，未返回的字段保持不变。
    """
    question = state["question"]
    result = some_computation(question)
    return {"answer": result}
```

**返回值语义：部分更新而非全量替换。** 节点函数返回的字典是一个**部分更新（Partial Update）**，而非全量替换。如果State有5个字段，节点只返回其中1个字段的更新，其余4个字段保持不变。这一设计极大地简化了节点函数的编写——每个节点只需关心自己负责的字段。

```python
# 正确：只返回需要更新的字段
def retrieve_node(state: QnAState) -> dict:
    docs = retriever.invoke(state["question"])
    return {"context": "\n".join(docs)}  # 只更新context，其余字段不变
```

**节点命名规范**：使用动词+名词的snake_case命名，如`"retrieve_documents"`、`"generate_answer"`。避免`"node_1"`、`"process"`等泛化名称。

**注册不同类型的计算单元**：除普通函数外，还支持Runnable对象（LangChain链）、lambda函数、以及子图（CompiledGraph）。

如图 21-3 所示，节点函数的输入是完整 State，输出是部分更新字典，合并由引擎按字段 Reducer 完成，节点自身不需要操心旧值如何保留。

```mermaid
flowchart LR
    S["完整 State"] --> N["节点函数"]
    N --> O["部分更新字典"]
    O --> R["引擎按 Reducer 合并"]
```

<p align="center"><b>图 21-3 节点的输入输出契约</b></p>

注册到图中的计算单元不限于普通函数：LangChain Runnable、lambda 以及编译后的子图都可以作为节点，只要符合同一输入输出契约。

### 21.1.3 添加Edge：定义控制流

边（Edge）定义了图中节点之间的控制流转移关系——即"执行完当前节点后，下一步去哪里"。LangGraph提供两种添加边的方法：`add_edge`和`add_conditional_edges`，它们在语义上有本质差异。

**add_edge：无条件转移**

`add_edge`用于定义固定的、无条件的执行顺序。当源节点执行完毕后，控制流无条件地转移到目标节点：

```python
# 从START到"retrieve_documents"的无条件转移
builder.add_edge(START, "retrieve_documents")

# 从"retrieve_documents"到"generate_answer"的无条件转移
builder.add_edge("retrieve_documents", "generate_answer")

# 从"generate_answer"到END的无条件转移
builder.add_edge("generate_answer", END)
```

普通边的语义等价于有限状态机中的**确定性转移**：在给定状态下，下一步是确定的，不需要任何判断逻辑。

**add_conditional_edges：动态路由**

`add_conditional_edges`用于定义基于状态值的动态路由。它接收一个路由函数（Routing Function），该函数检查当前State并返回下一个节点的名称：

```python
def route_by_quality(state: QnAState) -> str:
    """根据回答质量决定下一步走向"""
    if state.get("quality_score", 0) >= 0.8:
        return "finalize"        # 质量达标，进入最终化节点
    else:
        return "revise"          # 质量不达标，进入修改节点

builder.add_conditional_edges(
    "evaluate_quality",          # 源节点
    route_by_quality,            # 路由函数
    {                            # 路由映射表
        "finalize": "finalize_answer",
        "revise": "revise_answer"
    }
)
```

条件边的语义等价于有限状态机中的**条件转移**：下一步取决于当前状态的值，路由函数是转移规则的编码。

`add_edge`与`add_conditional_edges`的核心差异在于：前者的转移目标是静态的、在构建图时确定的；后者的转移目标是动态的、在运行图时根据状态值计算的。这两种边的配合使用，使得LangGraph能够表达从简单的线性流水线到复杂的自适应工作流的全部控制流模式。21.2节将深入讲解两种边的详细用法和设计模式。

### 21.1.4 设置入口点（Entry Point）与结束点（Finish）

每个LangGraph图都必须有明确的入口点和结束点，分别标记图的开始和终止位置。LangGraph通过两个特殊常量`START`和`END`来实现这一设计。

**START常量**

`START`是LangGraph预定义的虚拟节点标识，代表图的入口。通过`add_edge(START, "first_node")`将入口连接到实际的第一个计算节点。START本身不执行任何逻辑，它的作用是标记"图开始执行的位置"以及接收初始输入状态。

```python
from langgraph.graph import START, END

# 设置入口：图从"retrieve_documents"节点开始执行
builder.add_edge(START, "retrieve_documents")

# 也支持条件入口：根据输入动态选择第一个节点
builder.add_conditional_edges(
    START,
    route_by_question_type,
    {"factual": "fact_lookup", "analytical": "deep_analysis"}
)
```

**条件入口**的设计尤为实用——当工作流需要根据输入类型选择不同的处理路径时，可以在入口处就进行路由，避免了一个多余的"分发节点"。

**END常量**

`END`是标记图执行终止的虚拟节点。当控制流到达END时，图停止执行并返回最终状态。一个图可以有多个通向END的路径，表示不同的终止条件：

```python
# 路径一：正常完成
builder.add_edge("finalize_answer", END)

# 路径二：异常终止（例如超过重试次数）
builder.add_edge("error_handler", END)
```

**START与END的设计意义**

START和END的设计看似简单，实则体现了图结构的一个重要设计原则：**显式标记边界**。在纯图论中，可以通过入度为零的节点推断入口、出度为零的节点推断出口。但LangGraph选择了显式标记的方式，原因有三：

第一，**多入口支持**。一个图可以有多个入口路径（通过条件入口），而非依赖图结构推断。

第二，**多终止点支持**。不同的执行路径可以在不同的节点终止，每个终止点都通过`add_edge(node, END)`显式声明。

第三，**意图清晰性**。显式的START/END标记让图的意图一目了然——读者无需分析整个图的拓扑结构，就能快速识别入口和出口在哪里。

如图 21-4 所示，`START` 可以接普通边，也可以接条件入口按输入类型分发；多个节点都可以连向 `END`，表达正常完成、降级终止等不同出口。

```mermaid
flowchart TD
    ST["START"] --> R{"条件入口"}
    R -->|"文本"| A["文本预处理"]
    R -->|"图像"| B["图像预处理"]
    A --> C["统一处理节点"]
    B --> C
    C --> E1["END 正常结束"]
    C --> E2["END 降级终止"]
```

<p align="center"><b>图 21-4 START 与 END 虚拟节点的连接模式</b></p>

`START` 与 `END` 本身不执行逻辑，只是边界标记；显式标记让图的入口与出口在阅读代码时一目了然。

### 21.1.5 编译（compile）与运行图

完成节点和边的定义后，需要调用`compile()`方法将图从"构建态"编译为"可执行态"。这一步骤在整个构建流程中扮演着"质量关卡"的角色。

**compile做了什么？**

`compile()`方法在内部执行以下关键操作：

**第一，图结构验证。** 检查图是否满足运行所需的基本条件：

- 图必须有且仅有一个入口点（通过`add_edge(START, ...)`定义）
- 图必须至少有一个终止路径（通过`add_edge(..., END)`定义）
- 所有条件边引用的目标节点必须已被注册
- 图中不能存在无法到达的节点（孤立节点）
- 条件边的路由映射必须覆盖路由函数的所有可能返回值

如果验证失败，`compile()`会抛出明确的错误信息，指导开发者修复问题。这种"编译期检查"的设计将错误发现前移到运行之前，避免了运行时才暴露图结构缺陷。

**第二，生成CompiledGraph对象。** 编译成功后返回的`CompiledGraph`是一个**Runnable对象**——这意味着它实现了第4章中介绍的Runnable接口，具备`invoke()`、`stream()`、`batch()`、`ainvoke()`等标准方法。

```python
from langgraph.graph import StateGraph, START, END

# 构建阶段
builder = StateGraph(QnAState)
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

# 编译阶段
graph = builder.compile()

# graph 是 CompiledGraph，也是 Runnable
# 可以使用标准的Runnable接口调用
result = graph.invoke({"question": "什么是LangGraph？"})
print(result["answer"])
```

**CompiledGraph的Runnable接口**

CompiledGraph实现了Runnable接口这一设计，是LangGraph与LangChain深度整合的关键纽带。它意味着：

第一，**调用方式统一**。图的调用方式与LangChain中任何组件（模型、链、检索器）完全一致，都是`invoke()`/`stream()`/`batch()`。

第二，**可嵌套组合**。一个CompiledGraph可以作为另一个图中的节点被注册（子图模式），也可以被嵌入到LCEL链中。第22章将深入讲解子图模式。

第三，**配置传递一致**。Runnable接口的`config`参数（包含回调、元数据、并行度等配置）可以无缝传递到图的每个节点中。

**compile的参数**

`compile()`方法还支持若干可选参数，用于扩展图的行为：

```python
from langgraph.checkpoint.memory import InMemorySaver

# 添加检查点器（Checkpointer），实现状态持久化
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# 添加中断点（Interrupt），实现人工审批
graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["sensitive_operation"]  # 在执行该节点前中断
)
```

检查点（Checkpoint）机制和人机协同（Human-in-the-Loop）是LangGraph的高阶特性，将在第22章中详细讲解。

### 21.1.6 最小可运行示例与逐行解读

下面是一个只含单个节点的最小工作流，如图 21-5 所示，执行路径就是 `START → 节点 → END`。它不调用模型，只做字符串加工，目的是先跑通"定义—注册—连接—编译—调用"的完整链条。

```mermaid
flowchart LR
    ST["START"] --> N1["greet 节点"]
    N1 --> EN["END"]
```

<p align="center"><b>图 21-5 最小工作流的执行路径</b></p>

```python
# 代码 21-0：单节点最小工作流
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class GreetState(TypedDict):
    name: str        # 输入：用户名
    greeting: str    # 输出：问候语

def greet_node(state: GreetState) -> dict:
    """节点：读取 name 字段，返回 greeting 字段的增量更新"""
    return {"greeting": f"你好，{state['name']}，欢迎进入 LangGraph 工作流。"}

# 1. 以 State 类型创建构建器
builder = StateGraph(GreetState)
# 2. 注册节点，键为节点名，值为节点函数
builder.add_node("greet", greet_node)
# 3. 连接入口与节点、节点与结束标记
builder.add_edge(START, "greet")
builder.add_edge("greet", END)
# 4. 编译得到可执行的 CompiledGraph
graph = builder.compile()
# 5. 传入初始状态并同步调用
result = graph.invoke({"name": "开发者"})
print(result["greeting"])
# 输出示例：你好，开发者，欢迎进入 LangGraph 工作流。
```

逐行解读：`StateGraph(GreetState)` 声明状态 Schema；`add_node` 把函数绑定到节点名；两条 `add_edge` 分别定义入口与出口；`compile()` 完成结构验证并冻结图结构；`invoke` 接收初始 State，返回最终 State。这个例子虽然简单，但已经包含了后续所有复杂工作流的全部骨架。

---

## 21.2 边的类型详解

21.1节对边做了初步介绍，本节将深入讲解每种边的详细用法、设计模式和最佳实践。边是LangGraph工作流中控制逻辑流的核心机制——如果把节点比作"做事的地方"，那么边就是"决定做事顺序的规则"。

### 21.2.1 普通边（Normal Edge）：无条件转移

普通边是最简单的边类型，表示节点之间的固定执行顺序。它通过`add_edge(source, target)`添加，语义是："当`source`节点执行完毕后，无条件地执行`target`节点"。

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(MyState)
builder.add_node("step_a", step_a_func)
builder.add_node("step_b", step_b_func)
builder.add_node("step_c", step_c_func)

# 定义固定的执行顺序：START -> A -> B -> C -> END
builder.add_edge(START, "step_a")
builder.add_edge("step_a", "step_b")
builder.add_edge("step_b", "step_c")
builder.add_edge("step_c", END)
```

普通边构成的执行路径是一条**线性链**——每个节点有且仅有一个后继节点。这种模式适用于步骤固定、无需动态分支的工作流，如标准的RAG流水线（检索 -> 增强提示 -> 生成）。

需要注意的是，在StateGraph中，不能从同一个源节点添加多条普通边来实现扇出（Fan-out）——那会导致运行时错误。扇出需要通过`Send` API或并行节点来实现，第22章将详细讲解。

### 21.2.2 条件边（Conditional Edge）：动态路由

条件边是LangGraph实现智能路由的核心机制。它通过`add_conditional_edges`添加，允许根据运行时的状态值动态决定下一个执行的节点。

**路由函数的设计原则**

条件边的核心是**路由函数（Routing Function）**。路由函数接收当前State作为参数，返回一个字符串标识，指示下一个应执行的节点（或路由映射表中的键）。设计路由函数应遵循三大原则：

**第一，完备性原则。** 路由函数必须覆盖所有可能的状态值，不能出现"未定义行为"。如果存在某些状态组合下路由函数无法返回有效结果的情况，应提供默认分支兜底：

```python
def route_by_question_type(state: QnAState) -> str:
    """根据问题类型路由到不同的处理分支"""
    question = state["question"].lower()
    if "代码" in question or "编程" in question:
        return "coding"
    elif "数据" in question or "统计" in question:
        return "data_analysis"
    elif "概念" in question or "定义" in question:
        return "definition"
    else:
        return "general"  # 默认分支：兜底处理
```

**第二，确定性原则。** 对于相同的输入状态，路由函数必须返回相同的结果。避免在路由函数中引入随机性或依赖外部不可控状态（如当前时间），否则图的行为将变得不可预测和不可测试。

**第三，纯函数原则。** 路由函数应该是**纯函数（Pure Function）**——它只读取State、不修改State、不调用外部副作用（如网络请求、数据库写入）。路由函数的职责是"判断"，不是"执行"。执行逻辑应放在节点中。

```python
# 错误示范：路由函数中混入了副作用
def bad_router(state: QnAState) -> str:
    log_to_database(state["question"])      # 副作用：不应在路由函数中执行
    result = model.invoke(state["question"]) # 副作用：调用模型
    state["processed"] = True               # 副作用：修改状态
    return "next_node"

# 正确示范：纯路由函数
def good_router(state: QnAState) -> str:
    # 只读取状态，做判断，不产生任何副作用
    if state.get("needs_review", False):
        return "review"
    return "auto_process"
```

**Literal类型标注的价值**

为了在编译期获得更好的类型检查和IDE提示，推荐使用Python的`Literal`类型为路由函数标注返回值类型。`Literal`明确限定了函数可能返回的所有字符串值，这些值应与`add_conditional_edges`的路由映射表完全对应：

```python
from typing import Literal

def route_by_quality(state: QnAState) -> Literal["accept", "revise", "reject"]:
    """
    根据回答质量路由到不同的处理分支。

    返回值的Literal类型明确列出了所有可能的路由目标，
    与add_conditional_edges的路由映射表一一对应。
    """
    score = state.get("quality_score", 0.0)
    if score >= 0.8:
        return "accept"
    elif score >= 0.5:
        return "revise"
    else:
        return "reject"

# 路由映射表将路由函数的返回值映射到实际节点名
builder.add_conditional_edges(
    "evaluate_quality",
    route_by_quality,
    {
        "accept": "finalize_answer",
        "revise": "revise_answer",
        "reject": "error_handler"
    }
)
```

`Literal`标注的价值不仅在于类型安全，更在于**文档化**——其他开发者阅读代码时，一眼就能看到路由函数的所有可能分支。当路由函数的返回值不在`Literal`范围内时，mypy等静态类型检查工具会发出警告，LangGraph在`compile()`阶段也会验证映射表的完备性。

**路径映射表的作用**

`add_conditional_edges`的第三个参数——路径映射表（Path Map）——将路由函数的返回值映射到实际的节点名称。这一层间接映射的设计看似多余，实则有重要的工程价值：

**第一，解耦路由逻辑与节点命名。** 路由函数返回的是业务语义标签（如`"accept"`、`"revise"`），而非节点的技术名称（如`"finalize_answer_v2"`）。当节点重命名时，只需修改映射表，无需修改路由函数。

**第二，默认直通模式。** 如果路由函数的返回值与节点名称完全一致，可以省略映射表：

```python
# 路由函数直接返回节点名称，省略映射表
def route_by_type(state) -> Literal["coding_node", "general_node"]:
    if "code" in state["question"]:
        return "coding_node"
    return "general_node"

# 省略映射表：返回值直接作为节点名使用
builder.add_conditional_edges("classify", route_by_type)
```

如图 21-6 所示，条件边的执行链条是：源节点执行完毕后，路由函数读取 State 并返回语义标签，映射表把标签翻译为实际节点名，控制流才进入对应节点。

```mermaid
flowchart TD
    SRC["源节点执行完毕"] --> RF["路由函数读取 State"]
    RF --> KEY["返回语义标签"]
    KEY --> MAP{"路径映射表"}
    MAP -->|"accept"| N1["finalize 节点"]
    MAP -->|"revise"| N2["revise 节点"]
    MAP -->|"reject"| N3["error 节点"]
```

<p align="center"><b>图 21-6 条件边路由机制</b></p>

映射表这一层间接解耦了业务标签与节点命名：节点改名时只需调整映射表，路由函数不必改动。

### 21.2.3 入口边与结束边

入口边和结束边在语法上与普通边和条件边完全相同，但语义上有特殊意义。

**条件入口**可根据输入的不同从不同的节点开始执行，避免了一个多余的"分发节点"：

```python
def entry_router(state) -> Literal["text_path", "image_path", "audio_path"]:
    """根据输入的多媒体类型选择不同的处理路径"""
    input_type = state.get("input_type", "text")
    if input_type == "image":
        return "image_path"
    elif input_type == "audio":
        return "audio_path"
    return "text_path"

builder.add_conditional_edges(START, entry_router, {
    "text_path": "text_preprocessor",
    "image_path": "image_preprocessor",
    "audio_path": "audio_preprocessor"
})
```

**多终止点设计**让工作流可以优雅地处理各种边界情况，而不是强制所有路径汇聚到同一个终点：

```python
builder.add_edge("finalize_answer", END)       # 正常完成
builder.add_edge("fallback_answer", END)       # 降级回答
builder.add_edge("max_retries_handler", END)   # 异常终止
```

---

## 21.3 状态的更新与合并（核心重点）

状态更新机制是LangGraph中最核心、也最容易产生认知盲区的设计。理解状态更新的工作原理——尤其是**覆盖更新**与**追加更新**的差异——是正确构建LangGraph工作流的基础。本节将从底层原理出发，彻底讲透这一机制。

### 21.3.1 覆盖更新（默认行为）

当一个State字段**没有**通过`Annotated`标注Reducer时，LangGraph对该字段采用**覆盖更新（Overwrite Update）**策略：节点返回的字段值直接替换State中原有的值。

```python
from typing import TypedDict

class SimpleState(TypedDict):
    text: str
    count: int

# 覆盖更新的工作过程：
# 初始状态：{"text": "hello", "count": 0}
# 节点A返回：{"text": "world"}
# 更新后状态：{"text": "world", "count": 0}
#              ^-- 被覆盖了        ^-- 未被返回，保持不变
```

覆盖更新是最直观、最符合直觉的行为。对于大多数标量字段（字符串、整数、布尔值），覆盖更新是正确的语义——例如`answer`字段只需保留最新的回答，`count`字段只需保留最新的计数。

**为什么覆盖是默认行为？**

这一设计决策源于有限状态机的理论基础。在经典状态机模型中，每个状态变量在每次转移后都有一个确定的值——新值取代旧值，这是状态机的基本语义。LangGraph选择覆盖作为默认行为，正是遵循了这一经典语义。

更深层的原因是：**LangGraph无法自动推断开发者的意图**。当一个节点返回`{"messages": [new_msg]}`时，LangGraph无法判断开发者的意图是"用新消息替换全部消息"（覆盖）还是"在现有消息基础上追加新消息"（追加）。在意图不明确的情况下，LangGraph选择了最保守、最通用的策略——覆盖。开发者如果需要追加行为，必须通过`Annotated`显式声明。

**覆盖更新的风险**

覆盖更新的风险在于：**当多个节点都需要向同一个字段贡献数据时，后执行的节点会覆盖先执行的节点写入的数据。** 这在消息历史、日志累积、多源检索结果合并等场景中会导致数据丢失。

```python
class RiskyState(TypedDict):
    messages: list  # 没有Reducer标注！

def node_a(state: RiskyState) -> dict:
    """节点A：添加一条消息"""
    return {"messages": [{"role": "A", "content": "来自A的消息"}]}

def node_b(state: RiskyState) -> dict:
    """节点B：也添加一条消息"""
    return {"messages": [{"role": "B", "content": "来自B的消息"}]}

# 执行顺序：node_a -> node_b
# 期望结果：messages包含两条消息
# 实际结果：messages只包含node_b的消息！
#
# 原因：node_b返回的{"messages": [...]}覆盖了node_a写入的值
# node_a的消息被静默丢失了
```

这是一个非常隐蔽的缺陷——代码在语法层面完全正确，运行时也不会抛出任何异常，但数据却在不知不觉中丢失了。这类问题在复杂工作流中极难排查，因为问题不会立即显现，而是在下游节点消费数据时才暴露。LangGraph的Reducer机制正是为从根本上消除这一隐患而设计的。

### 21.3.2 追加更新（Annotated + Reducer）

要启用追加更新，需要在State定义中使用`Annotated`为字段附加一个**Reducer函数**。Reducer函数定义了"当节点返回新值时，如何将新值与旧值合并"：

```python
from typing import TypedDict, Annotated
import operator

class SafeState(TypedDict):
    # 使用Annotated标注Reducer：messages字段采用追加模式
    messages: Annotated[list, operator.add]

def node_a(state: SafeState) -> dict:
    return {"messages": [{"role": "A", "content": "来自A的消息"}]}

def node_b(state: SafeState) -> dict:
    return {"messages": [{"role": "B", "content": "来自B的消息"}]}

# 执行顺序：node_a -> node_b
# 期望结果：messages包含两条消息
# 实际结果：messages包含两条消息（追加模式生效）
#
# 原因：operator.add作为Reducer，执行的是：
#   state["messages"] = state["messages"] + [{"role": "A", ...}]
#   state["messages"] = state["messages"] + [{"role": "B", ...}]
# 结果是追加而非覆盖
```

**Reducer的工作原理**

Reducer的核心机制可以用以下伪代码精确描述：

```python
def _apply_state_update(state: dict, node_output: dict, state_schema):
    """
    LangGraph内部的状态更新逻辑（简化版伪代码）。

    此函数展示了LangGraph在每次节点执行后，
    如何将节点返回的局部更新合并到全局状态中。
    """
    for field_name, new_value in node_output.items():
        field_annotation = _get_annotation(state_schema, field_name)

        # 检查字段是否有Annotated标注（即是否声明了Reducer）
        reducer = _extract_reducer(field_annotation)

        if reducer is not None:
            # 有Reducer：用Reducer函数合并旧值和新值
            old_value = state.get(field_name)
            state[field_name] = reducer(old_value, new_value)
        else:
            # 无Reducer：直接覆盖（默认行为）
            state[field_name] = new_value

    return state
```

从这段伪代码可以清晰地看到状态更新的完整决策流程：

**第一步**，遍历节点返回的每个字段。节点返回的是部分更新，因此只需处理返回的字段，未返回的字段自然保持不变。

**第二步**，检查字段的类型标注中是否包含Reducer。LangGraph通过Python的`typing.get_type_hints()`机制读取`Annotated`的元数据，提取其中的Reducer函数。

**第三步**，根据是否存在Reducer选择不同的更新策略。有Reducer时执行`reducer(old_value, new_value)`合并，无Reducer时直接赋值覆盖。

这就是为什么覆盖是默认行为——因为在没有显式声明合并策略的情况下，LangGraph采取了最保守的策略。这也是为什么必须主动为需要追加的字段添加Reducer——LangGraph无法自动推断开发者的意图，只有开发者自己知道某个字段应该是"覆盖"还是"追加"。

**Python类型系统的巧妙运用**

LangGraph对`Annotated`的使用是Python类型系统"元编程"的一个优雅范例。`Annotated`在PEP 593中的设计初衷是"为类型检查器之外的消费者提供元数据通道"。LangGraph巧妙地利用了这一通道，将框架特定的运行时语义（Reducer）嵌入到标准的类型标注中。这种设计带来了三重收益：

**第一，零API学习成本。** 开发者不需要学习任何新的API来注册Reducer——只需使用Python标准的`Annotated`语法即可。

**第二，不干扰静态分析。** mypy、pyright等类型检查工具会忽略`Annotated`的元数据部分，不会因为Reducer标注而产生类型错误。对于静态分析工具来说，`Annotated[list, operator.add]`等同于`list`。

**第三，声明式配置。** Reducer的定义与State的定义合二为一，无需在别处单独注册。当开发者阅读State定义时，每个字段的更新策略一目了然——有`Annotated`标注的字段是追加模式，没有的是覆盖模式，一眼可辨。

### 21.3.3 内置Reducer

| Reducer | 语义 | 适用类型 | 场景 |
|---------|------|---------|------|
| `operator.add` | 加法/拼接 | int, float, list | 消息追加、Token累计 |
| `operator.concat` | 序列连接 | list, tuple | 日志累积 |
| `operator.or_` | 集合并集 | set | 实体去重 |
| `operator.and_` | 集合交集 | set | 共识过滤 |
| `min`/`max` | 极值 | int, float | 分数跟踪 |

### 21.3.4 自定义Reducer函数（四个实战案例）

内置Reducer覆盖了最常见的场景，但在实际项目中，往往需要更复杂的合并逻辑。LangGraph允许使用**任意Python函数**作为Reducer，只要该函数满足以下签名：

```python
def my_reducer(old_value: T, new_value: T) -> T:
    """
    Reducer函数签名规范。

    参数:
        old_value: State中字段的当前值（首次执行时可能为None）
        new_value: 节点返回的新值
    返回:
        合并后的值，将作为State字段的新值
    """
    ...
```

自定义Reducer的设计灵活性是LangGraph状态管理的核心优势之一。通过自定义Reducer，开发者可以精确控制每个字段的合并策略，使其完美匹配业务需求。以下通过四个实战案例展示不同场景下自定义Reducer的设计方法。

**案例一：去重Reducer（Deduplication Reducer）**

场景：多个节点各自检索文档，需要合并结果并去除重复文档。在多源RAG工作流中，网络检索和数据库检索可能返回相同的文档，去重Reducer确保最终结果中每篇文档只出现一次。

```python
from typing import TypedDict, Annotated

def dedup_reducer(old_list: list | None, new_list: list) -> list:
    """
    去重Reducer：合并两个列表并去除重复元素。
    保持元素首次出现的顺序。

    参数:
        old_list: 已有的文档列表（首次执行时为None）
        new_list: 新检索到的文档列表
    返回:
        去重后的合并列表
    """
    if old_list is None:
        return list(new_list)

    seen = set()
    result = []

    for item in old_list:
        key = item if isinstance(item, (str, int, float)) else str(item)
        if key not in seen:
            seen.add(key)
            result.append(item)

    for item in new_list:
        key = item if isinstance(item, (str, int, float)) else str(item)
        if key not in seen:
            seen.add(key)
            result.append(item)

    return result

class ResearchState(TypedDict):
    """研究状态：多源文档检索"""
    query: str
    documents: Annotated[list, dedup_reducer]

def web_search_node(state: ResearchState) -> dict:
    """网络搜索节点"""
    docs = ["文档A：LangGraph入门指南", "文档B：状态机原理", "文档C：图数据库概述"]
    return {"documents": docs}

def database_search_node(state: ResearchState) -> dict:
    """数据库检索节点：部分文档与网络检索结果重复"""
    docs = ["文档B：状态机原理", "文档C：图数据库概述", "文档D：工作流引擎对比"]
    return {"documents": docs}

# web_search_node 和 database_search_node 先后执行后：
# documents = ["文档A：...", "文档B：...", "文档C：...", "文档D：..."]
# 文档B和文档C只出现一次（去重生效）
```

**案例二：投票Reducer（Voting Reducer）**

场景：多个分类器节点各自给出分类结果，通过投票机制确定最终分类。这种"集成学习"思路可以提升分类的可靠性——单个分类器可能出错，但多个分类器的投票结果更加稳健。

```python
from typing import TypedDict, Annotated
from collections import Counter

def voting_reducer(old_votes: dict | None, new_votes: dict) -> dict:
    """
    投票Reducer：累积各分类器的投票结果，计算当前领先分类。

    参数:
        old_votes: {"votes": {"类别A": 2, "类别B": 1}, "leading": "类别A"}
        new_votes: {"votes": {"类别A": 1}, "leading": "类别A"}
    返回:
        合并后的投票结果，包含累计票数和当前领先分类
    """
    if old_votes is None:
        old_votes = {"votes": {}, "leading": None}

    merged = Counter(old_votes.get("votes", {}))
    merged.update(new_votes.get("votes", {}))
    leading = merged.most_common(1)[0][0] if merged else None

    return {"votes": dict(merged), "leading": leading}

class ClassificationState(TypedDict):
    """分类状态：多模型投票决策"""
    text: str
    classification: Annotated[dict, voting_reducer]
    final_label: str

def classifier_a_node(state: ClassificationState) -> dict:
    """分类器A：基于关键词规则"""
    return {"classification": {"votes": {"技术": 1}, "leading": "技术"}}

def classifier_b_node(state: ClassificationState) -> dict:
    """分类器B：基于LLM"""
    return {"classification": {"votes": {"技术": 1}, "leading": "技术"}}

def classifier_c_node(state: ClassificationState) -> dict:
    """分类器C：基于统计模型"""
    return {"classification": {"votes": {"商业": 1}, "leading": "商业"}}

# 三个分类器节点依次执行后：
# classification = {"votes": {"技术": 2, "商业": 1}, "leading": "技术"}
```

**案例三：最新N条Reducer（Sliding Window Reducer）**

场景：消息历史持续增长会导致上下文窗口溢出，需要保留最新的N条消息，避免超出模型的Token限制。这在长对话场景中尤为重要——保留最近的上下文，丢弃较早的、可能已经不再相关的消息。

```python
from typing import TypedDict, Annotated

def make_keep_last_n_reducer(n: int):
    """
    工厂函数：创建保留最新N条消息的Reducer。

    这是一种Reducer工厂（Reducer Factory）模式——
    通过闭包捕获配置参数n，生成定制化的Reducer函数。
    开发者可以在不同的State定义中复用同一个工厂，
    只需传入不同的参数。
    """
    def keep_last_n_reducer(old_messages: list | None, new_messages: list) -> list:
        """
        滑动窗口Reducer：合并消息列表后只保留最后N条。

        当消息总数超过窗口大小n时，最早的消息会被丢弃。
        """
        if old_messages is None:
            old_messages = []
        combined = old_messages + new_messages
        return combined[-n:] if len(combined) > n else combined

    return keep_last_n_reducer

class ConversationState(TypedDict):
    """对话状态：限制消息历史长度，避免Token溢出"""
    user_input: str
    messages: Annotated[list, make_keep_last_n_reducer(10)]
    response: str
```

这种**Reducer工厂函数（Reducer Factory）** 的设计模式非常实用——通过闭包（Closure）捕获配置参数`n`，生成定制化的Reducer函数。这是Python函数式编程能力在LangGraph中的典型应用。

**案例四：优先级Reducer（Priority Reducer）**

场景：多个节点可能更新同一个配置字段，需要基于优先级规则决定哪个值胜出。当多个节点"竞争"更新同一字段时，优先级Reducer确保高优先级的值不会被低优先级的值覆盖。

```python
from typing import TypedDict, Annotated

PRIORITY_MAP = {"low": 1, "medium": 2, "high": 3, "critical": 4}

def priority_reducer(old_value: dict | None, new_value: dict) -> dict:
    """
    优先级Reducer：比较新旧值的优先级，保留优先级更高的值。

    当多个节点竞争更新同一个字段时，只有优先级更高的值
    才能覆盖当前值。相同优先级时保留旧值（先到先得）。
    """
    if old_value is None:
        return new_value

    old_p = PRIORITY_MAP.get(old_value.get("priority", "low"), 0)
    new_p = PRIORITY_MAP.get(new_value.get("priority", "low"), 0)

    if new_p > old_p:
        return new_value
    return old_value

class AlertState(TypedDict):
    """告警状态：优先级竞争机制"""
    system_name: str
    alert: Annotated[dict, priority_reducer]
```

### 21.3.5 最佳实践与综合实战

为累积型字段显式标注Reducer；Reducer必须处理None值；Reducer必须是纯函数；合理选择覆盖与追加；文档化State设计。

如图 21-7 所示，两种更新策略的差异集中在旧值的去向：无 Reducer 标注时新值直接覆盖旧值；标注 Reducer 后旧值与新值按归并函数合并，历史内容得以保留。

```mermaid
flowchart LR
    subgraph OW["覆盖更新：无 Reducer"]
        O0["旧值 answer"] --> O1["节点返回新值"]
        O1 --> O2["新值替换旧值"]
    end
    subgraph AP["追加更新：Annotated Reducer"]
        A0["旧列表 messages"] --> A1["节点返回新条目"]
        A1 --> A2["Reducer 合并保留两者"]
    end
```

<p align="center"><b>图 21-7 覆盖更新与 Reducer 追加的数据流对比</b></p>

标量字段（回答、评分、状态标志）通常用覆盖；消息历史、日志、多源结果等累积字段必须显式标注追加或归并 Reducer。

#### 21.3.5.1 综合实战：自定义 Reducer 的多场景应用

以下代码将21.3.4节中的多个自定义Reducer整合到一个完整的工作流中，演示Reducer在实际场景中的协同工作：

```python
"""
代码21-2：自定义Reducer综合实战
==============================
环境依赖：langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv（统一清单见 requirements.txt）
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL 环境变量
执行方式：python chapter21_custom_reducers.py
预期输出：多源文档检索工作流，演示去重Reducer、滑动窗口Reducer的协同效果
"""

import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
import operator

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

# ============================================================
# 自定义Reducer定义
# ============================================================

def dedup_reducer(old_list: list | None, new_list: list) -> list:
    """去重Reducer：合并列表并去除重复元素，保持首次出现顺序"""
    if old_list is None:
        return list(new_list)
    seen = set()
    result = []
    for item in old_list:
        key = item if isinstance(item, (str, int, float)) else str(item)
        if key not in seen:
            seen.add(key)
            result.append(item)
    for item in new_list:
        key = item if isinstance(item, (str, int, float)) else str(item)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result

def make_keep_last_n_reducer(n: int):
    """Reducer工厂：创建保留最新N条消息的滑动窗口Reducer"""
    def keep_last_n_reducer(old_messages: list | None, new_messages: list) -> list:
        if old_messages is None:
            old_messages = []
        combined = old_messages + new_messages
        return combined[-n:] if len(combined) > n else combined
    return keep_last_n_reducer

# ============================================================
# 状态定义
# ============================================================

class MultiSourceResearchState(TypedDict):
    """
    多源研究状态定义。

    字段说明：
        query (str): 研究查询，覆盖更新
        web_docs (list): 网络检索文档，去重追加
        db_docs (list): 数据库检索文档，去重追加
        all_documents (list): 合并后的全部文档，去重追加
        messages (list): 操作日志，滑动窗口（保留最新8条）
        summary (str): 最终摘要，覆盖更新
    """
    query: str
    web_docs: Annotated[list, dedup_reducer]
    db_docs: Annotated[list, dedup_reducer]
    all_documents: Annotated[list, dedup_reducer]
    messages: Annotated[list, make_keep_last_n_reducer(8)]
    summary: str

# ============================================================
# 节点函数
# ============================================================

load_dotenv()
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

def web_search_node(state: MultiSourceResearchState) -> dict:
    """网络搜索节点：模拟从互联网检索文档"""
    query = state["query"]
    # 模拟网络检索结果（部分文档将与数据库检索结果重复）
    docs = [
        f"网络文档1：关于'{query}'的技术白皮书",
        f"网络文档2：'{query}'最佳实践指南",
        f"网络文档3：'{query}'行业报告汇编",
    ]
    return {
        "web_docs": docs,
        "all_documents": docs,
        "messages": [{"node": "web_search", "found": len(docs), "source": "web"}]
    }

def database_search_node(state: MultiSourceResearchState) -> dict:
    """数据库搜索节点：模拟从内部知识库检索文档"""
    query = state["query"]
    # 模拟数据库检索结果（包含与网络检索重复的文档）
    docs = [
        f"网络文档2：'{query}'最佳实践指南",      # 与网络结果重复
        f"数据库文档1：'{query}'内部技术规范",
        f"数据库文档2：'{query}'项目案例研究",
    ]
    return {
        "db_docs": docs,
        "all_documents": docs,
        "messages": [{"node": "database_search", "found": len(docs), "source": "db"}]
    }

def merge_and_summarize_node(state: MultiSourceResearchState) -> dict:
    """合并摘要节点：基于全部文档生成研究摘要"""
    all_docs = state.get("all_documents", [])
    docs_text = "\n".join(f"- {doc}" for doc in all_docs)

    messages = [
        SystemMessage(content="你是一个研究助理。基于提供的文档列表，生成简洁的研究摘要。"),
        HumanMessage(content=f"查询：{state['query']}\n\n检索到的文档：\n{docs_text}\n\n请生成摘要。")
    ]
    response = llm.invoke(messages)

    return {
        "summary": response.content,
        "messages": [{"node": "summarize", "doc_count": len(all_docs)}]
    }

# ============================================================
# 构建并运行图
# ============================================================

def build_research_graph():
    """构建多源研究工作流图"""
    builder = StateGraph(MultiSourceResearchState)

    builder.add_node("web_search", web_search_node)
    builder.add_node("database_search", database_search_node)
    builder.add_node("merge_and_summarize", merge_and_summarize_node)

    builder.add_edge(START, "web_search")
    builder.add_edge("web_search", "database_search")
    builder.add_edge("database_search", "merge_and_summarize")
    builder.add_edge("merge_and_summarize", END)

    return builder.compile()

if __name__ == "__main__":
    graph = build_research_graph()

    result = graph.invoke({
        "query": "LangGraph状态管理与Reducer机制",
        "web_docs": [],
        "db_docs": [],
        "all_documents": [],
        "messages": [],
        "summary": ""
    })

    print("=" * 60)
    print(f"查询：{result['query']}")
    print(f"\n网络文档（{len(result['web_docs'])}篇）：")
    for doc in result["web_docs"]:
        print(f"  - {doc}")
    print(f"\n数据库文档（{len(result['db_docs'])}篇）：")
    for doc in result["db_docs"]:
        print(f"  - {doc}")
    print(f"\n合并后文档（{len(result['all_documents'])}篇，去重后）：")
    for doc in result["all_documents"]:
        print(f"  - {doc}")
    print(f"\n摘要：{result['summary']}")
    print(f"\n操作日志（最多8条）：{result['messages']}")
    print("=" * 60)
```

此代码演示了两个关键的Reducer协同效果：

**去重Reducer的效果**：网络检索返回3篇文档，数据库检索返回3篇文档（其中1篇与网络结果重复）。通过`dedup_reducer`，`all_documents`字段最终包含5篇不重复的文档，而非6篇。

**滑动窗口Reducer的效果**：`messages`字段使用`make_keep_last_n_reducer(8)`，确保操作日志最多保留8条。即使工作流经历更多节点执行，历史日志也不会无限增长，有效控制了Token消耗。

---

## 21.4 图的执行模式

CompiledGraph作为Runnable对象，支持LangChain标准的四种执行模式：同步（invoke）、流式（stream）、异步（ainvoke/astream）和批量（batch）。此外，LangGraph还提供了`astream_events`这一细粒度事件流模式。不同模式适用于不同的场景，理解它们的差异是选择正确执行方式的基础。

### 21.4.1 同步执行：invoke

`invoke`是最基本的执行模式：传入初始状态，等待图完整执行，返回最终状态。

```python
graph = builder.compile()

# 同步执行：阻塞等待完整结果
result = graph.invoke({
    "question": "什么是LangGraph？",
    "messages": [],
    "context": "",
    "answer": "",
    "iteration_count": 0
})

print(result["answer"])       # 最终回答
print(result["messages"])     # 完整的消息历史
```

`invoke`的返回值是图的**最终状态**——一个包含所有字段最终值的字典。适用场景：不需要中间过程、只需要最终结果；图执行时间较短；在同步代码上下文中使用。

### 21.4.2 流式执行：stream

`stream`模式以生成器的方式逐步输出图的执行过程，适用于需要实时展示进度的场景。LangGraph的`stream`方法通过`stream_mode`参数控制输出的粒度和格式。

**stream_mode = "values"：完整状态快照**

输出每个节点执行后的完整State字典。每次产出一个完整的状态快照，适合需要监控全局状态变化的场景：

```python
# stream_mode="values"：每个节点执行后输出完整状态
for state_snapshot in graph.stream(
    initial_state,
    stream_mode="values"
):
    print(f"--- 节点执行后的状态 ---")
    print(f"  context长度: {len(state_snapshot.get('context', ''))}")
    print(f"  answer长度: {len(state_snapshot.get('answer', ''))}")
    print(f"  messages数量: {len(state_snapshot.get('messages', []))}")
```

**stream_mode = "updates"：状态增量**

输出每个节点执行后的状态增量（只包含该节点更新的字段）。这是最常用的流式模式，因为它输出的数据量最小，且能清晰展示每个节点的贡献：

```python
# stream_mode="updates"：每个节点执行后输出增量更新
for node_update in graph.stream(initial_state, stream_mode="updates"):
    # node_update 是一个字典，键为节点名，值为该节点的输出
    for node_name, output in node_update.items():
        print(f"--- 节点 [{node_name}] 的更新 ---")
        print(f"  更新的字段: {list(output.keys())}")
```

**stream_mode = "messages"：消息粒度流式输出**

每当一个节点产生新的消息（通常是LLM的流式输出），立即将该消息推送给调用者。这是实现"逐字输出"效果的核心模式，适用于聊天界面和实时交互场景：

```python
# stream_mode="messages"：逐消息流式输出
for message_chunk, metadata in graph.stream(
    initial_state,
    stream_mode="messages"
):
    # message_chunk 是 AIMessageChunk 或其他消息类型
    # metadata 包含节点名等信息
    if hasattr(message_chunk, "content") and message_chunk.content:
        print(message_chunk.content, end="", flush=True)
```

**stream_mode = "custom"：自定义事件流**

允许节点通过`StreamWriter`主动推送自定义事件。这种模式赋予节点开发者完全控制输出内容的自由度，适用于需要自定义进度条、业务事件通知等场景：

```python
from langgraph.types import StreamWriter

def generate_node(state: QnAState, writer: StreamWriter) -> dict:
    """生成节点：使用custom stream推送自定义事件"""
    writer({"event": "generation_start", "timestamp": "..."})

    # 模拟逐步生成
    for i, chunk in enumerate(generate_answer(state)):
        writer({"event": "chunk", "index": i, "text": chunk})

    answer = "完整回答..."
    writer({"event": "generation_complete"})
    return {"answer": answer}

# 使用custom模式接收自定义事件
for event in graph.stream(initial_state, stream_mode="custom"):
    print(f"自定义事件: {event}")
```

**stream_mode对比表**

| stream_mode | 输出内容 | 输出粒度 | 典型场景 |
|------------|---------|---------|---------|
| `"values"` | 完整状态快照 | 每节点一次 | 调试、状态监控 |
| `"updates"` | 状态增量 | 每节点一次 | 进度追踪、增量UI更新 |
| `"messages"` | 消息对象 | 每消息一次 | LLM逐字输出、聊天界面 |
| `"custom"` | 自定义事件 | 节点主动推送 | 自定义进度条、业务事件 |

`stream_mode`还支持同时传入多个模式，以列表形式接收多种输出：

```python
# 同时接收updates和messages两种流
for chunk in graph.stream(initial_state, stream_mode=["updates", "messages"]):
    print(chunk)
```

如图 21-8 所示，同一个图通过 `stream` 输出时，四种 `stream_mode` 只是输出粒度不同：values 给完整快照，updates 给节点增量，messages 给到消息，custom 给节点主动推送的自定义事件。

```mermaid
flowchart TB
    G["CompiledGraph.stream"] --> V["values 完整状态快照"]
    G --> U["updates 节点增量"]
    G --> M["messages 消息粒度"]
    G --> C["custom 自定义事件"]
```

<p align="center"><b>图 21-8 四种 stream_mode 的输出粒度</b></p>

进度监控常用 updates，聊天界面逐字输出常用 messages，状态调试用 values，自定义业务通知用 custom。

### 21.4.3 异步执行：ainvoke / astream

异步执行模式基于Python的`asyncio`框架，适用于IO密集型场景（如并发调用多个模型API、并行检索多个数据源）：

```python
import asyncio

async def run_graph_async():
    """异步执行图"""
    # 异步调用：等待完整结果
    result = await graph.ainvoke(initial_state)
    print(result["answer"])

    # 异步流式调用：逐步接收输出
    async for state_snapshot in graph.astream(
        initial_state,
        stream_mode="updates"
    ):
        for node_name, output in state_snapshot.items():
            print(f"节点 [{node_name}] 完成，更新字段: {list(output.keys())}")

asyncio.run(run_graph_async())
```

异步模式的价值在于：当图中包含IO密集型操作时（如网络请求），`asyncio`可以在等待IO完成的间隙执行其他任务，提升整体吞吐量。如果节点内部使用了`await`（如`await model.ainvoke()`），应优先使用`ainvoke`/`astream`调用图。

### 21.4.4 批量执行：batch

`batch`模式允许一次性提交多个不同的输入，框架自动优化并行执行：

```python
# 批量执行：同时处理多个不同的问题
inputs = [
    {"question": "什么是LangGraph？", "messages": [], "context": "", "answer": "", "iteration_count": 0},
    {"question": "什么是RAG？", "messages": [], "context": "", "answer": "", "iteration_count": 0},
    {"question": "什么是Agent？", "messages": [], "context": "", "answer": "", "iteration_count": 0},
]

# batch自动并行处理多个输入
results = graph.batch(inputs)

for i, result in enumerate(results):
    print(f"问题 {i+1}: {result['answer'][:50]}...")

# 限制最大并发数
results = graph.batch(inputs, config={"max_concurrency": 5})
```

### 21.4.5 事件流：astream_events

`astream_events`提供了最细粒度的事件流——它不仅包含图级别的节点执行事件，还深入到节点内部，捕获LangChain组件（如模型调用、链执行）的每一个子事件：

```python
async def stream_events_demo():
    """事件流模式：捕获图执行过程中的每一个细粒度事件"""
    async for event in graph.astream_events(
        initial_state,
        version="v2"
    ):
        event_kind = event["event"]
        event_name = event.get("name", "")

        if event_kind == "on_chain_start":
            print(f"[开始] {event_name}")
        elif event_kind == "on_chain_end":
            print(f"[完成] {event_name}")
        elif event_kind == "on_chat_model_stream":
            # LLM的流式Token输出
            chunk = event["data"]["chunk"]
            print(chunk.content, end="", flush=True)
        elif event_kind == "on_tool_start":
            print(f"[工具调用] {event_name}")

asyncio.run(stream_events_demo())
```

`astream_events`的事件类型包括：`on_chain_start/end`（链/节点执行开始/结束）、`on_chat_model_start/end/stream`（模型调用开始/结束/流式Token）、`on_tool_start/end`（工具调用开始/结束）、`on_retriever_start/end`（检索器调用开始/结束）等。

**适用场景**：LangSmith级别的可观测性追踪；需要精确到Token级别的流式输出；复杂工作流的细粒度性能分析；自定义事件处理和日志系统。

如图 21-9 所示，CompiledGraph 的调用方式按同步与流式、单路与批量、粗粒度与细粒度划分为五类：invoke 拿最终结果，stream 逐步输出，ainvoke/astream 用于异步上下文，batch 一次性提交多个输入，astream_events 深入节点内部捕获子事件。

```mermaid
flowchart TB
    C["CompiledGraph 调用方式"] --> SY["invoke 同步"]
    C --> ST["stream 流式"]
    C --> AS["ainvoke / astream 异步"]
    C --> BA["batch 批量"]
    C --> EV["astream_events 细粒度事件"]
```

<p align="center"><b>图 21-9 图的执行模式全景</b></p>

选择依据只有两点：是否需要中间过程输出，以及调用上下文是同步还是异步；批量与事件流是在这两点之上的扩展能力。

---

## 21.5 实战：构建一个简单的问答工作流

本节综合运用前四节的全部知识，构建一个完整的问答工作流。

### 21.5.1 需求分析与状态设计

**工作流需求**：用户提出问题，系统检索上下文 -> 生成回答 -> 评估质量 -> 质量达标直接输出/不达标则修正一次。

**图的拓扑结构**：

```
START -> retrieve_context -> generate_answer -> evaluate_answer -> [条件路由]
                                                                     |-- "end_directly" -> END
                                                                     +-- "needs_revision" -> revise_answer -> END
```

```python
from typing import TypedDict, Annotated
import operator

class QnAWorkflowState(TypedDict):
    """
    问答工作流状态定义。

    字段说明：
        question (str): 用户原始问题，覆盖更新
        context (str): 检索到的上下文，覆盖更新
        messages (list): 对话历史，追加更新
        answer (str): 生成的回答，覆盖更新
        quality_passed (bool): 质量评估结果，覆盖更新
    """
    question: str
    context: str
    messages: Annotated[list, operator.add]
    answer: str
    quality_passed: bool
```

### 21.5.2 节点实现

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

def retrieve_context_node(state: QnAWorkflowState) -> dict:
    """检索上下文节点"""
    simulated_context = (
        f"关于'{state['question']}'的相关信息：\n"
        "1. LangGraph是LangChain生态中的工作流编排框架。\n"
        "2. 核心概念包括State、Node、Edge和Graph。\n"
        "3. 支持循环、条件分支和状态持久化。\n"
        "4. 本质上是有限状态机的工程实现。"
    )
    return {
        "context": simulated_context,
        "messages": [SystemMessage(content="已检索到上下文信息。")]
    }

def generate_answer_node(state: QnAWorkflowState) -> dict:
    """生成回答节点"""
    messages = [
        SystemMessage(content="你是一个专业的技术问答助手。基于上下文信息准确回答问题。"),
        HumanMessage(content=f"上下文：\n{state['context']}\n\n问题：{state['question']}")
    ]
    response = llm.invoke(messages)
    return {
        "answer": response.content,
        "messages": [AIMessage(content=f"[生成回答] {response.content[:100]}...")]
    }

def evaluate_answer_node(state: QnAWorkflowState) -> dict:
    """评估回答质量节点"""
    answer = state.get("answer", "")
    is_long_enough = len(answer) > 50
    rejection_phrases = ["无法回答", "信息不足", "没有相关信息"]
    has_rejection = any(p in answer for p in rejection_phrases)
    quality_passed = is_long_enough and not has_rejection
    return {
        "quality_passed": quality_passed,
        "messages": [SystemMessage(content=f"质量评估：{'通过' if quality_passed else '未通过'}")]
    }

def revise_answer_node(state: QnAWorkflowState) -> dict:
    """修正回答节点"""
    messages = [
        SystemMessage(content="之前的回答质量不达标，请基于上下文重新生成更详细的回答。"),
        HumanMessage(content=f"上下文：\n{state['context']}\n\n问题：{state['question']}\n\n旧回答：{state['answer']}")
    ]
    response = llm.invoke(messages)
    return {
        "answer": response.content,
        "messages": [AIMessage(content=f"[修正回答] {response.content[:100]}...")]
    }

def route_by_quality(state: QnAWorkflowState) -> str:
    """质量路由函数"""
    if state.get("quality_passed", False):
        return "end_directly"
    return "needs_revision"
```

### 21.5.3 图的构建与运行

```python
"""
代码21-1：问答工作流完整实现
==============================
环境依赖：langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv（统一清单见 requirements.txt）
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL 环境变量
执行方式：python chapter21_qna_workflow.py
预期输出：针对用户问题，输出经过检索-生成-评估流程后的最终回答
"""

import os
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
import operator

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

# === 第一步：定义状态 ===

class QnAWorkflowState(TypedDict):
    """
    问答工作流状态定义。

    字段说明：
        question (str): 用户原始问题，覆盖更新（只在入口处设置一次）
        context (str): 检索到的上下文，覆盖更新（每次检索替换旧上下文）
        messages (list): 对话历史，追加更新（每个节点追加新消息）
        answer (str): 生成的回答，覆盖更新（每次生成替换上一次）
        quality_passed (bool): 质量评估结果，覆盖更新
    """
    question: str
    context: str
    messages: Annotated[list, operator.add]
    answer: str
    quality_passed: bool

# === 第二步：初始化LLM ===

load_dotenv()
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY")
)

# === 第三步：定义节点函数 ===

def retrieve_context_node(state: QnAWorkflowState) -> dict:
    """检索上下文节点：根据用户问题检索相关信息"""
    question = state["question"]
    simulated_context = (
        f"关于'{question}'的相关信息：\n"
        "1. LangGraph是LangChain生态中的工作流编排框架，基于图结构构建有状态应用。\n"
        "2. 核心概念包括State（状态）、Node（节点）、Edge（边）和Graph（图）。\n"
        "3. 支持循环、条件分支和状态持久化，适合构建复杂Agent工作流。\n"
        "4. 本质上是有限状态机的工程实现，提供精确的流程控制能力。"
    )
    return {
        "context": simulated_context,
        "messages": [SystemMessage(content="已检索到上下文信息。")]
    }

def generate_answer_node(state: QnAWorkflowState) -> dict:
    """生成回答节点：基于上下文生成回答"""
    messages = [
        SystemMessage(content="你是一个专业的技术问答助手。请基于上下文信息准确、简洁地回答问题。"),
        HumanMessage(content=f"上下文信息：\n{state['context']}\n\n用户问题：{state['question']}")
    ]
    response = llm.invoke(messages)
    return {
        "answer": response.content,
        "messages": [AIMessage(content=f"[生成回答] {response.content[:100]}...")]
    }

def evaluate_answer_node(state: QnAWorkflowState) -> dict:
    """评估回答质量节点"""
    answer = state.get("answer", "")
    is_long_enough = len(answer) > 50
    rejection_phrases = ["无法回答", "信息不足", "没有相关信息", "抱歉"]
    has_rejection = any(phrase in answer for phrase in rejection_phrases)
    quality_passed = is_long_enough and not has_rejection
    return {
        "quality_passed": quality_passed,
        "messages": [SystemMessage(content=f"质量评估结果：{'通过' if quality_passed else '未通过'}")]
    }

def revise_answer_node(state: QnAWorkflowState) -> dict:
    """修正回答节点：质量不达标时重新生成"""
    messages = [
        SystemMessage(content="之前的回答质量不达标，请基于上下文重新生成更详细、更准确的回答。"),
        HumanMessage(content=(
            f"上下文：\n{state['context']}\n\n"
            f"问题：{state['question']}\n\n"
            f"旧回答（不达标）：{state['answer']}\n\n"
            "请重新生成。"
        ))
    ]
    response = llm.invoke(messages)
    return {
        "answer": response.content,
        "messages": [AIMessage(content=f"[修正回答] {response.content[:100]}...")]
    }

def route_by_quality(state: QnAWorkflowState) -> Literal["end_directly", "needs_revision"]:
    """质量路由函数：根据评估结果决定下一步"""
    if state.get("quality_passed", False):
        return "end_directly"
    return "needs_revision"

# === 第四步：构建图 ===

def build_qna_graph():
    """构建并编译问答工作流图"""
    builder = StateGraph(QnAWorkflowState)

    # 注册节点
    builder.add_node("retrieve_context", retrieve_context_node)
    builder.add_node("generate_answer", generate_answer_node)
    builder.add_node("evaluate_answer", evaluate_answer_node)
    builder.add_node("revise_answer", revise_answer_node)

    # 连接边
    builder.add_edge(START, "retrieve_context")
    builder.add_edge("retrieve_context", "generate_answer")
    builder.add_edge("generate_answer", "evaluate_answer")

    # 条件路由：根据质量评估结果决定走向
    builder.add_conditional_edges(
        "evaluate_answer",
        route_by_quality,
        {
            "end_directly": END,              # 质量达标，直接结束
            "needs_revision": "revise_answer"  # 质量不达标，进入修正
        }
    )

    # 修正后结束
    builder.add_edge("revise_answer", END)

    return builder.compile()

# === 第五步：运行 ===

if __name__ == "__main__":
    graph = build_qna_graph()

    # 同步执行
    result = graph.invoke({
        "question": "LangGraph的核心概念有哪些？请简要介绍。",
        "context": "",
        "messages": [],
        "answer": "",
        "quality_passed": False
    })

    print("=" * 60)
    print(f"问题：{result['question']}")
    print(f"回答：{result['answer']}")
    print(f"质量通过：{result['quality_passed']}")
    print(f"消息数量：{len(result['messages'])}")
    print("=" * 60)

    # 流式执行（updates模式）
    print("\n--- 流式执行（updates模式）---")
    for node_update in graph.stream(
        {
            "question": "LangGraph与有限状态机有什么关系？",
            "context": "", "messages": [], "answer": "", "quality_passed": False
        },
        stream_mode="updates"
    ):
        for node_name, output in node_update.items():
            print(f"节点 [{node_name}] 执行完毕，更新字段: {list(output.keys())}")
```

### 21.5.4 结果验证与调试

运行上述代码后，预期的执行流程为：

```
START -> retrieve_context -> generate_answer -> evaluate_answer
                                                     |
                                                     +-> quality_passed=True -> END
                                                     |
                                                     +-> quality_passed=False -> revise_answer -> END
```

**调试技巧**：

第一，使用`stream_mode="updates"`观察每个节点的执行情况，确认节点按预期顺序执行。

第二，检查`messages`字段的增长情况，验证Reducer追加模式是否正常工作。

第三，使用`stream_mode="values"`查看每个节点执行后的完整状态快照，确认状态字段的值符合预期。

第四，对于复杂工作流，建议使用LangGraph Studio进行可视化调试（详见第26章）。

### 21.5.5 常见报错与排查

从零构建工作流时，绝大多数报错集中在状态契约、编译流程与调用方式三处。下表按报错现象给出定位思路。

| 报错现象 | 常见原因 | 排查方法 |
|---------|---------|---------|
| `KeyError`：访问 `state["xxx"]` 失败 | 初始状态未提供该字段，或上游节点尚未写入该字段 | 对照 State 定义核对初始输入；确认写入该字段的节点位于当前节点之前 |
| 节点返回的字段被忽略或报字段未知 | 返回字典的键不在 State Schema 中，或字段名拼写不一致 | 逐字段对照 State 定义；返回键必须是已声明字段，不能临时造新键 |
| Pydantic State 抛出 `ValidationError` | 节点返回值类型与字段声明不匹配（如期望 `int` 却返回 `str`） | 查看校验错误定位字段，在节点内做类型转换或调整 Schema 类型 |
| 调用构建器时报"没有 invoke 方法" | 忘记调用 `compile()`，直接对 `StateGraph` 构建器执行 `invoke` | 先 `builder.compile()` 得到 `CompiledGraph`，再调用图对象 |
| 消息历史越跑越短、最后只剩一条 | 累积型字段未标注 Reducer，被后续节点覆盖 | 为 `messages` 等列表字段添加 `Annotated[list, operator.add]` |
| `stream` 循环里拿到的是字典而非最终结果 | 混淆了 `invoke` 与 `stream` 的返回语义 | `invoke` 返回最终状态；`stream` 按 `stream_mode` 逐步产出增量或快照，需要在循环中逐个处理 |

排查顺序建议：先确认图已编译、节点名都已注册；再用 `stream_mode="updates"` 观察每个节点实际写入了哪些字段；最后回到 State 定义核对字段名、类型与 Reducer 标注。`invoke` 与 `stream` 的差别也值得在此强调：`invoke` 阻塞至图执行完毕、一次性返回最终 State；`stream` 返回生成器，逐步产出中间结果，适合展示进度与逐字输出，二者传入的初始状态格式一致。

---

## 21.6 本章小结与避坑指南

### 本章知识回顾

本章完成了以下关键任务：

**StateGraph构建全流程**——掌握了定义State（TypedDict/Pydantic）、注册Node、添加Edge、设置入口/结束、编译运行的完整流程。理解了compile()的图验证规则和CompiledGraph的Runnable接口。

**边的类型体系**——掌握了普通边（无条件转移）、条件边（动态路由）、入口边和结束边的设计方法。理解了路由函数的三原则（完备性、确定性、纯函数性）和Literal类型标注的价值。

**Reducer机制（核心重点）**——深入理解了覆盖更新（默认行为）与追加更新（Annotated + Reducer）的底层原理。掌握了内置Reducer（operator.add等）和四种自定义Reducer（去重、投票、滑动窗口、优先级）的实战用法。理解了Annotated利用PEP 593元数据通道的精妙设计。

**图的执行模式**——掌握了invoke（同步）、stream（四种stream_mode）、ainvoke/astream（异步）、batch（批量）、astream_events（细粒度事件流）的适用场景和输出差异。

**实战工作流**——构建了一个包含检索、生成、评估、条件路由的完整问答工作流（代码21-1），验证了StateGraph的全流程应用。

### 常见误区与避坑指南
| 序号 | 误区 | 正确做法 |
|------|------|----------|
| 1 | 为消息历史字段忘记标注Reducer，导致消息被覆盖丢失 | 所有累积型字段（messages、logs等）必须使用`Annotated[list, operator.add]`标注Reducer |
| 2 | 在路由函数中调用模型或产生副作用 | 路由函数必须是纯函数——只读State、只做判断、不产生副作用 |
| 3 | 路由函数没有覆盖所有可能的返回值，运行时抛出KeyError | 路由函数必须提供默认分支兜底，确保所有状态值都有对应的路由目标 |
| 4 | 自定义Reducer未处理None值，首次执行时抛出TypeError | 所有Reducer函数的第一个判断必须是`if old_value is None: return new_value` |
| 5 | 将所有字段都标注为追加模式，包括本应覆盖的字段 | 只有累积型字段需要Reducer；标量字段（answer、score等）通常应使用覆盖模式 |
| 6 | 节点函数返回完整State而非部分更新 | 节点只需返回自己负责的字段更新，返回冗余字段虽不报错但降低可读性 |
| 7 | 忘记调用compile()就直接invoke | `StateGraph`是构建器，必须调用`compile()`获得`CompiledGraph`后才能执行 |
| 8 | 在Pydantic State中使用`Annotated`但忘记添加`Field`默认值 | Pydantic方式下，非Optional字段必须提供默认值或default_factory，否则实例化时抛出ValidationError |
| 9 | 使用stream_mode="messages"但不理解输出格式 | "messages"模式输出元组`(message_chunk, metadata)`，需要解包处理 |
| 10 | 图中的循环路径没有设计终止条件，导致无限循环 | 所有循环路径必须包含明确的终止条件（如iteration_count检查），并用recursion_limit做安全兜底 |

### 关键概念速查表
| 概念 | 核心要点 | 深入章节 |
|------|---------|---------|
| StateGraph | 工作流构建入口，定义State类型后逐步添加Node和Edge | 21.1 |
| TypedDict State | 轻量级状态定义，推荐首选，与Python字典天然兼容 | 21.1.1 |
| Pydantic State | 带运行时验证的状态定义，适用于复杂数据校验场景 | 21.1.1 |
| Annotated + Reducer | 声明式状态合并策略，利用PEP 593元数据通道 | 21.3.2 |
| operator.add | 最常用的内置Reducer，列表拼接/数值累加 | 21.3.3 |
| 自定义Reducer | 任意`(old, new) -> merged`签名的纯函数 | 21.3.4 |
| Reducer工厂模式 | 通过闭包捕获参数生成定制化Reducer | 21.3.4 |
| add_edge | 无条件转移，固定执行顺序 | 21.2.1 |
| add_conditional_edges | 动态路由，基于状态值决定下一节点 | 21.2.2 |
| 路由函数三原则 | 完备性、确定性、纯函数性 | 21.2.2 |
| Literal类型标注 | 路由函数返回值的类型安全与文档化 | 21.2.2 |
| START / END | 虚拟入口/终止节点，显式标记图边界 | 21.1.4 |
| compile() | 图验证 + 生成CompiledGraph（Runnable） | 21.1.5 |
| invoke | 同步执行，返回最终状态 | 21.4.1 |
| stream | 流式执行，四种stream_mode | 21.4.2 |
| ainvoke / astream | 异步执行，适用于IO密集型场景 | 21.4.3 |
| batch | 批量并行执行多个输入 | 21.4.4 |
| astream_events | 细粒度事件流，深入节点内部 | 21.4.5 |
| stream_mode | values/updates/messages/custom四种输出粒度 | 21.4.2 |
| CompiledGraph | 编译后的图，实现Runnable接口 | 21.1.5 |
| 部分更新 | 节点只返回需要更新的字段，其余字段保持不变 | 21.1.2 |
| Checkpointer | 状态持久化，支持时间旅行调试 | 第22章 |
| Human-in-the-Loop | 人工审批中断，interrupt_before/after | 第22章 |
| 子图（Subgraph） | 将CompiledGraph注册为节点，实现工作流嵌套 | 第22章 |
