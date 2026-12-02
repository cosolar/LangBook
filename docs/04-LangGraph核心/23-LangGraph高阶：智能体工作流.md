# 第23章 LangGraph高阶：智能体工作流

> **章节概述**：本章是第四篇"LangGraph核心"的高阶部分，系统讲解如何使用LangGraph构建生产级智能体（Agent）和多智能体（Multi-Agent）系统。在第16-18章中，我们已经掌握了Agent的决策循环原理和LangChain的Agent开发范式；在第21-22章中，我们已经掌握了LangGraph的图结构、状态管理和高级工作流模式。本章将这两条知识线深度融合，揭示LangGraph作为Agent编排引擎的真正威力——从单Agent的精细化控制，到多Agent的协作系统设计，再到复杂工作流的高级编排模式。读完本章，读者将具备独立设计和实现企业级多智能体系统的完整能力。
>
> **前置知识**：第16-18章Agent基础与进阶（掌握ReAct框架、AgentExecutor、工具调用机制）、第21-22章LangGraph基础与进阶（掌握StateGraph构建、条件边、检查点机制）
>
> **版本要求**：本章所有代码基于 LangGraph 1.x、LangChain 1.x、Python 3.13+（推荐 3.13 或 3.14；LangChain 1.x / LangGraph 1.x 自身最低要求为 Python 3.11，本书统一在 3.13 上验证；各包版本口径见 0.5 节版本说明）；模型名统一从环境变量 `OPENAI_MODEL` 读取，配置见 0.5 节
>
> **学习目标**：
> - 深入理解LangGraph Agent与LangChain AgentExecutor的本质区别，掌握从链式Agent到图式Agent的演进逻辑
> - 理解 `create_agent` 与手写 `StateGraph` 是同一抽象的不同粒度，掌握Agent决策循环图的底层结构
> - 掌握 `create_agent` 标准入口、中间件扩展、结构化输出与多轮会话的线程管理
> - 掌握 `interrupt` 人工审批闭环：中断触发、检查点落盘、人工决策、恢复执行的完整写法
> - 熟练实现五种经典Agent模式：ReAct、Reflection、Plan-and-Execute、Iterative Research、Reflexion
> - 深入掌握四种多智能体架构模式（Supervisor、Swarm、Hierarchical、Custom），能够根据业务场景设计合适的协作拓扑
> - 掌握高级工作流编排技术：DAG自动调度、动态图结构、条件子图、长时运行工作流与模板复用

---

## 23.1 用LangGraph构建Agent

在第16章中，我们从ReAct框架出发，深入理解了Agent的"感知-决策-行动-观察"决策循环。在第17章中，我们进一步掌握了Agent的高级工具使用策略和推理增强技巧。然而，这些章节中Agent的运行载体始终是LangChain的**AgentExecutor（智能体执行器）**——一个封装了决策循环的"黑盒"运行器。

AgentExecutor在入门阶段足够好用，但随着应用复杂度增长，它的"黑盒"特性逐渐成为瓶颈：决策循环不可定制、中间状态不可观察、错误恢复不可控制。这正是LangGraph介入的起点——**将Agent的决策循环从黑盒变为白盒，从隐式变为显式，从不可控变为完全可控。**

### 23.1.1 LangGraph Agent vs LangChain Agent：从AgentExecutor到Graph的演进逻辑

要理解LangGraph Agent的价值，首先需要深刻理解它与LangChain AgentExecutor的本质区别。这不是简单的"新API替代旧API"，而是Agent编排范式的根本性升级。

**AgentExecutor的运行模型**

AgentExecutor本质上是一个**while循环包装器**。它的核心逻辑可以用以下伪代码精确描述：

```python
# AgentExecutor的核心逻辑（伪代码，展示其内部运行机制）
def agent_executor_run(question, tools, llm):
    """AgentExecutor的简化运行逻辑"""
    intermediate_steps = []  # 中间步骤列表
    
    while True:
        # 1. 将问题和所有中间步骤传给Agent（模型）
        action = agent.plan(question, intermediate_steps)
        
        # 2. 判断Agent的决策
        if isinstance(action, AgentFinish):
            return action.return_values  # Agent决定结束，返回最终答案
        
        # 3. 执行Agent选择的工具
        observation = tools[action.tool].run(action.tool_input)
        
        # 4. 将工具结果追加到中间步骤
        intermediate_steps.append((action, observation))
        
        # 5. 循环回到步骤1
```

这个while循环封装了完整的决策逻辑，开发者无法干预循环内部的任何环节——无法在特定节点插入人工审批，无法自定义工具调用的前置检查，无法在循环中途修改状态，无法实现条件性的工具过滤。

**LangGraph Agent的运行模型**

LangGraph将Agent的决策循环显式表达为一个**有向图**，其中每个节点代表决策循环中的一个阶段，每条边代表阶段之间的转移规则：模型节点（model）产出推理结果，条件边判断是否存在工具调用，有工具调用则进入工具节点（tools），执行完毕后回到模型节点继续推理；无工具调用则走向 END。

```mermaid
flowchart LR
    ST["START"] --> M["model 模型节点"]
    M --> C{"是否存在工具调用"}
    C -->|"有工具调用"| T["tools 工具节点"]
    T --> M
    C -->|"无工具调用"| E["END"]
```

<p align="center"><b>图 23-1 Agent 决策循环在 LangGraph 中的最小图结构</b></p>

这个图结构看似与AgentExecutor的while循环等价，但实际能力远超后者。区别在于：

**第一，节点级可定制性。** 图中的每个节点都是一个独立的 Python 函数，开发者可以完全控制每个节点的输入、输出和行为逻辑。可以在 `model` 节点中注入自定义的提示词预处理，可以在 `tools` 节点中添加执行前的权限检查，可以新增任意中间节点。

**第二，边级可定制性。** 节点之间的转移规则由条件边（Conditional Edge）控制，开发者可以自定义任意复杂的路由逻辑——不只是"继续/结束"的二选一，还可以根据工具类型、执行结果、迭代次数等多维度条件进行精细路由。

**第三，状态级可定制性。** 图的状态（State）是显式定义的TypedDict，开发者可以精确控制哪些数据在节点间共享、哪些数据需要累积、哪些数据需要覆盖。这比AgentExecutor的扁平intermediate_steps列表强大得多。

**第四，可观测性。** 图的每一次节点执行、每一条边的路由决策、每一次状态更新都是可追踪的。结合LangSmith（参见第14章），可以精确定位Agent在哪个节点出了问题、在哪条边上做出了错误的路由决策。

如图 23-2 所示，AgentExecutor 把决策循环封装在不可观测的 while 循环内部；LangGraph 则把模型、工具、路由拆成图上的显式节点与边，每个环节都可定制、可追踪。

```mermaid
flowchart TB
    subgraph LX["AgentExecutor：隐式 while 循环"]
        X1["输入"] --> X2["黑盒执行器内部循环"]
        X2 --> X3["最终输出"]
    end
    subgraph LG["LangGraph：显式有向图"]
        G1["START"] --> G2["model 节点"]
        G2 --> G3["条件边路由"]
        G3 --> G4["tools 节点"]
        G4 --> G2
        G3 --> G5["END"]
    end
    LX --> LG
```

<p align="center"><b>图 23-2 AgentExecutor 黑盒循环与 LangGraph 白盒图对比</b></p>

**系统对比分析**

| 对比维度 | LangChain AgentExecutor | LangGraph Agent |
|---------|------------------------|-----------------|
| 决策循环实现 | 隐式while循环，不可干预 | 显式有向图，每个节点可定制 |
| 状态管理 | 扁平的intermediate_steps列表 | 结构化State，支持Reducer策略 |
| 流程控制 | 仅"继续/结束"二选一 | 任意条件分支，支持多路由目标 |
| 人工干预 | 不支持原生机制 | 支持interrupt_before/interrupt_after |
| 错误恢复 | 全局异常处理 | 节点级错误处理，支持重试和降级 |
| 并行工具调用 | 不支持 | 支持并行节点执行 |
| 持久化 | 不支持原生机制 | Checkpointer原生支持 |
| 流式输出 | 仅支持token流 | 支持节点级事件流和token流 |
| 可视化调试 | 不支持 | LangGraph Studio可视化 |
| 多Agent协作 | 不支持 | 原生支持子图和多Agent拓扑 |
| 生产就绪度 | 低（已标记为Legacy） | 高（官方推荐的Agent开发方式） |

这张对比表清晰地展示了为什么LangGraph是Agent开发的未来方向。从第16章的AgentExecutor到本章的LangGraph Agent，不是简单的工具升级，而是**从"委托式黑盒"到"编程式白盒"的范式转换**。

### 23.1.2 Agent 与 Graph：`create_agent` 就是一张编译好的 LangGraph 图

很多初学者把 `create_agent` 当成与第16章 AgentExecutor 同类的"黑盒执行器"，这是误解。**`create_agent` 返回的对象本质上就是一张编译好的 LangGraph 图（CompiledGraph）**：内部先把工具绑定到模型，再构建一张 `StateGraph`，注册 `model` 节点（调用模型推理）与 `tools` 节点（执行工具调用），用一条条件边连接两者，最后 `compile()` 产出可运行的图。

因此，"用工厂函数一行创建 Agent"与"手写 StateGraph 编排决策循环"是**同一抽象的两种粒度**：前者把标准 ReAct 循环封装成默认骨架，后者允许在骨架上增节点、加边、改路由。两者编译产物同构，都能被 `invoke` / `stream` 调用，都受 Checkpointer 与中断机制约束。

**手写 StateGraph 的 Agent 循环（完整示例）**

下面用原生 `StateGraph` 复现标准 ReAct 循环，作为对照基准。状态以 `messages` 为核心，使用 `add_messages` 追加归并消息：

```python
"""
手写 StateGraph 复现 Agent 决策循环（与 create_agent 同构）
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

# ── 状态定义：messages 使用 add_messages 追加 Reducer ──
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def calculator(expression: str) -> str:
    """计算数学表达式。参数 expression 为合法的 Python 数学表达式。"""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {str(e)}"

tools = [calculator]
tool_map = {t.name: t for t in tools}
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
llm_with_tools = llm.bind_tools(tools)

# ── model 节点：调用模型推理，产出 AIMessage ──
def model_node(state: AgentState) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# ── tools 节点：遍历本轮全部 tool_calls，逐个执行并回填 ToolMessage ──
def tools_node(state: AgentState) -> dict:
    last_message: AIMessage = state["messages"][-1]
    results: list[ToolMessage] = []
    for call in last_message.tool_calls:
        tool = tool_map[call["name"]]
        observation = tool.invoke(call["args"])
        results.append(ToolMessage(
            content=str(observation), tool_call_id=call["id"]
        ))
    return {"messages": results}

# ── 条件边：有工具调用进 tools 节点，否则结束 ──
def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

builder = StateGraph(AgentState)
builder.add_node("model", model_node)
builder.add_node("tools", tools_node)
builder.add_edge(START, "model")
builder.add_conditional_edges("model", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "model")

handwritten_graph = builder.compile()
```

**同一轮多个 tool_calls 的并行执行与结果归并**：模型在一轮推理中可以同时返回多个 `tool_calls`（例如同时查询订单、物流与库存）。`tools` 节点遍历全部调用并执行；在 Pregel 超步调度下，彼此独立的工具调用可以并发执行，结果以多条 `ToolMessage` 形式经 `add_messages` Reducer 追加到消息列表，模型在下一轮统一读取。归并顺序由消息追加策略保证，不依赖工具返回的先后。

**两种写法对照**：同一件事，工厂写法把上面的状态、节点、条件边收拢到默认骨架里；手写写法保留全部扩展空间。

```python
# 写法一：工厂函数（标准循环，默认骨架）
from langchain.agents import create_agent

agent = create_agent(model=llm, tools=tools, system_prompt="你是计算助手。")

# 写法二：手写 StateGraph（同一抽象，可自由增删节点与边）
# handwritten_graph = builder.compile()  # 见上方完整示例
```

如图 23-3 所示，两条路径最终都落到 `model` 节点与 `tools` 节点组成的回环上；需要固定标准循环时用工厂写法，需要插入审查、反思、日志等自定义环节时手写图。

```mermaid
flowchart LR
    subgraph F["工厂写法 create_agent"]
        F1["模型 + 工具 + 提示词"] --> F2["内部构建 StateGraph"]
    end
    subgraph H["手写 StateGraph"]
        H1["AgentState 定义"] --> H2["model 节点 + tools 节点"]
        H2 --> H3["条件边与回环"]
    end
    F2 --> C["编译产物 CompiledGraph"]
    H3 --> C
```

<p align="center"><b>图 23-3 手写 StateGraph 与 create_agent 的同构对照</b></p>

### 23.1.3 `create_agent` 标准入口：参数、中间件与结构化输出

历史上 LangGraph 提供 `langgraph.prebuilt.create_react_agent`；**`create_react_agent` 自 LangGraph v1 起已弃用**，v1 的唯一 Agent 入口是 `langchain.agents.create_agent`。本章代码统一采用后者。

**函数签名详解**

```python
from langchain.agents import create_agent

agent = create_agent(
    model,                  # 聊天模型实例或模型字符串（必需）
    tools,                  # 工具列表（必需）
    *,
    system_prompt=None,     # 系统提示词（旧版参数名 prompt / state_modifier）
    middleware=None,        # 中间件列表：before_model / after_model 等钩子
    response_format=None,   # 结构化输出：Pydantic 模型，结果取 result["structured_response"]
    checkpointer=None,      # 检查点器：按 thread_id 持久化会话与中断状态
    store=None,             # 长期记忆存储（跨 thread 的键值/向量存储）
    context_schema=None,    # 运行时上下文 Schema
)
```

**核心参数深度解析**

**model 参数**：传入的聊天模型实例决定了 Agent 的"大脑"。模型必须支持工具调用（Tool Calling / Function Calling），主流 ChatModel 实现（ChatOpenAI、ChatAnthropic、ChatGoogleGenerativeAI 等）均支持这一特性。

**tools 参数**：工具列表定义了 Agent 的"行动能力"。工具可以是 `@tool` 装饰的函数、`BaseTool` 子类，甚至是一个 Runnable。`create_agent` 内部自动将工具绑定到模型上（调用 `model.bind_tools(tools)`），使模型能够生成符合工具参数 Schema 的调用请求。

**system_prompt 参数**：替代旧版的 `prompt` / `state_modifier`，用于在每次模型调用前注入角色定义与行为规范。直接传字符串即可；需要按状态动态注入上下文时，可在中间件的 `before_model` 钩子里修改消息列表。

**middleware 参数**：替代旧版的 `pre_model_hook` / `post_model_hook`。中间件是 v1 的核心扩展机制，把过去散落在提示词拼接里的横切逻辑收拢为可复用组件：`before_model` 在模型调用前执行（可修改消息、过滤工具、调整模型参数），`after_model` 在模型调用后执行（校验输出格式、补充约束）。框架内置的审批、脱敏、摘要压缩等能力都以中间件形式提供：

```python
import os
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

# 上下文达到 6000 Token 时触发压缩，保留最近 20 条消息原文
summarizer = SummarizationMiddleware(
    model=llm,
    trigger=("tokens", 6000),
    keep=("messages", 20),
)

agent = create_agent(
    model=llm,
    tools=tools,  # 工具列表为前文已定义
    system_prompt="你是客服助手，结合对话历史简洁准确地回答。",
    middleware=[summarizer],
)
```

**response_format 参数**：声明期望的输出结构（Pydantic 模型），运行时在 Agent 收尾阶段把模型回答约束到该结构；调用后从结果的 `structured_response` 字段取值：

```python
from pydantic import BaseModel, Field

class OrderSummary(BaseModel):
    """订单查询结果的结构化摘要"""
    order_id: str = Field(description="订单编号")
    status: str = Field(description="订单状态")
    summary: str = Field(description="一句话摘要")

agent = create_agent(
    model=llm,
    tools=[query_order],
    system_prompt="根据订单查询结果给出结构化摘要。",
    response_format=OrderSummary,
)

result = agent.invoke({"messages": [("human", "帮我查一下订单 A1001")]})
# 结构化结果从 structured_response 字段取出（Pydantic 实例）
summary: OrderSummary = result["structured_response"]
print(summary.status)
```

**checkpointer 与 store**：`checkpointer` 承载短期记忆与中断恢复，按 `thread_id` 保存会话状态；`store` 承载跨 thread 的长期记忆。两者的线程管理见 23.1.4 节。

**底层实现拆解**

`create_agent` 看似一次 API 调用，其底层实际构建了一个精心设计的 `StateGraph`。理解其底层实现，是掌握自定义 Agent 图的关键前置知识。下面是简化版的内部逻辑拆解：

```python
# create_agent 的底层实现逻辑（简化版，展示核心架构）
def create_agent_impl(model, tools, system_prompt=None, **kwargs):
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages

    # 第一步：定义 Agent 状态
    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]  # 消息列表，使用追加 Reducer

    # 第二步：绑定工具到模型
    model_with_tools = model.bind_tools(tools)

    # 第三步：定义 model 节点（决策节点）
    def model_node(state: AgentState) -> dict:
        # model 节点：注入系统提示词后调用模型推理
        messages = state["messages"]
        if system_prompt:
            messages = prepend_system_message(system_prompt, messages)
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}

    # 第四步：定义 tools 节点（执行节点）
    def tools_node(state: AgentState) -> dict:
        # tools 节点：执行模型请求的全部工具调用
        tool_calls = state["messages"][-1].tool_calls
        results = []
        for call in tool_calls:
            tool = tool_map[call["name"]]
            result = tool.invoke(call["args"])
            results.append(
                ToolMessage(content=str(result), tool_call_id=call["id"])
            )
        return {"messages": results}

    # 第五步：定义路由函数
    def should_continue(state: AgentState) -> str:
        # 判断 Agent 是否应该继续循环
        last_message = state["messages"][-1]
        if last_message.tool_calls:
            return "tools"    # 有工具调用请求，路由到工具节点
        return END            # 无工具调用，结束循环

    # 第六步：构建图并编译
    builder = StateGraph(AgentState)
    builder.add_node("model", model_node)
    builder.add_node("tools", tools_node)

    builder.add_edge(START, "model")
    builder.add_conditional_edges(
        "model", should_continue, {"tools": "tools", END: END}
    )
    builder.add_edge("tools", "model")  # 工具执行完毕，回到 model 继续推理

    return builder.compile(**kwargs)
```

这段拆解代码揭示了 `create_agent` 的核心架构：**两个节点（model + tools）+ 一条条件边（should_continue）+ 一个循环（tools → model）**。这就是 ReAct 决策循环在 LangGraph 中的最小化实现。理解了这一架构，后续的自定义 Agent 图就变成了在这个基础上"增节点、加边、改路由"的过程。

如图 23-4 所示，标准循环由 `model` 节点与 `tools` 节点经条件边连成回环；任何自定义扩展（安全审查、反思、日志）都挂在这条主链路上。

```mermaid
flowchart LR
    ST["START"] --> M["model 节点"]
    M --> C{"是否存在工具调用"}
    C -->|"有"| T["tools 节点"]
    T --> M
    C -->|"无"| E["END"]
```

<p align="center"><b>图 23-4 `create_agent` 底层图结构拆解</b></p>

**快速上手示例**

```python
"""
示例：使用 create_agent 快速创建搜索助手
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、
          langchain-community>=0.4,<0.5、tavily-python（统一清单见 requirements.txt）
运行前置：已按 0.5 节配置 OPENAI_API_KEY、OPENAI_MODEL 与 TAVILY_API_KEY
Python 口径：本书统一在 3.13 上验证（LangChain 1.x / LangGraph 1.x 自身最低要求为 Python 3.11）
"""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

# 定义工具
search_tool = TavilySearchResults(max_results=3)

# 创建模型：模型名从环境变量 OPENAI_MODEL 读取，配置见 0.5 节
model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

# 一行创建 ReAct Agent
agent = create_agent(
    model=model,
    tools=[search_tool],
    system_prompt="你是一位专业的信息检索助手。请搜索最相关的信息后再回答。"
)

# 调用 Agent
result = agent.invoke({
    "messages": [("human", "介绍一下量子计算的最新进展")]
})

# 输出结果
for msg in result["messages"]:
    print(f"[{msg.__class__.__name__}] {msg.content[:100]}...")
```

### 23.1.4 多轮会话与 Checkpointer 的线程管理

短期记忆的实现方式是 **Checkpointer + `thread_id`**：同一个 `thread_id` 的多次 `invoke` 共享消息历史，不同 `thread_id` 之间互相隔离。Checkpointer 在每个节点执行完毕后保存一次状态快照，会话中断或进程重启后可按线程恢复。

```python
"""
多轮会话与线程管理示例
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

# model、tools 为前文已定义的模型实例与工具列表
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="你是客服助手，结合对话历史简洁准确地回答。",
    checkpointer=InMemorySaver(),  # 开发测试用；生产环境换 Postgres / Redis Saver
)

# 同一 thread_id 即同一段会话记忆
config = {"configurable": {"thread_id": "user-123-session-1"}}
agent.invoke(
    {"messages": [("human", "我的订单 A1001 到哪了？")]},
    config=config,
)

# 第二轮：带上同一 config，Agent 自动读取该线程的历史消息
agent.invoke(
    {"messages": [("human", "那大概什么时候能送到？")]},
    config=config,
)
```

线程管理的三个要点：

- **`thread_id` 是会话隔离的唯一键**：更换线程即开启全新会话，历史消息互不干扰。
- **Checkpointer 的选型**：`InMemorySaver` 仅用于开发与测试，进程退出后状态丢失；生产环境应使用持久化 Checkpointer（如 Postgres / Redis Saver）。
- **长期记忆与短期记忆分离**：按线程保存的对话历史属于短期记忆；跨线程积累的用户偏好、事实与经验属于长期记忆，由 `Store` 承载。

### 23.1.5 `interrupt` 人工审批闭环

企业场景中，Agent 的部分动作（发送邮件、修改数据、执行不可逆操作）需要人工审批后才能继续。完整闭环包含四个环节：**中断触发 → 检查点落盘 → 人工决策（approve / edit / reject）→ 恢复执行**。这条链路必须配置 Checkpointer：`interrupt()` 被调用时，引擎把当前节点、状态与中断载荷写入检查点；没有 Checkpointer，暂停状态无处保存，也就无法恢复。

下面给出一个完整可运行的审批闭环示例：模型先生成待审批方案，审批节点通过 `interrupt()` 暂停；人工做出决策后，用 `Command(resume=...)` 在同一线程恢复执行。

```python
"""
示例：interrupt 人工审批闭环——中断、检查点落盘、人工决策、恢复执行
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
from typing import TypedDict, Annotated
import operator
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

class ApprovalState(TypedDict):
    messages: Annotated[list, operator.add]  # 消息历史
    approval: str                            # 人工决策结果
    comments: str                            # 人工批注

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def draft_node(state: ApprovalState) -> dict:
    """模型节点：生成需要审批的动作方案"""
    response = model.invoke(state["messages"])
    return {"messages": [response]}

def approval_node(state: ApprovalState) -> dict:
    """审批节点：interrupt 暂停，等待人工决策"""
    decision = interrupt({
        "proposal": state["messages"][-1].content,
        "options": ["approve", "edit", "reject"],
    })
    # 恢复后，decision 为人工回传的字典
    return {
        "approval": decision.get("action", "reject"),
        "comments": decision.get("comments", ""),
    }

def execute_node(state: ApprovalState) -> dict:
    """执行节点：仅在审批通过后执行"""
    return {"messages": [AIMessage(content="已按审批通过的方案执行。")]}

def approval_router(state: ApprovalState) -> str:
    """审批路由：通过则执行，附修改意见则回到拟稿，拒绝则结束"""
    if state["approval"] == "approve":
        return "execute"
    if state["approval"] == "edit":
        return "draft"
    return END

builder = StateGraph(ApprovalState)
builder.add_node("draft", draft_node)
builder.add_node("approval", approval_node)
builder.add_node("execute", execute_node)
builder.add_edge(START, "draft")
builder.add_edge("draft", "approval")
builder.add_conditional_edges(
    "approval", approval_router,
    {"execute": "execute", "draft": "draft", END: END}
)
builder.add_edge("execute", END)

# 必须配置 Checkpointer：中断时状态落盘，恢复时按 thread_id 取回
approval_graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "approval-001"}}

# 第一次运行：执行到 approval 节点的 interrupt 处暂停
snapshot = approval_graph.invoke(
    {"messages": [HumanMessage(content="帮我给客户发送一份正式报价单")]},
    config=config,
)
# 此时可从 snapshot 读取待审批的方案

# 人工决策一：approve —— 批准原方案继续执行
result = approval_graph.invoke(
    Command(resume={"action": "approve"}), config=config
)

# 人工决策二（另一线程示例）：edit —— 附修改意见后回到流程
# result = approval_graph.invoke(
#     Command(resume={"action": "edit", "comments": "报价下调 5%，重新拟稿"}),
#     config=config,
# )

# 人工决策三：reject —— 拒绝该方案，流程结束
# result = approval_graph.invoke(
#     Command(resume={"action": "reject", "comments": "不符合定价策略"}),
#     config=config,
# )
```

如图 23-5 所示，审批闭环遵循同一条状态迁移链路：运行中调用 `interrupt` 后进入等待状态，检查点完成持久化；人工给出 approve / edit / reject 决策后，`Command(resume=...)` 携决策数据恢复，流程回到运行状态继续后续节点。

```mermaid
stateDiagram-v2
    [*] --> Running
    state "节点运行中" as Running
    state "interrupt 暂停并保存检查点" as Waiting
    state "人工决策 approve/edit/reject" as Human
    state "Command 恢复执行" as Resumed
    Running --> Waiting: 调用 interrupt
    Waiting --> Human: 状态持久化到检查点
    Human --> Resumed: resume 传入决策
    Resumed --> Running: 继续后续节点
    Running --> [*]
```

<p align="center"><b>图 23-5 interrupt 人工审批的状态迁移</b></p>

在 `create_agent` 中，等价的审批能力由 `HumanInTheLoopMiddleware` 挂载到敏感工具上实现：中间件在指定工具执行前触发图中断，人工审批通过、修改或拒绝后再恢复；其底层同样依赖 Checkpointer 保存中断状态。

### 23.1.6 自定义 Agent 图：完全控制决策循环

`create_agent` 提供了开箱即用的便利性，但其图结构是固定的——只有 `model` 和 `tools` 两个节点。当我们需要更精细的控制时——比如在工具调用前添加安全审查、在推理过程中注入反思机制、在循环中添加最大迭代次数限制——就需要**手动构建 Agent 图**。

**设计模式：增强型 Agent 决策循环**

以下展示一个增强型Agent图的设计模式，在标准ReAct循环的基础上增加了三个关键能力：**最大迭代限制**、**工具调用前安全审查**、**执行日志记录**。

```python
"""
示例：手动构建增强型 Agent 决策循环图
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
import operator
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage
)
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ── 第一步：定义增强型Agent状态 ──
class EnhancedAgentState(TypedDict):
    messages: Annotated[list, operator.add]  # 消息历史
    iteration_count: int                     # 当前迭代次数
    max_iterations: int                      # 最大迭代次数
    tool_call_log: Annotated[list, operator.add]  # 工具调用日志

# ── 第二步：定义工具和模型 ──
@tool
def calculator(expression: str) -> str:
    """计算数学表达式。参数expression为合法的Python数学表达式。"""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {str(e)}"

@tool
def get_current_time() -> str:
    """获取当前日期和时间。"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

tools = [calculator, get_current_time]
tool_map = {t.name: t for t in tools}

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
model_with_tools = model.bind_tools(tools)

# ── 第三步：定义增强型节点 ──
def enhanced_agent_node(state: EnhancedAgentState) -> dict:
    """增强型Agent节点：注入System Prompt和迭代感知"""
    system_msg = SystemMessage(content=(
        "你是一个精确的计算助手。你可以使用计算器工具和获取时间工具。"
        "请在每次回复中说明你的思考过程。"
        f"当前是第{state.get('iteration_count', 0)}轮推理，"
        f"最多允许{state.get('max_iterations', 10)}轮。"
    ))
    messages = [system_msg] + state["messages"]
    response = model_with_tools.invoke(messages)
    return {
        "messages": [response],
        "iteration_count": state.get("iteration_count", 0) + 1
    }

def safety_check_node(state: EnhancedAgentState) -> dict:
    """安全审查节点：在工具执行前检查调用是否安全"""
    last_message = state["messages"][-1]
    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return {}
    
    for call in last_message.tool_calls:
        if call["name"] not in tool_map:
            return {"messages": [ToolMessage(
                content="错误：请求调用了未注册的工具。",
                tool_call_id=call["id"]
            )]}
    
    log_entries = [
        f"调用工具: {c['name']}, 参数: {c['args']}"
        for c in last_message.tool_calls
    ]
    return {"tool_call_log": log_entries}

def enhanced_tool_node(state: EnhancedAgentState) -> dict:
    """增强型工具节点：执行工具调用并处理异常"""
    target_msg = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            target_msg = msg
            break
    
    results = []
    for call in target_msg.tool_calls:
        if call["name"] in tool_map:
            try:
                result = tool_map[call["name"]].invoke(call["args"])
                results.append(
                    ToolMessage(content=str(result), tool_call_id=call["id"])
                )
            except Exception as e:
                results.append(ToolMessage(
                    content=f"工具执行异常: {str(e)}",
                    tool_call_id=call["id"]
                ))
    return {"messages": results}

# ── 第四步：定义增强型路由 ──
def enhanced_should_continue(
    state: EnhancedAgentState
) -> Literal["safety_check", "end"]:
    """增强型路由：检查工具调用 + 迭代次数限制"""
    if state.get("iteration_count", 0) >= state.get("max_iterations", 10):
        return "end"
    
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "safety_check"
    return "end"

# ── 第五步：构建增强型图 ──
builder = StateGraph(EnhancedAgentState)
builder.add_node("model", enhanced_agent_node)
builder.add_node("safety_check", safety_check_node)
builder.add_node("tools", enhanced_tool_node)

builder.add_edge(START, "model")
builder.add_conditional_edges("model", enhanced_should_continue, {
    "safety_check": "safety_check",
    "end": END
})
builder.add_edge("safety_check", "tools")
builder.add_edge("tools", "model")

enhanced_agent_graph = builder.compile()

# ── 第六步：运行增强型Agent ──
result = enhanced_agent_graph.invoke({
    "messages": [HumanMessage(
        content="计算 (123 + 456) * 789 的结果，并告诉我现在几点了"
    )],
    "iteration_count": 0,
    "max_iterations": 10,
    "tool_call_log": []
})

print("=== 最终回答 ===")
print(result["messages"][-1].content)
print(f"\n=== 执行统计 ===")
print(f"总迭代次数: {result['iteration_count']}")
print(f"工具调用日志: {result['tool_call_log']}")
```

这个增强型 Agent 图展示了手动构建 Agent 图的三个核心设计模式：

**模式一：多节点流水线。** 将 Agent 的决策循环拆分为多个独立节点（model → safety_check → tools），每个节点职责单一，便于测试和维护。

**模式二：状态感知的路由。** 路由函数不仅检查模型是否请求了工具调用，还检查迭代次数等业务约束，实现更精细的流程控制。

**模式三：执行日志追踪。** 通过 `tool_call_log` 状态字段，记录所有工具调用的详细信息，为调试和审计提供数据支撑。

如图 23-6 所示，增强型循环在标准 model/tools 回环之间插入了安全审查节点，并由状态感知的路由统一决定走向审查、工具还是结束。

```mermaid
flowchart LR
    ST["START"] --> M["model 节点"]
    M --> C{"工具调用与迭代检查"}
    C -->|"有调用且未超限"| SC["safety_check 审查"]
    C -->|"无调用或已超限"| E["END"]
    SC --> T["tools 工具节点"]
    T --> M
```

<p align="center"><b>图 23-6 增强型 Agent 决策循环拓扑</b></p>

---

## 23.2 经典Agent模式实现

掌握了LangGraph Agent的构建基础后，本节系统实现五种经典的Agent模式。每种模式都代表了一种特定的问题解决策略，适用于不同类型的任务场景。这些模式不仅是工程实践的结晶，也体现了人工智能领域"元认知"（Metacognition）思想在工程中的落地。

### 23.2.1 ReAct Agent：推理-行动循环

ReAct Agent是最基础也最通用的Agent模式，其核心是**推理（Reasoning）与行动（Acting）的交替执行**。第16章已经从理论层面深入讲解了ReAct框架，本节聚焦于LangGraph中的完整实现和LangSmith追踪分析。

在第23.1.3节中，我们已经通过 `create_agent` 快速创建了一个 ReAct Agent。现在，让我们深入理解其运行过程，并通过 LangSmith 追踪分析来观察 Agent 的决策链路。

**LangSmith追踪分析**

配置好LangSmith环境变量后（参见第14章的详细配置指南），每一次Agent执行都会在LangSmith中生成完整的追踪链路：

```python
# LangSmith追踪配置（在运行Agent前确保以下环境变量已设置）
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "react-agent-ch23"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
```

在LangSmith的追踪界面中，一次ReAct Agent的运行会呈现为以下层级结构：

```
LangSmith 追踪链路示例（节点名对应图中的 model / tools）：

[Run] react-agent
+-- [Span] model 节点（第1轮）
|   +-- [Span] ChatOpenAI.invoke
|   |   +-- Input: [SystemMessage, HumanMessage]
|   |   +-- Output: AIMessage(tool_calls=[search])
|   +-- Latency: 1.2s, Tokens: 350
+-- [Span] tools 节点
|   +-- [Span] tavily_search.invoke
|   |   +-- Input: {"query": "量子计算最新进展"}
|   |   +-- Output: "检索到的公开资料摘要..."
|   +-- Latency: 0.8s
+-- [Span] model 节点（第2轮）
|   +-- [Span] ChatOpenAI.invoke
|   |   +-- Input: [SystemMessage, HumanMessage, AIMessage, ToolMessage]
|   |   +-- Output: AIMessage(content="综合检索资料给出的回答...")
|   +-- Latency: 1.5s, Tokens: 820
+-- Total Latency: 3.5s, Total Tokens: 1170
```

这个追踪链路清晰地展示了 ReAct 循环的每一轮：第 1 轮 Agent 决定搜索，工具返回结果；第 2 轮 Agent 综合搜索结果给出最终回答。每一轮的 Token 消耗、延迟和输入输出都一目了然。通过追踪数据，开发者可以精确分析：Agent 是否进行了不必要的工具调用？每轮的 Token 消耗是否合理？哪个环节是延迟瓶颈？这些洞察对于生产环境的成本优化和性能调优至关重要（更多追踪分析技巧参见第14章和第44章实战部分）。

如图 23-7 所示，一次 ReAct 运行在追踪视图中呈现为 model 与 tools 交替出现的调用树，每一轮都可独立展开查看输入、输出与耗时。

```mermaid
flowchart TB
    R["Run: react-agent"] --> M1["model 节点 第1轮"]
    M1 --> L1["ChatOpenAI.invoke 输出 tool_calls=search"]
    R --> T1["tools 节点"]
    T1 --> S1["tavily_search.invoke 返回资料"]
    R --> M2["model 节点 第2轮"]
    M2 --> L2["ChatOpenAI.invoke 输出最终回答"]
    T1 --> M2
```

<p align="center"><b>图 23-7 ReAct Agent 的 LangSmith 追踪链路结构</b></p>

### 23.2.2 Reflection Agent：反思与自我改进

**Reflection Agent（反思型智能体）** 实现了一种"生成-评估-改进"的三阶段循环。其设计灵感来自人类的创作过程：先写一个初稿，然后自我审阅，找出不足之处，再修改改进，循环往复直到质量达标。

**组织管理类比**：如果将Agent系统比作一个内容团队，Reflection Agent就像一位**追求完美的作者**——写完初稿后自己反复审阅修改，直到文章质量达到自己设定的标准。这种"自我批评-自我改进"的闭环是提升大模型输出质量的有效策略。

**图结构设计**

如图 23-8 所示，Reflection Agent 由生成器与评估器构成回环：生成器产出初稿，评估器打分并给出反馈，质量达标或达到迭代上限则结束，否则把反馈交回生成器继续改进。

```mermaid
flowchart LR
    ST["START"] --> G["generator 生成器"]
    G --> E["evaluator 评估器"]
    E --> Q{"质量检查"}
    Q -->|"不达标"| G
    Q -->|"达标或迭代上限"| ED["END"]
```

<p align="center"><b>图 23-8 Reflection Agent 生成-评估-改进闭环</b></p>

**完整实现**

```python
"""
代码23-3：Reflection Agent——生成-评估-改进循环
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
说明：本示例实现一个文章写作 Agent，通过反思循环持续提升文章质量
"""
import os
import operator
import json
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ── 状态定义 ──
class ReflectionState(TypedDict):
    topic: str                                    # 写作主题
    draft: str                                    # 当前草稿
    feedback: str                                 # 评估反馈
    quality_score: float                          # 质量评分（0-10）
    iteration_count: int                          # 当前迭代次数
    max_iterations: int                           # 最大迭代次数
    history: Annotated[list, operator.add]        # 改进历史

# ── 模型配置 ──
generator_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.7)
evaluator_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

# ── 生成器节点 ──
def generator_node(state: ReflectionState) -> dict:
    """生成器：根据主题和反馈生成或改进文章"""
    if state["iteration_count"] == 0:
        # 第一轮：生成初稿
        response = generator_model.invoke([
            SystemMessage(
                content="你是一位专业的技术文章作者。请撰写结构清晰、内容准确的技术文章。"
            ),
            HumanMessage(content=(
                f"请撰写关于「{state['topic']}」的技术文章，要求：\n"
                f"1. 包含原理、实践和总结三个部分\n"
                f"2. 字数在500-800字之间\n"
                f"3. 语言专业但不晦涩"
            ))
        ])
    else:
        # 后续轮次：根据反馈改进
        response = generator_model.invoke([
            SystemMessage(
                content="你是一位专业的技术文章作者。请根据审稿反馈改进文章。"
            ),
            HumanMessage(content=(
                f"当前文章：\n{state['draft']}\n\n"
                f"审稿反馈：\n{state['feedback']}\n\n"
                f"请根据反馈改进文章，保持原有结构，重点修改反馈中指出的问题。"
            ))
        ])
    
    return {
        "draft": response.content,
        "iteration_count": state["iteration_count"] + 1,
        "history": [f"第{state['iteration_count']+1}轮：生成或改进文章"]
    }

# ── 评估器节点 ──
def evaluator_node(state: ReflectionState) -> dict:
    """评估器：对当前文章进行多维度评分和反馈"""
    eval_prompt = (
        "你是一位严格的技术文章审稿人。请从以下维度评分（0-10）并给出具体反馈：\n"
        "1. 内容准确性（信息是否正确）\n"
        "2. 结构完整性（是否包含原理、实践、总结）\n"
        "3. 表达清晰度（语言是否专业且易懂）\n"
        "4. 深度充分性（是否深入而非浅尝辄止）\n\n"
        "请按以下JSON格式返回：\n"
        '{"accuracy": 分数, "structure": 分数, "clarity": 分数, '
        '"depth": 分数, "overall": 总分除4, "feedback": "具体改进建议"}'
    )
    response = evaluator_model.invoke([
        SystemMessage(content=eval_prompt),
        HumanMessage(content=f"主题：{state['topic']}\n\n文章内容：\n{state['draft']}")
    ])
    
    try:
        evaluation = json.loads(response.content)
        quality_score = evaluation.get("overall", 5.0)
        feedback = evaluation.get("feedback", "无法解析评估结果")
    except json.JSONDecodeError:
        quality_score = 5.0
        feedback = response.content
    
    return {
        "feedback": feedback,
        "quality_score": quality_score,
        "history": [f"评估得分: {quality_score:.1f}"]
    }

# ── 路由函数 ──
def quality_check(state: ReflectionState) -> Literal["generator", "end"]:
    """质量检查：评分达标或达到最大迭代次数则结束"""
    if state["quality_score"] >= 8.0:
        return "end"
    if state["iteration_count"] >= state["max_iterations"]:
        return "end"
    return "generator"

# ── 构建图 ──
builder = StateGraph(ReflectionState)
builder.add_node("generator", generator_node)
builder.add_node("evaluator", evaluator_node)

builder.add_edge(START, "generator")
builder.add_edge("generator", "evaluator")
builder.add_conditional_edges("evaluator", quality_check, {
    "generator": "generator",
    "end": END
})

reflection_agent = builder.compile()

# ── 运行Reflection Agent ──
result = reflection_agent.invoke({
    "topic": "LangGraph中的状态管理与检查点机制",
    "draft": "",
    "feedback": "",
    "quality_score": 0.0,
    "iteration_count": 0,
    "max_iterations": 3,
    "history": []
})

print(f"=== 最终文章 (质量评分: {result['quality_score']:.1f}, "
      f"迭代{result['iteration_count']}轮) ===")
print(result["draft"])
print("\n=== 改进历史 ===")
for entry in result["history"]:
    print(f"  {entry}")
```

这个Reflection Agent的核心设计要点：

**第一，职责分离。** 生成器和评估器使用不同的模型实例和不同的temperature设置。生成器使用较高的temperature（0.7）以产生多样化的内容，评估器使用零temperature以确保评估的一致性和严格性。

**第二，双终止条件。** 循环在质量评分达到8.0分或迭代次数达到上限时终止，确保既追求质量又避免无限循环。

**第三，反馈闭环。** 评估器的反馈直接传递给下一轮的生成器，形成精确的"问题-改进"对应关系。

### 23.2.3 Plan-and-Execute Agent：规划与执行分离

**Plan-and-Execute Agent（规划-执行型智能体）** 将"规划"和"执行"两个认知过程分离到不同的节点中。其设计灵感来自项目管理中的"先规划后执行"原则——在动手之前先制定详细的执行计划，然后逐步执行计划中的任务。

**组织管理类比**：Plan-and-Execute Agent就像一个**有项目经理的研发团队**——项目经理（Planner）负责制定项目计划和里程碑，工程师（Executor）负责执行具体任务，当执行情况偏离预期时，项目经理修订计划（Re-planner）。这种分离带来了两个关键优势：第一，计划可以被人工审阅和修改后再执行；第二，执行过程中的偏差可以被系统性地检测和纠正。

**图结构设计**

如图 23-9 所示，Plan-and-Execute 由规划器、执行器与重规划器串联：规划器先制定步骤，执行器逐步完成，重规划器根据执行情况判断是否需要修订计划。

```mermaid
flowchart LR
    ST["START"] --> P["planner 规划器"]
    P --> X["executor 执行器"]
    X --> RP["replanner 重规划器"]
    RP --> Q{"是否需要重规划"}
    Q -->|"需要"| X
    Q -->|"不需要"| ED["END"]
```

<p align="center"><b>图 23-9 Plan-and-Execute 规划-执行-重规划闭环</b></p>

**核心实现**

```python
"""
Plan-and-Execute Agent 的核心实现
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、
          pydantic>=2.14,<3、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
"""
import os
import operator
from typing import TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ── 结构化输出模型 ──
class Plan(BaseModel):
    """执行计划"""
    steps: list[str] = Field(description="执行步骤列表")
    reasoning: str = Field(description="规划理由")

class ReplanDecision(BaseModel):
    """重规划决策"""
    should_replan: bool = Field(description="是否需要重新规划")
    new_steps: list[str] = Field(default_factory=list, description="新的执行步骤")
    reasoning: str = Field(description="重规划理由")

# ── 状态定义 ──
class PlanExecuteState(TypedDict):
    question: str                                # 用户问题
    plan: list[str]                              # 当前执行计划
    current_step: int                            # 当前执行步骤索引
    step_results: Annotated[list, operator.add]  # 各步骤执行结果
    final_answer: str                            # 最终回答

# ── 规划器节点 ──
def planner_node(state: PlanExecuteState) -> dict:
    """规划器：分析问题，制定分步执行计划"""
    planner_llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    structured_planner = planner_llm.with_structured_output(Plan)
    
    plan = structured_planner.invoke([
        SystemMessage(content="你是一个任务规划专家。请将复杂问题分解为可执行的步骤。"),
        HumanMessage(content=f"请为以下问题制定执行计划：{state['question']}")
    ])
    
    return {
        "plan": plan.steps,
        "current_step": 0
    }

# ── 执行器节点 ──
def executor_node(state: PlanExecuteState) -> dict:
    """执行器：执行当前步骤"""
    current_idx = state["current_step"]
    if current_idx >= len(state["plan"]):
        return {"final_answer": "所有步骤已执行完毕"}
    
    current_step_desc = state["plan"][current_idx]
    executor_llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    
    # 构建执行上下文：包含之前所有步骤的结果
    context = "\n".join(state["step_results"]) if state["step_results"] else "无"
    
    result = executor_llm.invoke([
        SystemMessage(content="你是一个任务执行专家。请执行指定的步骤，并给出详细结果。"),
        HumanMessage(content=(
            f"背景信息：\n{context}\n\n"
            f"请执行以下步骤：{current_step_desc}"
        ))
    ])
    
    return {
        "step_results": [f"步骤{current_idx+1} [{current_step_desc}]: {result.content}"],
        "current_step": current_idx + 1
    }

# ── 重规划器节点 ──
def replanner_node(state: PlanExecuteState) -> dict:
    """重规划器：根据执行结果决定是否需要修订计划"""
    replan_llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    structured_replanner = replan_llm.with_structured_output(ReplanDecision)
    
    results_text = "\n".join(state["step_results"])
    decision = structured_replanner.invoke([
        SystemMessage(content="你是一个项目管理者。根据执行情况决定是否需要修订计划。"),
        HumanMessage(content=(
            f"原始问题：{state['question']}\n"
            f"当前计划：{state['plan']}\n"
            f"已完成步骤：{state['current_step']}/{len(state['plan'])}\n"
            f"执行结果：\n{results_text}"
        ))
    ])
    
    if decision.should_replan:
        return {"plan": decision.new_steps, "current_step": 0}
    return {}

# ── 路由函数 ──
def should_continue(state: PlanExecuteState) -> Literal["replanner", "end"]:
    """判断是否所有步骤都已执行完毕"""
    if state["current_step"] >= len(state["plan"]):
        return "end"
    return "replanner"

def should_replan(state: PlanExecuteState) -> Literal["executor", "end"]:
    """判断是否需要重新规划后继续执行"""
    if state.get("final_answer"):
        return "end"
    return "executor"

# ── 构建图 ──
builder = StateGraph(PlanExecuteState)
builder.add_node("planner", planner_node)
builder.add_node("executor", executor_node)
builder.add_node("replanner", replanner_node)

builder.add_edge(START, "planner")
builder.add_edge("planner", "executor")
builder.add_conditional_edges("executor", should_continue, {
    "replanner": "replanner",
    "end": END
})
builder.add_conditional_edges("replanner", should_replan, {
    "executor": "executor",
    "end": END
})

plan_execute_agent = builder.compile()
```

Plan-and-Execute模式的核心价值在于**规划的可审查性**——在执行之前，计划可以被人工审阅和修改。这在对可靠性要求极高的企业场景中尤为重要（更多设计模式详见第24章）。

### 23.2.4 Iterative Research Agent：迭代研究

**Iterative Research Agent（迭代研究型智能体）** 实现了一种"搜索-分析-综合"的迭代闭环，适用于需要深度调研的复杂问题。与ReAct Agent相比，Iterative Research Agent的每一轮循环都更加结构化——先搜索、再分析搜索结果、判断信息是否充分、不充分则调整搜索策略继续搜索。

**组织管理类比**：Iterative Research Agent就像一位**资深分析师**——面对一个研究课题，先做初步搜索，分析搜索结果，发现知识盲区后调整搜索关键词继续深入，直到信息足够充分才撰写最终报告。

```python
# Iterative Research Agent的核心架构（设计模式展示）
class ResearchState(TypedDict):
    query: str                                    # 研究主题
    research_plan: list[str]                      # 研究子问题
    findings: Annotated[list, operator.add]       # 研究发现
    gaps: list[str]                               # 信息缺口
    iteration_count: int                          # 迭代次数
    final_report: str                             # 最终报告

# 图结构：
# START -> [plan_research] -> [search] -> [analyze] -> gaps_check?
#                                                         |
#                                               有缺口 ---+--- 无缺口
#                                                 |              |
#                                            [refine_query]   [synthesize]
#                                                 |              |
#                                             [search]          END

def search_node(state: ResearchState) -> dict:
    """搜索节点：执行搜索并收集信息"""
    search_results = []
    for sub_question in state["research_plan"]:
        results = search_tool.invoke(sub_question)
        search_results.append({"question": sub_question, "results": results})
    return {"findings": search_results}

def analyze_node(state: ResearchState) -> dict:
    """分析节点：分析搜索结果，识别信息缺口"""
    analysis = analyzer_model.invoke([
        SystemMessage(content="分析以下研究发现，识别信息缺口。"),
        HumanMessage(content=(
            f"研究主题：{state['query']}\n"
            f"当前发现：{json.dumps(state['findings'], ensure_ascii=False)}"
        ))
    ])
    gaps = extract_gaps(analysis.content)
    return {"gaps": gaps}

def refine_query_node(state: ResearchState) -> dict:
    """查询优化节点：根据信息缺口调整搜索策略"""
    refined_queries = query_refiner.invoke([
        HumanMessage(content=(
            f"原始主题：{state['query']}\n"
            f"信息缺口：{state['gaps']}\n"
            f"请生成更精确的搜索查询。"
        ))
    ])
    return {
        "research_plan": parse_queries(refined_queries.content),
        "iteration_count": state["iteration_count"] + 1
    }
```

### 23.2.5 Reflexion Agent：深度反思

**Reflexion Agent（深度反思型智能体）** 是Reflection Agent的进阶版本，引入了**记忆机制（Memory Mechanism）** 和**反思日志（Reflection Log）** 两个关键增强。如果说Reflection Agent是"当轮反思"，那么Reflexion Agent就是"跨轮反思"——它不仅反思当前的输出质量，还回顾历史上所有的反思记录，从失败经验中学习。

**组织管理类比**：Reflexion Agent就像一位**有经验的研究者**——每次实验结束后都会写详细的实验日志，记录成功和失败的经验。下次做类似实验时，先翻阅之前的日志，避免重复犯同样的错误。

**核心增强机制**

**记忆机制（Memory）**：Reflexion Agent维护一个"反思记忆库"，记录每次反思的核心洞察。这些洞察以结构化格式存储，在后续的生成阶段被注入为上下文参考。

**反思日志（Reflection Log）**：每一轮反思不仅产生改进建议，还产生一条结构化的"反思日志"，记录：什么做得好、什么做得不好、下次应该怎么做。这些日志累积形成一个不断增长的"经验库"。

```python
# Reflexion Agent核心设计：反思日志结构
from pydantic import BaseModel

class ReflectionEntry(BaseModel):
    """单条反思记录"""
    iteration: int                    # 迭代轮次
    what_went_well: str              # 做得好的方面
    what_went_wrong: str             # 做得不好的方面
    improvement_strategy: str        # 改进策略
    quality_before: float            # 改进前评分
    quality_after: float             # 改进后评分

class ReflexionMemory(BaseModel):
    """反思记忆库"""
    entries: list[ReflectionEntry]   # 所有反思记录
    key_insights: list[str]          # 提炼的核心洞察
    
    def get_relevant_insights(self, topic: str) -> str:
        """获取与当前主题相关的历史洞察"""
        # 实际实现中，可使用向量检索来找到最相关的历史洞察
        return "\n".join(self.key_insights[-5:])  # 返回最近5条

# Reflexion Agent图结构（比Reflection Agent增加了记忆读写节点）：
# START -> [load_memory] -> [generator] -> [evaluator] -> [reflect]
#                                                            |
#                                                      quality_check?
#                                                       |         |
#                                                   不达标      达标
#                                                      |         |
#                                                 [generator] [save_memory]
#                                                      |         |
#                                                      |        END
```

Reflexion Agent的设计模式在第24章（LangGraph设计模式）中有更深入的性能调优讨论和最佳实践分析。五种Agent模式的完整对比见下表：

| Agent模式 | 核心循环 | 适用场景 | 关键特征 | 典型迭代次数 |
|-----------|---------|---------|---------|-------------|
| ReAct | 推理-行动 | 通用工具调用任务 | 简单直接，无内部评估 | 1-10轮 |
| Reflection | 生成-评估-改进 | 内容创作、代码生成 | 内部质量评估闭环 | 2-5轮 |
| Plan-and-Execute | 规划-执行-重规划 | 复杂多步骤任务 | 计划可审查，步骤可追踪 | 取决于计划步骤数 |
| Iterative Research | 搜索-分析-综合 | 深度调研任务 | 迭代式信息收集 | 3-8轮 |
| Reflexion | 生成-评估-反思-记忆 | 需要持续改进的长期任务 | 跨轮记忆，经验积累 | 可跨多次运行 |

如图 23-10 所示，五种经典模式按"单轮工具循环、生成评估闭环、规划执行分离、迭代调研、跨轮记忆"依次递进，复杂度与记忆能力逐步增强。

```mermaid
flowchart LR
    R["ReAct 推理-行动"] --> RF["Reflection 生成-评估"]
    RF --> PE["Plan-Execute 规划-执行"]
    PE --> IR["Iterative Research 迭代调研"]
    IR --> RX["Reflexion 跨轮记忆"]
```

<p align="center"><b>图 23-10 五种经典 Agent 模式对比</b></p>

---

## 23.3 多智能体系统（Multi-Agent Systems）—— 本章重点

如果说单Agent是"一个人解决一个问题"，那么多智能体系统（Multi-Agent Systems，MAS）就是"一个团队解决一个复杂问题"。这是LangGraph最具杀手级价值的应用领域——**用图的拓扑结构来表达组织协作关系，用状态流来驱动任务分配和结果汇总。**

在第18章中，我们从LangChain的角度介绍了多智能体协作的基础概念和AgentExecutor层面的实现方案。本章将协作层次提升到LangGraph的图级别——不再是在一个while循环中切换Agent，而是在一个有向图中设计Agent之间的通信拓扑、任务分配策略和冲突解决机制。

### 23.3.1 多智能体架构模式概览

LangGraph支持四种主流的多智能体架构模式。每种模式都有其独特的设计理念、适用场景和权衡取舍。理解这四种模式的本质区别，是设计多智能体系统的第一步。

如图 23-11 所示，四种架构在通信拓扑上的根本区别在于：Supervisor 为星型中心调度，Swarm 为对等点对点交接，Hierarchical 为分层逐级汇报，Custom 为自定义任意拓扑。

```mermaid
flowchart TB
    subgraph SP["Supervisor 星型"]
        S1["supervisor"] --> S2["专家 A"]
        S1 --> S3["专家 B"]
    end
    subgraph SW["Swarm 对等"]
        W1["Agent A"] <--> W2["Agent B"]
        W2 <--> W3["Agent C"]
    end
    subgraph HI["Hierarchical 层级"]
        H1["顶层 Supervisor"] --> H2["中层 Supervisor"]
        H2 --> H3["专家"]
    end
    subgraph CU["Custom 自定义"]
        C1["节点 A"] --> C2["节点 B"]
        C2 --> C3["节点 C"]
    end
```

<p align="center"><b>图 23-11 四种多智能体架构拓扑总览</b></p>

**四种模式的定位与组织管理类比**

| 架构模式 | 组织结构类比 | 决策方式 | 通信模式 | 适用场景 |
|---------|------------|---------|---------|---------|
| Supervisor | CEO+部门经理 | 中心决策 | 星型（所有通信经过Supervisor） | 任务分工明确、需要统一调度 |
| Swarm | 自治团队 | 分布式决策 | 点对点（Agent直接通信） | 任务灵活、需要快速响应 |
| Hierarchical | 集团公司 | 分层决策 | 层级式（逐级汇报） | 大规模复杂系统 |
| Custom | 项目矩阵 | 自定义 | 任意拓扑 | 特殊需求、非标准协作 |

**选择决策指南**

选择多智能体架构模式时，核心考虑三个维度：

**第一，任务的分解方式。** 如果任务可以清晰地分解为几个独立的子任务（如"先翻译、再校对、最后排版"），Supervisor模式最合适。如果任务边界模糊，需要Agent之间频繁协商（如"头脑风暴"），Swarm模式更灵活。

**第二，系统的规模。** 3-5个Agent的小系统用Supervisor足够。10+个Agent的大系统需要考虑Hierarchical模式，否则Supervisor会成为性能瓶颈和单点故障。

**第三，控制的精细度。** 需要严格控制每个Agent的行为时，用Supervisor。允许Agent自主协商时，用Swarm。两者兼有时，用Hierarchical。

### 23.3.2 Supervisor模式：中心调度

**Supervisor模式（监督者模式）** 是最直观、最常用的多智能体架构。它的组织结构就像一家由CEO管理的公司——所有决策都通过Supervisor（监督者）做出，所有任务都由Supervisor分配，所有结果都由Supervisor汇总。

**组织管理类比**：Supervisor就像公司的**CEO（首席执行官）**。CEO不直接执行具体业务，而是负责三件事：第一，理解客户需求（接收用户输入）；第二，将任务分配给合适的部门经理（路由到专家Agent）；第三，汇总各部门的工作成果，向客户交付最终结果（综合各Agent的输出）。

**Supervisor的决策逻辑**

Supervisor的核心是一个**路由决策模型**。在每一步，Supervisor分析当前状态和专家Agent的能力描述，决定下一步应该将任务分配给哪个专家，或者是否已经收集了足够的信息可以给出最终回答。

如图 23-12 所示，Supervisor 处于星型拓扑的中心：任务由它分发到各专家，专家执行完毕后回到 Supervisor 汇报，由它决定下一步还是结束。

```mermaid
flowchart TB
    ST["START"] --> SP["supervisor 监督者"]
    SP --> Q{"路由决策"}
    Q -->|"专家 A"| A["专家 A"]
    Q -->|"专家 B"| B["专家 B"]
    Q -->|"专家 C"| C["专家 C"]
    Q -->|"完成"| ED["END"]
    A --> SP
    B --> SP
    C --> SP
```

<p align="center"><b>图 23-12 Supervisor 星型调度拓扑</b></p>

**Supervisor的实现要点**

**第一，专家Agent的能力描述至关重要。** Supervisor的路由决策完全依赖于对专家能力的理解。每个专家Agent需要一段精确的能力描述（Description），让Supervisor知道"什么问题该找谁"。描述应该包括：擅长什么、不擅长什么、输入输出格式。

**第二，Supervisor模型的选择不宜过低。** Supervisor承担的是"管理决策"任务，需要较强的推理能力，建议选用当前旗舰级别的模型，避免使用过小的模型导致路由决策失误。

**第三，设置明确的终止条件。** Supervisor需要能够判断"何时任务已经完成"。这可以通过在路由选项中添加"FINISH"选项来实现，或者通过状态中的某个指标（如所有子任务均已完成）来触发。

### 23.3.3 Swarm模式：对等协作

**Swarm模式（群体协作模式）** 是一种去中心化的多智能体架构。与Supervisor的"CEO决策"不同，Swarm中每个Agent都是平等的——它们可以直接通信、直接传递任务、直接协商结果。

**组织管理类比**：Swarm就像一个**自治型创业团队**——没有固定的管理者，谁最擅长当前任务就由谁主导。当一个Agent发现自己无法独立完成某个子任务时，它会通过**handoff（移交）** 机制将任务直接传递给另一个更合适的Agent，就像团队成员之间直接交接工作一样。

**handoff机制详解**

handoff是Swarm模式的核心机制。当一个Agent决定将控制权移交给另一个Agent时，它会生成一个特殊的工具调用——handoff工具。这个工具不做任何实际操作，只是告诉图引擎"下一个节点应该是哪个Agent"。

```python
# handoff工具的定义模式
from langchain_core.tools import tool

def create_handoff_tool(target_agent_name: str, description: str):
    """创建handoff工具，用于Agent间的任务移交"""
    @tool(name=f"transfer_to_{target_agent_name}", description=description)
    def handoff_tool():
        """将控制权移交给目标Agent"""
        return f"已移交给{target_agent_name}"
    return handoff_tool

# 为每个Agent创建指向其他Agent的handoff工具
# 例如：Agent A可以移交给Agent B和Agent C
agent_a_tools = [
    # ... Agent A自身的业务工具 ...
    create_handoff_tool("agent_b", "当你需要数据分析帮助时，移交给数据分析专家"),
    create_handoff_tool("agent_c", "当你需要写作帮助时，移交给写作专家"),
]
```

**Swarm与Supervisor的本质区别**

| 对比维度 | Supervisor模式 | Swarm模式 |
|---------|---------------|----------|
| 决策中心 | Supervisor节点（中心化） | 各Agent自主决策（去中心化） |
| 通信路径 | 所有通信经过Supervisor | Agent之间直接通信 |
| 任务分配 | Supervisor主动分配 | Agent通过handoff自主移交 |
| 扩展性 | 新增Agent需修改Supervisor | 新增Agent只需添加handoff工具 |
| 容错性 | Supervisor是单点故障 | 无单点故障 |
| 调试难度 | 较易（中心化日志） | 较难（分布式追踪） |
| 适用规模 | 小到中等（3-8个Agent） | 中等到大型（5-20个Agent） |

### 23.3.4 Hierarchical模式：层级管理

**Hierarchical模式（层级管理模式）** 是Supervisor模式的扩展，适用于大规模的多智能体系统。它引入了多层级的管理结构——顶层Supervisor管理多个中层Supervisor，每个中层Supervisor再管理一组专家Agent。

**组织管理类比**：Hierarchical模式就像一个**大型集团公司**——集团CEO管理几个事业部总经理，每个事业部总经理管理各自的部门经理和员工。信息在层级间逐级传递，决策在各自的管辖范围内做出。

如图 23-13 所示，Hierarchical 模式把监督关系拆成多层：顶层 Supervisor 管理中层 Supervisor，每个中层再管理一组专家 Agent，信息沿层级逐级传递。

```mermaid
flowchart TB
    CEO["顶层 Supervisor"] --> CTO["中层：技术线"]
    CEO --> COO["中层：运营线"]
    CTO --> DEV["开发专家"]
    CTO --> QA["测试专家"]
    COO --> MKT["市场专家"]
    COO --> SAL["销售专家"]
```

<p align="center"><b>图 23-13 Hierarchical 层级管理结构</b></p>

**Hierarchical模式的实现核心是使用子图（Subgraph）**——每个中层Supervisor及其下属Agent构成一个独立的子图，顶层Supervisor通过路由到不同的子图来实现任务分发。第22章中已经讲解了子图的创建和使用方式，Hierarchical模式是子图最典型的工程应用场景。

### 23.3.5 Custom模式：自定义拓扑

**Custom模式（自定义拓扑模式）** 是最灵活的多智能体架构，允许设计任意形状的Agent通信图。当标准的Supervisor、Swarm、Hierarchical模式无法满足需求时，Custom模式提供了完全的自由度。

**组织管理类比**：Custom模式就像一个**矩阵式项目组**——成员来自不同部门，根据项目需要建立灵活的汇报和协作关系。一个人可能同时向项目经理和技术负责人汇报，不同角色之间的沟通路径是定制的。

Custom模式的典型应用场景包括：流水线式处理（Agent A -> Agent B -> Agent C，每个Agent负责处理链中的一个环节）、环形协作（Agent A -> B -> C -> A，循环协商直到达成共识）、以及混合拓扑（部分Agent之间用Supervisor，部分之间用Swarm）。

### 23.3.6 实战：构建Supervisor多智能体系统

本节通过一个完整的实战案例，展示如何构建一个由3个专家Agent和1个Supervisor组成的多智能体系统。这个系统将能够处理复杂的技术咨询任务——根据用户问题的性质，自动路由到最合适的专家。

```python
"""
代码23-1：Supervisor 多智能体系统——3 个专家 Agent + 1 个 Supervisor
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、
          langchain-community>=0.4,<0.5、tavily-python、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY、OPENAI_MODEL 与 TAVILY_API_KEY
说明：构建一个技术咨询团队，包含搜索专家、代码专家和写作专家，
      由 Supervisor 统一调度
"""
import os
import operator
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, BaseMessage
)
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ================================================================
# 第一步：定义共享状态
# ================================================================
class TeamState(TypedDict):
    """团队共享状态"""
    messages: Annotated[list, operator.add]  # 对话消息历史
    next_agent: str                          # 下一个执行的Agent
    completed_tasks: Annotated[list, operator.add]  # 已完成的任务

# ================================================================
# 第二步：定义专家Agent的工具和能力
# ================================================================

# 搜索专家的工具
search_tool = TavilySearchResults(max_results=3)

# 代码专家的工具
@tool
def analyze_code(code: str) -> str:
    """分析Python代码，检查常见问题和优化建议。"""
    issues = []
    if "eval(" in code:
        issues.append("安全警告：使用了eval()，存在代码注入风险")
    if len(code) > 5000:
        issues.append("性能提示：代码过长，建议模块化拆分")
    if not issues:
        issues.append("代码结构良好，未发现明显问题")
    return "\n".join(issues)

@tool
def generate_code_snippet(description: str, language: str = "python") -> str:
    """根据描述生成代码片段。"""
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    response = model.invoke([
        SystemMessage(content=f"你是一个{language}代码专家。请生成简洁的代码片段。"),
        HumanMessage(content=description)
    ])
    return response.content

# ================================================================
# 第三步：定义专家Agent节点
# ================================================================

def search_expert_node(state: TeamState) -> dict:
    """搜索专家：负责信息检索和事实核查"""
    search_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    search_model_with_tools = search_model.bind_tools([search_tool])
    
    response = search_model_with_tools.invoke([
        SystemMessage(content=(
            "你是一位信息检索专家。你的职责是搜索和验证信息。"
            "如果需要搜索信息，请使用搜索工具。"
            "完成后请给出简洁的搜索结果摘要。"
        )),
    ] + state["messages"][-3:])  # 只取最近3条消息作为上下文
    
    # 如果模型请求工具调用，执行工具
    if response.tool_calls:
        tool_results = []
        for call in response.tool_calls:
            result = search_tool.invoke(call["args"])
            tool_results.append(f"搜索结果: {result}")
        
        # 将搜索结果反馈给模型
        followup = search_model.invoke([
            SystemMessage(content="你是一位信息检索专家。请基于搜索结果给出总结。"),
            HumanMessage(content=(
                f"原始问题: {state['messages'][-1].content}\n"
                f"搜索结果:\n" + "\n".join(tool_results)
            ))
        ])
        return {
            "messages": [AIMessage(content=f"[搜索专家] {followup.content}")],
            "completed_tasks": ["search_expert: 完成信息检索"]
        }
    
    return {
        "messages": [AIMessage(content=f"[搜索专家] {response.content}")],
        "completed_tasks": ["search_expert: 完成信息检索"]
    }

def code_expert_node(state: TeamState) -> dict:
    """代码专家：负责代码分析、编写和技术方案设计"""
    code_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    code_model_with_tools = code_model.bind_tools(
        [analyze_code, generate_code_snippet]
    )
    
    response = code_model_with_tools.invoke([
        SystemMessage(content=(
            "你是一位资深软件工程师。你的职责是分析代码、"
            "编写代码片段和提供技术方案。"
            "请使用可用的工具来辅助你的分析。"
        )),
    ] + state["messages"][-3:])
    
    if response.tool_calls:
        tool_results = []
        for call in response.tool_calls:
            if call["name"] == "analyze_code":
                result = analyze_code.invoke(call["args"])
            else:
                result = generate_code_snippet.invoke(call["args"])
            tool_results.append(str(result))
        
        followup = code_model.invoke([
            SystemMessage(content="基于工具分析结果，给出技术总结。"),
            HumanMessage(content=(
                f"原始需求: {state['messages'][-1].content}\n"
                f"工具结果:\n" + "\n".join(tool_results)
            ))
        ])
        return {
            "messages": [AIMessage(content=f"[代码专家] {followup.content}")],
            "completed_tasks": ["code_expert: 完成代码分析"]
        }
    
    return {
        "messages": [AIMessage(content=f"[代码专家] {response.content}")],
        "completed_tasks": ["code_expert: 完成技术分析"]
    }

def writer_expert_node(state: TeamState) -> dict:
    """写作专家：负责内容整合、文档编写和报告生成"""
    writer_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.3)
    
    # 收集之前所有专家的输出作为上下文
    expert_outputs = [
        msg.content for msg in state["messages"]
        if isinstance(msg, AIMessage) and msg.content.startswith("[")
    ]
    
    response = writer_model.invoke([
        SystemMessage(content=(
            "你是一位专业技术文档作者。你的职责是将各位专家的研究成果"
            "整合为结构清晰、表达准确的综合报告。"
            "请确保报告包含：概述、详细分析、结论和建议。"
        )),
        HumanMessage(content=(
            f"用户原始问题：{state['messages'][0].content}\n\n"
            f"各专家的研究成果：\n" + "\n\n".join(expert_outputs)
        ))
    ])
    
    return {
        "messages": [AIMessage(content=f"[写作专家] {response.content}")],
        "completed_tasks": ["writer_expert: 完成报告整合"]
    }

# ================================================================
# 第四步：定义Supervisor节点
# ================================================================

def supervisor_node(state: TeamState) -> dict:
    """Supervisor：分析用户问题，决定下一步交给哪个专家处理"""
    supervisor_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    
    # 构建专家能力描述
    team_description = (
        "你管理以下专家团队：\n"
        "1. search_expert - 信息检索专家，擅长搜索、验证事实和收集资料\n"
        "2. code_expert - 代码专家，擅长代码分析、编写和技术方案设计\n"
        "3. writer_expert - 写作专家，擅长整合信息、编写报告和文档\n"
        "4. FINISH - 当所有专家已完成工作，选择此项结束任务"
    )
    
    response = supervisor_model.invoke([
        SystemMessage(content=(
            f"你是一个技术团队的Supervisor。你的职责是协调团队成员完成用户的任务。\n\n"
            f"{team_description}\n\n"
            f"请分析当前状态，决定下一步应该交给哪个专家处理。"
            f"只回答专家名称或FINISH。"
        )),
    ] + state["messages"][-5:])
    
    decision = response.content.strip().lower()
    
    # 解析Supervisor的决策
    if "finish" in decision:
        next_agent = "FINISH"
    elif "search" in decision:
        next_agent = "search_expert"
    elif "code" in decision:
        next_agent = "code_expert"
    elif "writer" in decision:
        next_agent = "writer_expert"
    else:
        next_agent = "FINISH"  # 默认结束
    
    return {
        "next_agent": next_agent,
        "messages": [AIMessage(content=f"[Supervisor] 分配任务给: {next_agent}")]
    }

# ================================================================
# 第五步：定义路由函数
# ================================================================

def supervisor_router(state: TeamState) -> str:
    """根据Supervisor的决策路由到对应的专家Agent"""
    next_agent = state.get("next_agent", "FINISH")
    if next_agent == "FINISH":
        return "end"
    return next_agent

# ================================================================
# 第六步：构建多智能体图
# ================================================================

builder = StateGraph(TeamState)

# 添加节点
builder.add_node("supervisor", supervisor_node)
builder.add_node("search_expert", search_expert_node)
builder.add_node("code_expert", code_expert_node)
builder.add_node("writer_expert", writer_expert_node)

# 添加边
builder.add_edge(START, "supervisor")

# Supervisor的条件边：根据决策路由到专家或结束
builder.add_conditional_edges("supervisor", supervisor_router, {
    "search_expert": "search_expert",
    "code_expert": "code_expert",
    "writer_expert": "writer_expert",
    "end": END
})

# 所有专家完成后回到Supervisor汇报
builder.add_edge("search_expert", "supervisor")
builder.add_edge("code_expert", "supervisor")
builder.add_edge("writer_expert", "supervisor")

# 编译图
team_graph = builder.compile()

# ================================================================
# 第七步：运行多智能体系统
# ================================================================

result = team_graph.invoke({
    "messages": [HumanMessage(
        content="请帮我调研Python异步编程的最佳实践，给出代码示例和综合建议。"
    )],
    "next_agent": "",
    "completed_tasks": []
})

print("=== 团队协作完成 ===")
print(f"完成的任务: {result['completed_tasks']}")
print(f"\n=== 最终输出 ===")
# 输出最后几条消息
for msg in result["messages"][-4:]:
    if isinstance(msg, AIMessage):
        print(msg.content[:200] + "...")
        print()
```

这个Supervisor多智能体系统展示了以下关键设计模式：

**第一，专家能力描述的精确性。** Supervisor的路由决策质量直接取决于专家描述的精确性。每个专家的描述应该明确其能力边界，避免重叠和歧义。

**第二，状态共享与隔离的平衡。** 所有Agent共享messages状态（通过operator.add追加），但每个Agent只读取最近的消息作为上下文，避免被无关信息干扰。

**第三，Supervisor的FINISH机制。** Supervisor需要能够判断"任务是否完成"。当所有必要的专家都已经贡献了各自的成果后，Supervisor应该选择FINISH结束循环。

### 23.3.7 实战：构建Swarm协作系统

本节通过一个完整的Swarm系统案例，展示handoff机制的实际实现。

```python
"""
代码23-2：Swarm 协作系统——handoff 机制实现
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、langchain-openai>=1.8,<2、python-dotenv
运行前置：已按 0.5 节配置 OPENAI_API_KEY 与 OPENAI_MODEL
说明：构建一个客户服务 Swarm 系统，包含订单查询、退款处理和技术支持三个 Agent，
      通过 handoff 机制实现自主协作
"""
import os
import operator
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage
)
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ================================================================
# 第一步：定义Swarm共享状态
# ================================================================
class SwarmState(TypedDict):
    """Swarm共享状态"""
    messages: Annotated[list, operator.add]  # 消息历史
    active_agent: str                        # 当前活跃的Agent
    handoff_history: Annotated[list, operator.add]  # 移交历史

# ================================================================
# 第二步：定义业务工具
# ================================================================
@tool
def query_order(order_id: str) -> str:
    """查询订单状态。参数order_id为订单编号。"""
    # 模拟订单查询
    orders = {
        "ORD001": "订单ORD001：已发货，预计明天到达",
        "ORD002": "订单ORD002：待付款",
        "ORD003": "订单ORD003：已完成",
    }
    return orders.get(order_id, f"未找到订单{order_id}")

@tool
def process_refund(order_id: str, reason: str) -> str:
    """处理退款申请。参数order_id为订单编号，reason为退款原因。"""
    return f"退款申请已提交：订单{order_id}，原因：{reason}。预计3-5个工作日处理。"

@tool
def diagnose_issue(description: str) -> str:
    """诊断技术问题。参数description为问题描述。"""
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    response = model.invoke([
        SystemMessage(content="你是一个技术诊断专家。请根据问题描述给出可能的原因和解决方案。"),
        HumanMessage(content=description)
    ])
    return response.content

# ================================================================
# 第三步：定义handoff工具
# ================================================================

# 创建移交工具工厂函数
def make_handoff_tool(target: str, desc: str):
    """创建handoff工具"""
    @tool(name=f"transfer_to_{target}", description=desc)
    def handoff():
        return f"TRANSFERRING_TO_{target}"
    return handoff

# 为每个Agent创建handoff工具
order_agent_handoffs = [
    make_handoff_tool("refund_agent",
        "当客户需要退款时，移交给退款处理专家"),
    make_handoff_tool("tech_support_agent",
        "当客户遇到技术问题时，移交给技术支持专家"),
]

refund_agent_handoffs = [
    make_handoff_tool("order_agent",
        "当需要查询订单详情时，移交给订单查询专家"),
    make_handoff_tool("tech_support_agent",
        "当退款涉及技术问题时，移交给技术支持专家"),
]

tech_agent_handoffs = [
    make_handoff_tool("order_agent",
        "当技术问题与订单相关时，移交给订单查询专家"),
    make_handoff_tool("refund_agent",
        "当技术问题需要退款时，移交给退款处理专家"),
]

# ================================================================
# 第四步：定义 Swarm Agent 节点
# ================================================================
model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def create_swarm_agent_node(agent_name, system_prompt, agent_tools):
    """工厂函数：创建Swarm Agent节点"""
    def agent_node(state: SwarmState) -> dict:
        model_with_tools = model.bind_tools(agent_tools)
        
        response = model_with_tools.invoke([
            SystemMessage(content=system_prompt),
        ] + state["messages"][-5:])
        
        # 检查是否是handoff调用
        if response.tool_calls:
            for call in response.tool_calls:
                if call["name"].startswith("transfer_to_"):
                    target = call["name"].replace("transfer_to_", "")
                    return {
                        "active_agent": target,
                        "messages": [AIMessage(
                            content=f"[{agent_name}] 移交给 {target}"
                        )],
                        "handoff_history": [f"{agent_name} -> {target}"]
                    }
            
            # 非handoff工具调用：执行业务工具
            results = []
            for call in response.tool_calls:
                tool_map = {t.name: t for t in agent_tools}
                if call["name"] in tool_map:
                    result = tool_map[call["name"]].invoke(call["args"])
                    results.append(str(result))
            
            followup = model.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=(
                    f"工具返回结果：\n" + "\n".join(results) +
                    "\n请基于结果回复客户。"
                ))
            ])
            return {
                "messages": [AIMessage(
                    content=f"[{agent_name}] {followup.content}"
                )],
                "active_agent": agent_name
            }
        
        return {
            "messages": [AIMessage(
                content=f"[{agent_name}] {response.content}"
            )],
            "active_agent": agent_name
        }
    
    return agent_node

# 创建三个Agent节点
order_node = create_swarm_agent_node(
    "order_agent",
    "你是订单查询专家。帮助客户查询订单状态。"
    "如果客户需要退款，请使用transfer_to_refund_agent工具。"
    "如果客户遇到技术问题，请使用transfer_to_tech_support_agent工具。",
    [query_order] + order_agent_handoffs
)

refund_node = create_swarm_agent_node(
    "refund_agent",
    "你是退款处理专家。帮助客户处理退款申请。"
    "如果需要查询订单，请使用transfer_to_order_agent工具。"
    "如果涉及技术问题，请使用transfer_to_tech_support_agent工具。",
    [process_refund] + refund_agent_handoffs
)

tech_node = create_swarm_agent_node(
    "tech_support_agent",
    "你是技术支持专家。帮助客户诊断和解决技术问题。"
    "如果问题与订单相关，请使用transfer_to_order_agent工具。"
    "如果需要退款，请使用transfer_to_refund_agent工具。",
    [diagnose_issue] + tech_agent_handoffs
)

# ================================================================
# 第五步：定义路由和构建图
# ================================================================

def swarm_router(state: SwarmState) -> str:
    """Swarm路由器：根据active_agent决定下一个执行的节点"""
    active = state.get("active_agent", "order_agent")
    agent_map = {
        "order_agent": "order_agent",
        "refund_agent": "refund_agent",
        "tech_support_agent": "tech_support_agent",
    }
    return agent_map.get(active, "order_agent")

# 构建图
builder = StateGraph(SwarmState)
builder.add_node("order_agent", order_node)
builder.add_node("refund_agent", refund_node)
builder.add_node("tech_support_agent", tech_node)

builder.add_edge(START, "order_agent")  # 默认从订单查询开始

# 每个Agent执行完后，通过路由器决定下一步
builder.add_conditional_edges("order_agent", swarm_router, {
    "order_agent": "order_agent",
    "refund_agent": "refund_agent",
    "tech_support_agent": "tech_support_agent",
})
builder.add_conditional_edges("refund_agent", swarm_router, {
    "order_agent": "order_agent",
    "refund_agent": "refund_agent",
    "tech_support_agent": "tech_support_agent",
})
builder.add_conditional_edges("tech_support_agent", swarm_router, {
    "order_agent": "order_agent",
    "refund_agent": "refund_agent",
    "tech_support_agent": "tech_support_agent",
})

# 设置最大递归次数作为安全限制
swarm_graph = builder.compile()

# ================================================================
# 第六步：运行Swarm系统
# ================================================================

result = swarm_graph.invoke(
    {
        "messages": [HumanMessage(
            content="你好，我买的商品有质量问题，订单号是ORD001，我想退款。"
        )],
        "active_agent": "order_agent",
        "handoff_history": []
    },
    config={"recursion_limit": 15}  # 设置最大递归次数
)

print("=== Swarm协作完成 ===")
print(f"移交历史: {result['handoff_history']}")
print("\n=== 对话记录 ===")
for msg in result["messages"]:
    if isinstance(msg, AIMessage):
        print(msg.content)
        print()
```

这个Swarm系统展示了handoff机制的完整工作流程：

**第一，自主决策移交。** 每个Agent根据自身能力和当前任务，自主决定是否需要将控制权移交给其他Agent。这种去中心化的决策方式让系统更加灵活。

**第二，移交链路可追踪。** 通过handoff_history状态字段，完整记录了任务在各个Agent之间的流转路径，便于调试和分析。

**第三，递归限制保障安全。** 通过recursion_limit参数防止Agent之间出现无限移交（乒乓效应）。

### 23.3.8 Agent间的消息传递与状态共享

在多智能体系统中，Agent之间的通信和状态共享是协作的基础。LangGraph提供了两种核心的通信机制：

**共享状态通信（Shared State Communication）**：所有Agent共享同一个State对象。当一个Agent更新State中的某个字段时，其他Agent在后续执行时可以看到更新后的值。通过Annotated类型和Reducer策略（如operator.add），可以控制多个Agent同时更新同一字段时的合并行为。

**消息传递通信（Message Passing）**：Agent之间通过messages列表传递信息。每个Agent在自己的输出中添加AIMessage，其他Agent可以从messages列表中读取这些消息。这种方式的优点是通信历史完整可追溯。

**通信设计最佳实践**

**第一，控制上下文窗口。** 不要让每个Agent看到所有历史消息。过多的上下文会干扰Agent的决策质量。建议每个Agent只读取最近N条消息或与自身任务相关的消息子集。

**第二，使用标签前缀。** 如上面代码中的"[搜索专家]"、"[代码专家]"前缀，帮助Agent快速识别消息来源，做出更准确的路由决策。

**第三，区分共享状态和私有状态。** 使用子图（Subgraph）可以为每个Agent或每组Agent创建私有状态空间，避免信息泄露和状态冲突。

### 23.3.9 Agent间的任务分配与负载均衡

在多智能体系统中，任务分配策略直接影响系统的效率和效果。常见的任务分配策略包括：

**静态分配（Static Assignment）**：根据任务类型预先指定处理Agent。适用于任务类型明确、分类清晰的场景。Supervisor模式天然支持静态分配。

**动态分配（Dynamic Assignment）**：由Supervisor或路由器根据任务的实时特征动态选择处理Agent。适用于任务类型多变、需要灵活响应的场景。

**负载均衡（Load Balancing）**：当多个Agent具备相同能力时，选择当前负载最轻的Agent处理任务。在高并发生产环境中尤为重要。可以通过在State中记录每个Agent的当前任务队列长度来实现简单的负载均衡。

```python
# 负载均衡路由器示例
def load_balancing_router(state: TeamState) -> str:
    """负载均衡路由器：选择当前任务最少的Agent"""
    agent_loads = state.get("agent_loads", {})
    if not agent_loads:
        return "agent_a"
    
    # 选择负载最轻的Agent
    lightest_agent = min(agent_loads, key=agent_loads.get)
    return lightest_agent
```

### 23.3.10 Agent间的冲突检测与解决

当多个Agent对同一问题给出矛盾的建议时，系统需要冲突检测和解决机制。这在Supervisor模式中尤为常见——不同专家可能给出相互矛盾的分析结论。

**冲突检测策略**：在Supervisor节点中添加冲突检测逻辑。当收到多个专家的输出后，使用模型分析是否存在矛盾。如果检测到冲突，可以要求相关专家重新评估，或引入仲裁Agent进行裁决。

**冲突解决策略**：常见的解决方案包括投票机制（多个Agent各自给出意见，取多数意见）、置信度加权（根据每个Agent的历史准确率对其意见进行加权）、以及仲裁机制（引入第三方Agent专门负责裁决冲突）。

如图 23-14 所示，冲突处理链路先汇总各方意见，检测到矛盾后进入仲裁裁决，最后合并出统一结论；无法裁决时可退回相关专家重新评估。

```mermaid
flowchart LR
    R["汇总各方意见"] --> D{"是否存在矛盾"}
    D -->|"无矛盾"| M["合并结论"]
    D -->|"有矛盾"| A["仲裁 Agent 裁决"]
    A --> M
    A -->|"需重新评估"| B["退回专家"]
    B --> R
```

<p align="center"><b>图 23-14 多智能体冲突检测与解决流程</b></p>

多智能体系统的深入设计模式和性能优化策略将在第24章（LangGraph设计模式）中进一步展开，生产环境的部署和监控最佳实践参见第44章实战部分。

---

## 23.4 高级工作流模式

掌握了Agent构建和多智能体协作之后，本节将视野提升到更宏观的工作流编排层面。LangGraph不仅是一个Agent框架，更是一个通用的图式工作流引擎。本节介绍的高级工作流模式——DAG编排、动态图、条件子图、长时运行工作流和工作流模板——是构建生产级系统的关键技术。

### 23.4.1 工作流编排：DAG与拓扑排序

**DAG（Directed Acyclic Graph，有向无环图）** 是工作流编排中最基础也最重要的图结构。与Agent的循环图不同，DAG中的节点之间不存在环路——每个节点只执行一次，数据沿着有向边从上游节点流向下游节点。

DAG的核心优势在于**自动并行调度**——当两个节点没有依赖关系时（即不存在从A到B或从B到A的路径），图引擎可以自动将它们并行执行，显著缩短整体执行时间。

**LangGraph中的DAG编排**

LangGraph的StateGraph天然支持DAG编排。当图中没有循环边（即没有从下游节点回到上游节点的边）时，图就是一个DAG。配合Annotated状态和Reducer策略，DAG中的并行节点可以安全地合并各自的状态更新。

```python
"""
DAG编排示例：数据处理管道
"""
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END

class PipelineState(TypedDict):
    raw_data: str
    cleaned_data: str
    analysis_result: str
    summary: str
    visualization: str
    final_report: str

def clean_data_node(state: PipelineState) -> dict:
    """数据清洗节点"""
    # 实际实现中调用数据清洗逻辑
    return {"cleaned_data": f"已清洗: {state['raw_data'][:50]}..."}

def analyze_node(state: PipelineState) -> dict:
    """数据分析节点（依赖清洗后的数据）"""
    return {"analysis_result": f"分析结果: 数据趋势正常"}

def summarize_node(state: PipelineState) -> dict:
    """摘要生成节点（依赖分析结果）"""
    return {"summary": f"摘要: {state['analysis_result']}"}

def visualize_node(state: PipelineState) -> dict:
    """可视化节点（依赖分析结果，可与摘要并行执行）"""
    return {"visualization": "图表已生成"}

def compile_report_node(state: PipelineState) -> dict:
    """报告编译节点（依赖摘要和可视化）"""
    return {
        "final_report": (
            f"完整报告\n"
            f"==========\n"
            f"{state['summary']}\n"
            f"{state['visualization']}"
        )
    }

# 构建DAG
builder = StateGraph(PipelineState)
builder.add_node("clean", clean_data_node)
builder.add_node("analyze", analyze_node)
builder.add_node("summarize", summarize_node)
builder.add_node("visualize", visualize_node)
builder.add_node("compile_report", compile_report_node)

# DAG边（无环路）
builder.add_edge(START, "clean")
builder.add_edge("clean", "analyze")
# 分析和摘要/可视化是扇出关系
builder.add_edge("analyze", "summarize")
builder.add_edge("analyze", "visualize")
# 摘要和可视化汇聚到报告编译
builder.add_edge("summarize", "compile_report")
builder.add_edge("visualize", "compile_report")
builder.add_edge("compile_report", END)

pipeline = builder.compile()
```

这个DAG示例展示了**扇出-汇聚（Fan-out/Fan-in）** 模式：分析节点完成后，摘要节点和可视化节点可以并行执行，两者的结果在报告编译节点汇聚。

如图 23-15 所示，DAG 从清洗节点流向分析节点，再扇出到摘要与可视化两条并行分支，最终在报告编译节点汇聚，全程不存在回环边。

```mermaid
flowchart LR
    ST["START"] --> CL["clean 清洗"]
    CL --> AN["analyze 分析"]
    AN --> SM["summarize 摘要"]
    AN --> VZ["visualize 可视化"]
    SM --> RP["compile_report 汇编"]
    VZ --> RP
    RP --> ED["END"]
```

<p align="center"><b>图 23-15 DAG 扇出-汇聚与自动并行调度</b></p>

### 23.4.2 动态图：运行时修改图结构

在某些高级场景中，图的拓扑结构不是在设计时固定的，而是需要根据运行时条件动态调整。LangGraph提供了几种机制来支持动态图：

**机制一：条件边实现动态路由。** 这是最常用的方式——图的节点和边在设计时全部定义好，但通过条件边在运行时动态选择执行路径。这种方式本质上不改变图结构，但改变了执行时的有效子图。

**机制二：图工厂函数。** 根据输入参数动态构建不同的图。适用于不同业务场景需要不同图结构的场景。

```python
# 图工厂函数示例
def create_workflow_graph(workflow_type: str):
    """根据工作流类型动态构建不同的图"""
    builder = StateGraph(WorkflowState)
    
    # 所有类型共有的节点
    builder.add_node("input_validation", validate_input_node)
    builder.add_node("output_formatting", format_output_node)
    
    if workflow_type == "simple":
        # 简单流程：输入验证 -> 处理 -> 输出格式化
        builder.add_node("process", simple_process_node)
        builder.add_edge(START, "input_validation")
        builder.add_edge("input_validation", "process")
        builder.add_edge("process", "output_formatting")
        builder.add_edge("output_formatting", END)
    
    elif workflow_type == "complex":
        # 复杂流程：增加分析和审核环节
        builder.add_node("process", complex_process_node)
        builder.add_node("analyze", analysis_node)
        builder.add_node("review", review_node)
        builder.add_edge(START, "input_validation")
        builder.add_edge("input_validation", "process")
        builder.add_edge("process", "analyze")
        builder.add_edge("analyze", "review")
        builder.add_edge("review", "output_formatting")
        builder.add_edge("output_formatting", END)
    
    return builder.compile()

# 运行时选择图结构
simple_graph = create_workflow_graph("simple")
complex_graph = create_workflow_graph("complex")
```

**机制三：子图动态选择。** 在运行时根据条件选择不同的子图执行。这是条件边和子图的组合使用，详见下一节。

### 23.4.3 条件子图：动态选择子流程

**条件子图（Conditional Subgraph）** 是一种强大的工作流设计模式——在父图的某个节点处，根据状态条件动态选择一个子图来执行。每个子图都是一个独立完整的工作流，拥有自己的State空间和节点逻辑。

**组织管理类比**：条件子图就像一个公司的**标准操作流程（SOP）库**——面对不同类型的客户需求，客服经理会选择不同的SOP流程来处理。每个SOP是一个独立的子流程，有自己的步骤和规则。

```python
"""
条件子图示例：根据任务类型选择不同的处理子图
"""
from langgraph.graph import StateGraph, START, END

# 定义两个子图
def create_text_processing_subgraph():
    """文本处理子图"""
    builder = StateGraph(TextProcessState)
    builder.add_node("tokenize", tokenize_node)
    builder.add_node("embed", embed_node)
    builder.add_node("store", store_node)
    builder.add_edge(START, "tokenize")
    builder.add_edge("tokenize", "embed")
    builder.add_edge("embed", "store")
    builder.add_edge("store", END)
    return builder.compile()

def create_image_processing_subgraph():
    """图像处理子图"""
    builder = StateGraph(ImageProcessState)
    builder.add_node("resize", resize_node)
    builder.add_node("extract_features", extract_features_node)
    builder.add_node("store", store_node)
    builder.add_edge(START, "resize")
    builder.add_edge("resize", "extract_features")
    builder.add_edge("extract_features", "store")
    builder.add_edge("store", END)
    return builder.compile()

text_subgraph = create_text_processing_subgraph()
image_subgraph = create_image_processing_subgraph()

# 父图：根据内容类型路由到不同子图
def content_router(state: MainState) -> str:
    """根据内容类型路由"""
    if state["content_type"] == "text":
        return "text_subgraph"
    elif state["content_type"] == "image":
        return "image_subgraph"
    return "text_subgraph"  # 默认

parent_builder = StateGraph(MainState)
parent_builder.add_node("classify", classify_content_node)
parent_builder.add_node("text_subgraph", text_subgraph)
parent_builder.add_node("image_subgraph", image_subgraph)
parent_builder.add_node("postprocess", postprocess_node)

parent_builder.add_edge(START, "classify")
parent_builder.add_conditional_edges("classify", content_router, {
    "text_subgraph": "text_subgraph",
    "image_subgraph": "image_subgraph",
})
parent_builder.add_edge("text_subgraph", "postprocess")
parent_builder.add_edge("image_subgraph", "postprocess")
parent_builder.add_edge("postprocess", END)

parent_graph = parent_builder.compile()
```

### 23.4.4 长时运行工作流

在实际生产环境中，许多工作流的执行时间可能跨越数小时甚至数天——例如一个包含人工审批环节的合同审核流程，可能需要等待法务部门的审批。LangGraph通过与**Checkpointer（检查点器）** 的深度配合，原生支持长时运行工作流（Long-Running Workflows）的断点续跑设计。

**断点续跑的核心机制**

在第22章中，我们已经学习了Checkpointer的基本用法。在长时运行工作流中，Checkpointer的价值被最大化发挥：

**第一，自动状态持久化。** 图在每个节点执行完毕后自动保存状态快照。即使进程意外终止，下次启动时可以从最近的检查点恢复，而不需要从头开始执行。

**第二，人工中断与恢复。** 通过interrupt_before和interrupt_after参数，可以在特定节点之前或之后暂停图的执行，等待人工审批后继续。这是实现"人在环中"（Human-in-the-Loop）工作流的关键机制。

```python
"""
长时运行工作流示例：带人工审批的合同审核流程
环境依赖：langchain>=1.5,<2、langgraph>=1.2,<2、python-dotenv
运行前置：已按 0.5 节配置相关环境变量
"""
from langgraph.checkpoint.memory import InMemorySaver

# 定义合同审核图的节点
def draft_contract_node(state):
    """起草合同"""
    return {"contract_draft": "合同草稿内容...", "status": "drafted"}

def legal_review_node(state):
    """法务审核（需要人工审批）"""
    # 这个节点会在执行前暂停，等待法务部门的审批
    return {"legal_approved": True, "status": "legal_reviewed"}

def finance_review_node(state):
    """财务审核（需要人工审批）"""
    return {"finance_approved": True, "status": "finance_reviewed"}

def finalize_contract_node(state):
    """最终签署"""
    return {"status": "finalized", "signed_contract": "已签署的合同"}

# 构建图
builder = StateGraph(ContractState)
builder.add_node("draft", draft_contract_node)
builder.add_node("legal_review", legal_review_node)
builder.add_node("finance_review", finance_review_node)
builder.add_node("finalize", finalize_contract_node)

builder.add_edge(START, "draft")
builder.add_edge("draft", "legal_review")
builder.add_edge("legal_review", "finance_review")
builder.add_edge("finance_review", "finalize")
builder.add_edge("finalize", END)

# 配置 Checkpointer 和中断点
checkpointer = InMemorySaver()
contract_workflow = builder.compile(
    checkpointer=checkpointer,
    # 在法务审核和财务审核之前暂停，等待人工审批
    interrupt_before=["legal_review", "finance_review"]
)

# 第一次执行：会自动在 legal_review 之前暂停
config = {"configurable": {"thread_id": "contract-001"}}
result = contract_workflow.invoke(
    {"contract_data": {"parties": ["甲方", "乙方"], "amount": 100000}},
    config=config
)
# 此时图在legal_review之前暂停

# ... 法务部门审核合同 ...

# 恢复执行：继续到下一个中断点
result = contract_workflow.invoke(None, config=config)
# 此时图在finance_review之前暂停

# ... 财务部门审核合同 ...

# 再次恢复执行：完成整个流程
result = contract_workflow.invoke(None, config=config)
# 合同审核流程完成
```

**长时运行工作流的设计要点**

**第一，幂等性设计。** 由于工作流可能在中断后重复执行某些节点（例如网络故障导致节点执行结果未能成功保存），节点的实现应该具备幂等性——相同输入多次执行应该产生相同结果。

**第二，超时机制。** 对于等待人工审批的中断点，应该设置超时机制。如果超过设定时间仍未收到审批，可以自动触发超时处理逻辑（如升级审批、自动拒绝等）。

**第三，状态版本管理。** 在长时间运行的工作流中，图的定义可能会发生版本更新。需要考虑旧版本检查点与新版本图定义之间的兼容性问题。

如图 23-16 所示，长时运行工作流在每个节点执行后由 Checkpointer 落盘；人工中断期间状态保存在检查点中，审批完成后按同一线程恢复执行，进程重启也可从最近检查点继续。

```mermaid
flowchart LR
    N1["节点执行"] --> CP["Checkpointer 保存快照"]
    CP --> W{"是否命中中断点"}
    W -->|"否"| N1
    W -->|"是"| H["人工审批等待"]
    H --> R["按线程恢复执行"]
    R --> N1
```

<p align="center"><b>图 23-16 长时运行工作流的断点续跑流程</b></p>

### 23.4.5 工作流模板与复用

在生产环境中，许多工作流具有相似的结构但不同的参数。通过**参数化图定义**和**图工厂函数**，可以将通用的工作流结构抽象为模板，在不同场景中复用。

**工作流模板的设计模式**

```python
"""
工作流模板示例：通用的"生成-审核-发布"三阶段模板
"""
from typing import Callable
from langgraph.graph import StateGraph, START, END

class GenericWorkflowTemplate:
    """通用的三阶段工作流模板"""
    
    def __init__(
        self,
        state_schema: type,
        generate_fn: Callable,
        review_fn: Callable,
        publish_fn: Callable,
        review_threshold: float = 0.8,
    ):
        self.state_schema = state_schema
        self.generate_fn = generate_fn
        self.review_fn = review_fn
        self.publish_fn = publish_fn
        self.review_threshold = review_threshold
    
    def build(self):
        """构建并编译工作流图"""
        builder = StateGraph(self.state_schema)
        
        builder.add_node("generate", self.generate_fn)
        builder.add_node("review", self.review_fn)
        builder.add_node("publish", self.publish_fn)
        
        builder.add_edge(START, "generate")
        builder.add_edge("generate", "review")
        builder.add_conditional_edges(
            "review",
            self._review_router,
            {"generate": "generate", "publish": "publish"}
        )
        builder.add_edge("publish", END)
        
        return builder.compile()
    
    def _review_router(self, state):
        """审核路由：质量达标则发布，否则重新生成"""
        if state.get("quality_score", 0) >= self.review_threshold:
            return "publish"
        if state.get("iteration_count", 0) >= 3:
            return "publish"  # 最多重试3次
        return "generate"

# 使用模板创建不同的工作流
article_workflow = GenericWorkflowTemplate(
    state_schema=ArticleState,
    generate_fn=generate_article,
    review_fn=review_article,
    publish_fn=publish_article,
    review_threshold=8.0,
).build()

code_workflow = GenericWorkflowTemplate(
    state_schema=CodeState,
    generate_fn=generate_code,
    review_fn=review_code,
    publish_fn=deploy_code,
    review_threshold=0.9,
).build()
```

这种模板化设计带来了三个核心优势：**第一，代码复用**——相同的图结构不需要重复编写；**第二，一致性保障**——所有基于同一模板的工作流具有相同的质量标准和流程规范；**第三，可维护性**——当需要修改通用逻辑时，只需修改模板一处。

工作流模板与复用的更多设计模式和最佳实践，详见第24章（LangGraph设计模式）中的"模板模式"和"工厂模式"章节。

如图 23-17 所示，通用模板固化"生成—审核—发布"的骨架与路由规则，派生出文章工作流、代码工作流等具体实例，仅替换各节点函数与阈值参数。

```mermaid
flowchart TB
    T["通用三阶段模板"] --> A["文章工作流"]
    T --> C["代码工作流"]
    T --> O["其他业务工作流"]
```

<p align="center"><b>图 23-17 工作流模板复用与派生</b></p>

---

![一图看懂：人机中断与状态恢复](../assets/knowledge/ch23-human-in-the-loop.png)

<p align="center"><b>图 23-19 人机中断与状态恢复</b></p>

## 23.5 本章小结

本章是全书的"高阶核心"，系统讲解了使用LangGraph构建智能体和多智能体系统的完整技术栈。从单Agent的精细化控制到多Agent的协作系统设计，再到高级工作流编排模式，读者已经具备了设计和实现企业级智能体系统的能力。

### 本章知识回顾

**23.1节：用LangGraph构建Agent。** 我们从AgentExecutor的"黑盒"局限出发，理解了LangGraph将Agent决策循环显式表达为有向图的设计哲学。理解了 `create_agent` 与手写 `StateGraph` 是同一抽象的不同粒度，分析了 `create_agent` 的函数签名和底层实现，掌握了手动构建增强型 Agent 图的设计模式。

**23.2节：经典Agent模式实现。** 系统实现了五种经典Agent模式：ReAct（推理-行动循环）、Reflection（反思与自我改进）、Plan-and-Execute（规划与执行分离）、Iterative Research（迭代研究）、Reflexion（深度反思）。每种模式都有其独特的适用场景和设计要点。

**23.3节：多智能体系统。** 这是本章的杀手级内容。我们深入讲解了四种多智能体架构模式：Supervisor（中心调度，类比CEO管理公司）、Swarm（对等协作，类比自治团队）、Hierarchical（层级管理，类比集团公司）、Custom（自定义拓扑）。通过两个完整实战案例（代码23-1 Supervisor多Agent、代码23-2 Swarm协作），掌握了多Agent系统的构建方法和关键设计模式。

**23.4节：高级工作流模式。** 涵盖了DAG编排与拓扑排序、动态图结构、条件子图、长时运行工作流（与Checkpointer配合的断点续跑）和工作流模板复用五种高级工作流编排技术。

### 关键概念速查表
| 概念 | 核心要点 | 深入章节 |
|------|---------|---------|
| create_agent | LangChain v1 预构建的 ReAct Agent 工厂函数，内部编译为两节点 + 一条件边的图 | 23.1.3 |
| Agent决策循环图 | model 节点 + tools 节点 + should_continue 条件边 | 23.1.2 |
| system_prompt | 注入角色定义与行为规范的系统提示词参数（旧名 prompt / state_modifier） | 23.1.3 |
| middleware | 模型调用前后的中间件钩子：before_model / after_model（替代旧 pre/post_model_hook） | 23.1.3 |
| Reflection Agent | 生成-评估-改进三阶段循环，双模型职责分离 | 23.2.2 |
| Plan-and-Execute | 规划器+执行器+重规划器，计划可审查 | 23.2.3 |
| Reflexion Agent | 跨轮反思+记忆机制+反思日志 | 23.2.5 |
| Supervisor模式 | 中心化调度，Supervisor路由到专家Agent | 23.3.2, 23.3.6 |
| Swarm模式 | 去中心化协作，handoff机制实现Agent间移交 | 23.3.3, 23.3.7 |
| Hierarchical模式 | 多层Supervisor嵌套，子图实现层级管理 | 23.3.4 |
| handoff工具 | Swarm中Agent间控制权移交的特殊工具 | 23.3.3, 23.3.7 |
| DAG编排 | 有向无环图工作流，支持扇出-汇聚和自动并行 | 23.4.1 |
| 动态图 | 运行时根据条件修改图结构或选择子图 | 23.4.2, 23.4.3 |
| 条件子图 | 根据状态条件动态选择不同的子图执行 | 23.4.3 |
| 长时运行工作流 | 与Checkpointer配合的断点续跑设计 | 23.4.4 |
| 工作流模板 | 参数化图定义和图工厂函数实现复用 | 23.4.5 |
| Agent间通信 | 共享状态通信和消息传递两种机制 | 23.3.8 |
| 冲突检测与解决 | 投票、置信度加权、仲裁三种策略 | 23.3.10 |

### 前后章节知识关联

| 本章知识点 | 前置知识来源 | 后续深入方向 |
|-----------|------------|-------------|
| Agent决策循环 | 第16章ReAct框架 | 第24章设计模式 |
| 工具调用机制 | 第13章工具开发、第17章Agent进阶 | 第25章外部系统集成 |
| StateGraph构建 | 第21章LangGraph基础 | 第22章LangGraph进阶 |
| Checkpointer断点续跑 | 第22章检查点机制 | 第26章测试与调试 |
| 多智能体协作 | 第18章LangChain多智能体 | 第44章实战项目 |
| 工作流模板 | 第24章设计模式（模板模式） | 第50-55章工程化部署 |

本章完成了从"单Agent"到"多Agent"再到"工作流编排"的三级跳，系统构建了使用LangGraph开发智能体系统的完整知识体系。

**在Agent层面**，我们掌握了 `create_agent` 的快速创建方式和手动构建 Agent 图的精细控制能力。五种经典 Agent 模式（ReAct、Reflection、Plan-and-Execute、Iterative Research、Reflexion）覆盖了从简单工具调用到深度反思的全谱应用场景。

**在多智能体层面**，四种架构模式（Supervisor、Swarm、Hierarchical、Custom）提供了从中心化到去中心化的完整组织设计空间。通过组织管理的类比——CEO管理公司、自治团队协作、集团公司层级管理——我们深刻理解了每种模式的设计哲学和适用边界。

**在工作流层面**，DAG编排、动态图、条件子图、长时运行工作流和工作流模板五种高级模式，将LangGraph的能力从Agent开发扩展到了通用的工作流编排领域。

下一章（第24章）将从这些具体模式中提炼出12种经典设计模式，形成LangGraph工作流设计的方法论体系。第44章将通过完整的企业级项目实战，展示如何将这些知识综合运用于生产环境。

如图 23-18 所示，本章知识沿"单 Agent → 多 Agent → 工作流编排"三级递进：单 Agent 层聚焦决策循环与经典模式，多 Agent 层聚焦协作拓扑，工作流层聚焦通用编排技术。

```mermaid
flowchart TB
    A["单 Agent：决策循环与经典模式"] --> B["多 Agent：协作拓扑与冲突解决"]
    B --> C["工作流编排：DAG、子图、长时运行、模板复用"]
```

<p align="center"><b>图 23-18 第 23 章知识体系总览</b></p>

---

## 23.6 常见误区与避坑指南

| 编号 | 误区 | 正确做法 |
|------|------|----------|
| 1 | 盲目使用 `create_agent`，不分析其底层图结构 | 理解底层 model/tools 两节点 + 条件边架构，在需要精细控制时手动构建 Agent 图（23.1.2 节） |
| 2 | Supervisor 使用过小的模型 | Supervisor 承担管理决策，建议选用当前旗舰级别模型，确保路由决策准确 |
| 3 | 专家Agent的能力描述过于模糊或重叠 | 每个专家的描述应明确能力边界、擅长领域和不擅长的领域，避免Supervisor路由混乱 |
| 4 | Swarm系统中未设置recursion_limit | 必须设置最大递归次数，防止Agent之间出现无限移交（乒乓效应）导致死循环 |
| 5 | 多Agent系统中所有Agent看到全部消息历史 | 控制每个Agent的上下文窗口，只传入最近N条消息或相关消息子集，避免信息过载干扰决策 |
| 6 | Reflection Agent只设置质量达标一个终止条件 | 必须同时设置最大迭代次数作为安全兜底，防止质量评分永远不达标导致无限循环 |
| 7 | 多Agent共享状态时未使用Reducer策略 | 对需要多节点并发更新的字段使用Annotated[list, operator.add]等Reducer，避免状态覆盖 |
| 8 | 长时运行工作流中节点不具备幂等性 | 由于可能从检查点恢复后重复执行，节点应设计为幂等的——相同输入产生相同输出 |
| 9 | Plan-and-Execute Agent的重规划器缺乏约束 | 重规划器应限制最大重规划次数，防止计划-执行-重规划的无限循环 |
| 10 | 直接在生产环境使用 InMemorySaver 作为 Checkpointer | InMemorySaver 仅适合开发和测试。生产环境应使用 PostgresSaver 或 RedisSaver 等持久化 Checkpointer |
