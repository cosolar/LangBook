# 第17章 Agent高级模式：工具使用与推理策略

![Agent 高级模式章节知识体系](../assets/figures/fig-17-1.webp)

<p align="center"><b>图 17-1 Agent 高级模式章节知识体系</b></p>

> **章节概述**：本章在第16章Agent基础之上，深入探索Agent在企业级应用中的高级模式与工程实践。从工具使用的深度优化到Agent与RAG的深度融合，从反思（Reflection）与规划-执行（Plan-Execute）等高级推理模式到Agent的可靠性工程，本章将系统性地讲解如何将一个"能运行"的Agent提升为"可靠、高效、可控"的生产级智能体。读完本章，读者将掌握一套完整的Agent高阶开发方法论，能够应对复杂业务场景中的工具编排、自主检索、多轮推理和输出质量保证等核心挑战。
>
> **前置知识**：第16章Agent基础（理解ReAct模式、Tool调用机制、`create_agent` 运行机制）；第13章工具系统（掌握Tool定义、@tool装饰器、BaseTool基类）；第9章RAG基础（理解检索增强生成的完整流程）
>
> **学习目标**：
> - 掌握工具选择准确性优化、多工具组合调用、并行化调用与错误恢复等工具使用深度优化策略
> - 理解Agent与RAG的四种融合模式，能够将检索能力嵌入Agent的自主决策循环
> - 深入掌握反思（Reflection）与规划-执行-反思（Plan-Execute-Reflect）等高级推理模式的原理与实现
> - 学会构建输出验证、幻觉检测、约束满足等Agent可靠性工程机制，确保生产环境的输出质量

---

## 17.1 工具使用深度优化

![工具使用的五个优化维度](../assets/figures/fig-17-2.webp)

<p align="center"><b>图 17-2 工具使用的五个优化维度</b></p>

第13章介绍了工具（Tool）的定义方式和Agent的基本调用机制。然而，在生产环境中，仅仅"让Agent能调用工具"远远不够。工具描述的细微差异会显著影响模型的工具选择准确率，多工具场景下的调用顺序和结果传递直接决定任务完成质量，而工具调用的性能和容错能力则是系统稳定运行的基石。本节从工具选择、组合编排、并行化、缓存、错误恢复，以及中间件、运行时上下文与标准内容块等维度，讲解工具使用的深度优化策略。

### 17.1.1 工具选择的准确性提升

Agent调用工具的第一步是**模型从可用工具列表中选出最合适的工具**。这一步的准确性取决于两个因素：工具描述的质量，以及工具路由策略的设计。

**工具描述编写技巧**

工具描述（Tool Description）是模型理解工具功能的唯一依据。一个模糊的描述会导致模型频繁选错工具，而一个精确的描述相当于为模型提供了一份清晰的"使用手册"。

编写高质量工具描述需要遵循三条原则：

**第一，明确说明工具的功能边界。** 不仅要说明工具"能做什么"，还要说明"不能做什么"以及"什么时候不该使用"。这种正向+反向的描述能大幅降低模型的误选率。

```python
from langchain_core.tools import tool

# 不推荐的描述——模糊、缺乏边界
@tool
def search(query: str) -> str:
    """搜索信息"""  # 描述过于简略，模型无法判断何时使用
    ...

# 推荐的描述——精确、有边界、有示例
@tool
def search_knowledge_base(query: str) -> str:
    """在企业内部知识库中搜索与技术文档、API参考和故障排查相关的信息。

    适用场景：
    - 用户询问公司内部的技术规范、编码标准
    - 用户询问特定API的用法和参数说明
    - 用户报告技术错误，需要查找已知解决方案

    不适用场景：
    - 实时新闻或天气查询（请使用 web_search 工具）
    - 数学计算或代码执行（请使用 calculator 或 code_executor 工具）

    Args:
        query: 搜索关键词，建议使用英文技术术语以获得更好的检索效果
    """
    ...
```

**第二，参数描述应包含类型约束和取值范围。** 模型的参数生成能力受限于参数描述中的约束信息。明确的类型标注和取值范围能有效减少参数格式错误。

```python
@tool
def query_database(
    table_name: str,
    conditions: str,
    limit: int = 10
) -> str:
    """查询业务数据库中的记录。

    Args:
        table_name: 目标表名，可选值：'users', 'orders', 'products', 'logs'
        conditions: SQL WHERE子句条件，例如 "status = 'active' AND created_at >= '<起始日期>'"
        limit: 返回记录数上限，范围1-100，默认10
    """
    ...
```

**第三，为相似工具提供区分性描述。** 当工具列表中存在功能相近的工具时，必须在描述中清晰地说明它们的差异点，否则模型几乎无法正确区分。

```python
@tool
def search_internal_docs(query: str) -> str:
    """搜索公司内部技术文档和设计文档。适用于查找技术规范、架构设计、
    编码标准等内部知识。返回的是Markdown格式的文档片段。
    与 search_external 的区别：本工具仅检索公司内部Confluence和Notion中的文档。"""
    ...

@tool
def search_external(query: str) -> str:
    """搜索互联网上的公开信息。适用于查找开源项目文档、技术博客、
    Stack Overflow讨论等外部资源。返回的是网页摘要和链接。
    与 search_internal_docs 的区别：本工具检索的是互联网公开信息，不包含公司内部文档。"""
    ...
```

**工具路由策略**

当可用工具数量较多时（超过10个），模型在一次决策中从大量工具中准确选择的概率会显著下降。**工具路由（Tool Routing）** 策略通过引入一层前置分类，将工具选择问题分解为两个更简单的子问题：先选类别，再在类别中选工具。

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal

# 定义Agent状态
class RouterState(TypedDict):
    question: str           # 用户问题
    tool_category: str      # 工具类别
    tool_result: str        # 工具执行结果
    final_answer: str       # 最终回答

# 模型名从环境变量 OPENAI_MODEL 读取，配置见 0.5 节
model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

# 工具类别定义——将工具按领域分组
TOOL_CATEGORIES = {
    "data_query": {
        "description": "数据查询类：查询数据库、检索记录、统计数据",
        "tools": [query_database, get_statistics, export_report]
    },
    "knowledge_search": {
        "description": "知识检索类：搜索文档、查找FAQ、检索知识库",
        "tools": [search_internal_docs, search_external, search_faq]
    },
    "action_execution": {
        "description": "操作执行类：创建工单、发送通知、修改配置",
        "tools": [create_ticket, send_notification, update_config]
    }
}

def router_node(state: RouterState) -> dict:
    """路由节点：根据问题分类选择工具类别"""
    categories_desc = "\n".join(
        f"- {k}: {v['description']}" for k, v in TOOL_CATEGORIES.items()
    )
    response = model.invoke([
        SystemMessage(content=f"你是一个工具路由分类器。根据用户问题，从以下类别中选择最合适的一个。只返回类别名称，不要返回其他内容。\n\n可选类别：\n{categories_desc}"),
        HumanMessage(content=state["question"])
    ])
    # 从模型输出中提取类别名称
    category = response.content.strip().lower()
    # 确保返回的是有效类别
    if category not in TOOL_CATEGORIES:
        category = "knowledge_search"  # 默认降级到知识检索
    return {"tool_category": category}

def route_to_tools(state: RouterState) -> Literal["data_query", "knowledge_search", "action_execution"]:
    """条件边路由函数：根据分类结果路由到对应的工具节点"""
    return state["tool_category"]
```

工具路由策略的核心价值在于**将一次高难度的N选1决策拆解为两次低难度的决策**：第一次从3-5个类别中选择（路由节点），第二次从该类别的3-5个工具中选择（工具节点）。这种分治策略在工具数量较多时效果尤为显著。

```mermaid
flowchart TD
    Q["用户问题"] --> R["路由节点：分类工具类别"]
    R --> C1["数据查询类工具组"]
    R --> C2["知识检索类工具组"]
    R --> C3["操作执行类工具组"]
    C1 --> T1["组内选择具体工具"]
    C2 --> T2["组内选择具体工具"]
    C3 --> T3["组内选择具体工具"]
```

<p align="center"><b>图 17-3 工具路由策略流程</b></p>

### 17.1.2 多工具组合调用策略

许多复杂任务需要**组合调用多个工具**才能完成。例如，回答"最近一周销量最高的产品的评价如何？"这个问题，需要先查询数据库获取产品ID，再检索该产品的评价信息。这就涉及多工具之间的编排和结果传递。

**串行工具链**

串行工具链（Sequential Tool Chain）是最常见的多工具组合模式——前一个工具的输出作为后一个工具的输入，形成一条工具调用链。

```python
from langchain_core.tools import tool
from typing import Annotated
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

@tool
def get_product_id(product_name: str) -> str:
    """根据产品名称查询产品ID"""
    # 模拟数据库查询
    product_db = {"智能手表Pro": "P-1001", "无线耳机X": "P-1002"}
    return product_db.get(product_name, "未找到该产品")

@tool
def get_product_reviews(product_id: str) -> str:
    """根据产品ID获取用户评价"""
    # 模拟评价数据
    reviews_db = {
        "P-1001": "好评率98%。用户反馈：续航优秀，屏幕清晰，佩戴舒适。",
        "P-1002": "好评率95%。用户反馈：音质出色，降噪效果好，续航一般。"
    }
    return reviews_db.get(product_id, "未找到该产品的评价")

# 在Agent状态中追踪工具调用链
class ChainState(TypedDict):
    question: str
    messages: list
    intermediate_results: Annotated[list, lambda a, b: a + b]  # 追加模式
```

在实际的Agent运行中，模型通常会自主地按顺序调用这些工具。但更可靠的做法是在工作流中**显式定义工具链的执行顺序**，避免模型跳过中间步骤：

```python
def execute_tool_chain(question: str) -> dict:
    """执行串行工具链，确保每一步都按顺序执行"""
    # 第一步：从问题中提取产品名称并查询ID
    product_id_result = get_product_id.invoke({"product_name": "智能手表Pro"})

    # 第二步：将第一步的结果作为输入，查询评价
    reviews_result = get_product_reviews.invoke({"product_id": product_id_result})

    return {
        "product_id": product_id_result,
        "reviews": reviews_result
    }
```

**工具结果传递与上下文积累**

在多工具调用场景中，每一步的工具结果都需要累积到Agent的上下文中，供后续决策参考。LangGraph的状态管理机制天然支持这种"上下文积累"模式：

```python
from typing import TypedDict, Annotated
import operator

class ToolChainState(TypedDict):
    """多工具链的共享状态"""
    question: str
    messages: Annotated[list, operator.add]     # 消息自动追加
    tool_results: Annotated[list, operator.add]  # 工具结果自动追加
    step_count: int                              # 当前步骤计数

def tool_execution_node(state: ToolChainState) -> dict:
    """工具执行节点：执行工具并将结果追加到状态中"""
    # 获取最后一条AI消息中的工具调用请求
    last_ai_message = state["messages"][-1]
    tool_results = []

    if hasattr(last_ai_message, 'tool_calls'):
        for tool_call in last_ai_message.tool_calls:
            # 根据名称查找并执行工具
            result = execute_tool_by_name(
                tool_call["name"],
                tool_call["args"]
            )
            # 构造ToolMessage，关联工具调用ID
            tool_msg = ToolMessage(
                content=result,
                tool_call_id=tool_call["id"]
            )
            tool_results.append(tool_msg)

    return {
        "messages": tool_results,
        "tool_results": [r.content for r in tool_results],
        "step_count": state.get("step_count", 0) + 1
    }
```

这种设计确保了每一步工具调用的结果都会作为ToolMessage追加到消息列表中，模型在下一步决策时能够"看到"所有历史工具调用的结果，做出更准确的判断。

### 17.1.3 工具调用的并行化

当多个工具调用之间**没有数据依赖关系**时，可以并行执行以显著降低总延迟。例如，同时查询产品价格和产品评价，两个查询互不依赖，完全可以并行。

**利用parallel_tool_calls实现模型级并行**

主流的大模型（当前 GPT-5 系列、Claude Sonnet 4.x）支持在单次响应中返回多个工具调用请求。LangChain通过`parallel_tool_calls`参数控制这一行为：

```python
import os

from langchain_openai import ChatOpenAI

# 启用并行工具调用——模型可以在一次响应中请求调用多个工具
model_with_parallel = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    temperature=0
).bind_tools(
    tools=[get_product_price, get_product_reviews, get_product_specs],
    parallel_tool_calls=True  # 允许模型在一次响应中返回多个工具调用
)

# 禁用并行工具调用——模型每次只能请求调用一个工具
model_sequential = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    temperature=0
).bind_tools(
    tools=tools,
    parallel_tool_calls=False  # 强制模型每次只选择一个工具
)
```

**在LangGraph中实现工具并行执行**

当模型返回多个工具调用请求后，可以使用asyncio并行执行这些工具：

```python
import asyncio
from langchain_core.messages import ToolMessage

async def execute_tools_parallel(tool_calls: list, tools_dict: dict) -> list:
    """并行执行多个独立的工具调用

    Args:
        tool_calls: 模型返回的工具调用请求列表
        tools_dict: 工具名称到工具实例的映射字典

    Returns:
        ToolMessage列表，每个消息关联对应的工具调用ID
    """
    async def execute_single(tool_call):
        """执行单个工具调用"""
        tool = tools_dict[tool_call["name"]]
        # 使用ainvoke进行异步调用
        result = await tool.ainvoke(tool_call["args"])
        return ToolMessage(
            content=str(result),
            tool_call_id=tool_call["id"]
        )

    # 使用asyncio.gather并行执行所有工具调用
    results = await asyncio.gather(
        *[execute_single(tc) for tc in tool_calls],
        return_exceptions=True  # 单个工具失败不影响其他工具
    )

    # 处理可能的异常结果
    tool_messages = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            # 工具执行失败时，返回错误信息而非抛出异常
            tool_messages.append(ToolMessage(
                content=f"工具执行失败: {str(result)}",
                tool_call_id=tool_calls[i]["id"]
            ))
        else:
            tool_messages.append(result)

    return tool_messages
```

在LangGraph的工作流中，并行工具执行节点的使用方式如下：

```python
async def parallel_tool_node(state: AgentState) -> dict:
    """并行工具执行节点：同时执行模型请求的所有工具调用"""
    last_message = state["messages"][-1]

    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        # 并行执行所有工具调用
        tool_messages = await execute_tools_parallel(
            tool_calls=last_message.tool_calls,
            tools_dict={t.name: t for t in all_tools}
        )
        return {"messages": tool_messages}

    return {"messages": []}
```

**性能对比：串行 vs 并行**

假设有三个独立工具，每个工具的调用延迟约为500ms。串行执行的总延迟为1500ms，而并行执行的总延迟约为500ms（取决于最慢的那个工具），性能提升接近3倍。在实际生产环境中，工具调用往往涉及网络I/O（数据库查询、API调用），并行化的收益更加显著。

```mermaid
flowchart LR
    subgraph S["串行执行：总延迟 ≈ 三者之和"]
        S1["工具A 500ms"] --> S2["工具B 500ms"] --> S3["工具C 500ms"]
    end
    subgraph P["并行执行：总延迟 ≈ 最慢工具"]
        P1["工具A 500ms"]
        P2["工具B 500ms"]
        P3["工具C 500ms"]
    end
```

<p align="center"><b>图 17-4 串行与并行工具调用的延迟对比</b></p>

如图 17-4 所示，无数据依赖的工具并行后，总延迟从三者之和收敛到最慢工具的耗时。

### 17.1.4 工具结果的缓存与复用

当Agent频繁调用相同的工具并使用相似的参数时，**缓存（Caching）** 工具调用结果可以显著减少重复计算和API调用的成本。工具结果缓存分为两种策略：精确缓存和语义缓存。

**精确缓存**

精确缓存（Exact Caching）基于工具名称和参数的精确匹配。当完全相同的工具调用再次发生时，直接返回缓存结果：

```python
import hashlib
import json
from functools import lru_cache
from datetime import datetime, timedelta

class ToolResultCache:
    """工具结果精确缓存器"""

    def __init__(self, ttl_seconds: int = 3600, max_size: int = 1000):
        """
        Args:
            ttl_seconds: 缓存过期时间（秒），默认1小时
            max_size: 最大缓存条目数
        """
        self._cache: dict[str, tuple[str, datetime]] = {}
        self._ttl = timedelta(seconds=ttl_seconds)
        self._max_size = max_size

    def _make_key(self, tool_name: str, args: dict) -> str:
        """生成缓存键：工具名称 + 参数的哈希值"""
        # 对参数进行规范化排序，确保相同参数生成相同的键
        normalized = json.dumps(args, sort_keys=True, ensure_ascii=False)
        raw_key = f"{tool_name}:{normalized}"
        return hashlib.sha256(raw_key.encode()).hexdigest()

    def get(self, tool_name: str, args: dict) -> str | None:
        """查询缓存，返回未过期的缓存结果，不存在则返回None"""
        key = self._make_key(tool_name, args)
        if key in self._cache:
            result, timestamp = self._cache[key]
            if datetime.now() - timestamp < self._ttl:
                return result  # 缓存命中且未过期
            else:
                del self._cache[key]  # 缓存已过期，删除
        return None

    def put(self, tool_name: str, args: dict, result: str):
        """将工具调用结果存入缓存"""
        if len(self._cache) >= self._max_size:
            # 淘汰最早插入的条目（FIFO策略）
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
        key = self._make_key(tool_name, args)
        self._cache[key] = (result, datetime.now())

# 使用示例
cache = ToolResultCache(ttl_seconds=3600)

def cached_tool_execution(tool_name: str, args: dict, tool_func) -> str:
    """带缓存的工具执行"""
    # 先查缓存
    cached_result = cache.get(tool_name, args)
    if cached_result is not None:
        print(f"[缓存命中] {tool_name}")
        return cached_result

    # 缓存未命中，执行工具
    result = tool_func(args)
    cache.put(tool_name, args, result)
    return result
```

**语义缓存**

语义缓存（Semantic Caching）是一种更智能的策略——当新的工具调用参数与历史调用在语义上相似（而非精确相同）时，复用历史结果。这种策略特别适用于搜索类工具：查询"Python列表排序方法"和"Python中如何对list进行排序"语义相同，可以复用结果。

```python
import numpy as np
from langchain_openai import OpenAIEmbeddings

class SemanticToolCache:
    """基于语义相似度的工具结果缓存"""

    def __init__(self, similarity_threshold: float = 0.92, ttl_seconds: int = 3600):
        """
        Args:
            similarity_threshold: 语义相似度阈值，高于此值时命中缓存
            ttl_seconds: 缓存过期时间（秒）
        """
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.threshold = similarity_threshold
        self._cache: list[dict] = []  # 存储缓存条目
        self._ttl = timedelta(seconds=ttl_seconds)

    def _cosine_similarity(self, vec_a: list[float], vec_b: list[float]) -> float:
        """计算两个向量的余弦相似度"""
        a = np.array(vec_a)
        b = np.array(vec_b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def get(self, tool_name: str, query: str) -> str | None:
        """语义查询缓存：找到与当前查询最相似的历史结果"""
        query_embedding = self.embeddings.embed_query(query)

        best_match = None
        best_similarity = 0.0

        for entry in self._cache:
            # 只匹配相同工具的缓存
            if entry["tool_name"] != tool_name:
                continue
            # 检查是否过期
            if datetime.now() - entry["timestamp"] > self._ttl:
                continue

            similarity = self._cosine_similarity(query_embedding, entry["embedding"])
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = entry

        # 如果最佳匹配的相似度超过阈值，返回缓存结果
        if best_match and best_similarity >= self.threshold:
            print(f"[语义缓存命中] {tool_name}, 相似度: {best_similarity:.3f}")
            return best_match["result"]

        return None

    def put(self, tool_name: str, query: str, result: str):
        """存入缓存，同时计算并保存查询的嵌入向量"""
        embedding = self.embeddings.embed_query(query)
        self._cache.append({
            "tool_name": tool_name,
            "query": query,
            "embedding": embedding,
            "result": result,
            "timestamp": datetime.now()
        })
```

语义缓存的核心权衡是**精度与召回的平衡**。阈值设得太高（如0.98），缓存命中率极低，形同虚设；阈值设得太低（如0.7），可能命中不相关的缓存，导致Agent使用过时或不准确的信息。经验值通常在0.88-0.95之间，需要根据具体场景调优。

### 17.1.5 工具调用的错误恢复与降级

在生产环境中，工具调用可能因为网络超时、服务端错误、参数格式异常等各种原因失败。一个健壮的Agent必须具备**错误恢复（Error Recovery）** 和**降级（Fallback）** 能力，确保单个工具的失败不会导致整个任务的中断。

**三级错误恢复策略**

工具调用的错误恢复可以分为三个层级，按照成本从低到高依次尝试：

```python
import time
from typing import Callable, Any

class ToolErrorRecovery:
    """工具调用错误恢复管理器——实现三级恢复策略"""

    def __init__(self, max_retries: int = 3, backoff_factor: float = 1.0):
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor

    def execute_with_recovery(
        self,
        tool_func: Callable,
        args: dict,
        fallback_tools: list[Callable] | None = None,
        model=None,
        error_context: str = ""
    ) -> str:
        """带三级恢复策略的工具执行

        第一级：重试（Retry）——针对瞬时故障（网络抖动、限流）
        第二级：降级（Fallback）——切换到功能相近的备用工具
        第三级：错误反馈（Error Feedback）——将错误信息反馈给模型，让模型自行调整
        """
        # === 第一级：指数退避重试 ===
        last_error = None
        for attempt in range(self.max_retries):
            try:
                result = tool_func(args)
                return result
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    # 指数退避：1s, 2s, 4s...
                    wait_time = self.backoff_factor * (2 ** attempt)
                    print(f"[重试] 第{attempt + 1}次失败，{wait_time}s后重试: {e}")
                    time.sleep(wait_time)

        # === 第二级：降级工具 ===
        if fallback_tools:
            for fallback_tool in fallback_tools:
                try:
                    print(f"[降级] 主工具失败，尝试降级工具: {fallback_tool.name}")
                    result = fallback_tool.invoke(args)
                    return result
                except Exception as fallback_error:
                    print(f"[降级失败] {fallback_tool.name}: {fallback_error}")
                    continue

        # === 第三级：错误反馈给模型 ===
        error_message = (
            f"工具 {tool_func.__name__} 调用失败（已重试{self.max_retries}次）。"
            f"错误信息：{str(last_error)}。"
            f"上下文：{error_context}。"
            f"请根据错误信息调整参数或选择其他工具。"
        )
        return error_message

# 使用示例
recovery = ToolErrorRecovery(max_retries=3, backoff_factor=1.0)

# 定义主工具和降级工具
@tool
def search_web_realtime(query: str) -> str:
    """实时搜索互联网（需要网络连接）"""
    raise ConnectionError("网络超时")

@tool
def search_web_cached(query: str) -> str:
    """从本地缓存中搜索（降级方案，数据可能不是最新的）"""
    cached_data = {
        "python": "Python 支持类型参数语法与改进的错误信息...",
        "langchain": "LangChain 1.x 提供 create_agent 与中间件机制..."
    }
    for key, value in cached_data.items():
        if key.lower() in query.lower():
            return value
    return "缓存中未找到相关信息"

# 执行带恢复的工具调用
result = recovery.execute_with_recovery(
    tool_func=search_web_realtime,
    args={"query": "Python最新版本"},
    fallback_tools=[search_web_cached]
)
# 执行流程：search_web_realtime失败 -> 重试3次 -> 降级到search_web_cached
```

**将错误信息反馈给模型**

第三级恢复策略的核心思想是：**将错误信息作为ToolMessage反馈给模型**，让模型自主判断如何应对。模型可能会调整参数后重试、选择另一个工具、或者向用户说明无法完成任务。

```python
def tool_node_with_error_handling(state: AgentState) -> dict:
    """带错误处理的工具执行节点"""
    last_message = state["messages"][-1]
    tool_messages = []

    if hasattr(last_message, 'tool_calls'):
        for tool_call in last_message.tool_calls:
            try:
                tool = tools_dict[tool_call["name"]]
                result = tool.invoke(tool_call["args"])
                tool_messages.append(ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                ))
            except Exception as e:
                # 将错误信息作为ToolMessage返回给模型
                # 模型将看到这条错误信息并自主决定下一步
                error_content = (
                    f"工具 {tool_call['name']} 执行失败。"
                    f"错误类型: {type(e).__name__}。"
                    f"错误详情: {str(e)}。"
                    f"请根据错误信息决定下一步操作："
                    f"1) 调整参数后重试；2) 使用其他工具；3) 告知用户无法完成。"
                )
                tool_messages.append(ToolMessage(
                    content=error_content,
                    tool_call_id=tool_call["id"]
                ))

    return {"messages": tool_messages}
```

这种设计的关键优势在于**让模型参与到错误恢复决策中**。模型拥有全局上下文信息（用户问题、之前的工具调用历史），在某些情况下比硬编码的降级策略更灵活——比如模型可能判断出参数有误并自动修正，或者认为当前信息已经足够直接回答用户而不再依赖工具。

```mermaid
flowchart TD
    F["工具调用失败"] --> L1["第一级：指数退避重试"]
    L1 --> Q1{"重试后是否成功？"}
    Q1 -->|"成功"| OK["返回结果"]
    Q1 -->|"仍失败"| L2["第二级：切换备用降级工具"]
    L2 --> Q2{"降级后是否成功？"}
    Q2 -->|"成功"| OK
    Q2 -->|"仍失败"| L3["第三级：错误信息回填为 ToolMessage，交由模型决策"]
```

<p align="center"><b>图 17-5 工具调用三级错误恢复流程</b></p>

如图 17-5 所示，三级恢复按成本从低到高递进：先重试瞬时故障，再切换备用工具，最后把错误交回模型自主应对。

### 17.1.6 进阶中间件：脱敏、审批与调用限额

中间件的定位、生命周期钩子与执行顺序已在 16.5.6 节讲解。本节展开另外三类生产环境常用的预置中间件：敏感信息脱敏、人工审批与调用限额。

**`PIIMiddleware`：输入/输出脱敏**

`PIIMiddleware` 在消息进入模型之前和模型产出之后对个人身份信息（PII）做处理，避免邮箱、信用卡号、手机号等敏感信息随工具调用或模型请求泄露。脱敏策略按信息类型配置，常用三种：

- `redact`：直接移除敏感片段，替换为占位标记；
- `mask`：保留部分特征（如卡号只留末四位，中间打星号）；
- `hash`：对敏感值做单向哈希，便于在不暴露原文的前提下做关联比对。

内置类型包含 `email`、`credit_card`、`ip`、`mac_address`、`url` 等；未覆盖的类型（如自定义手机号规则）可通过 `detector=` 传入正则或检测函数。

```python
"""
PIIMiddleware 脱敏示例：邮箱 redact、信用卡号 mask、手机号（正则自定义类型）hash
模型名从环境变量 OPENAI_MODEL 读取，配置见 0.5 节
"""
import os
import re

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

pii_middleware = [
    # 邮箱直接移除（输入与输出都检查）
    PIIMiddleware("email", strategy="redact", apply_to_input=True, apply_to_output=True),
    # 信用卡号部分打码
    PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
    # 手机号属于自定义类型：用正则识别后单向哈希
    PIIMiddleware(
        "phone",
        detector=re.compile(r"\+?\d{1,3}[\s.-]?\d{3,4}[\s.-]?\d{4}"),
        strategy="hash",
    ),
]

agent = create_agent(model=llm, tools=tools, middleware=pii_middleware)
```

- **适用场景**：面向终端用户的对话助手、客服与工单系统，输入和输出都需要过合规检查；需要在日志与工具参数中避免留存明文敏感信息。
- **不适用场景**：业务本身要求原样返回证件号、手机号等完整信息（脱敏会破坏功能）；内部可信环境且已有专门的数据网关做脱敏。

**`ModelCallLimitMiddleware` 与 `ToolCallLimitMiddleware`：调用限额防死循环**

长循环或工具反复失败重试时，Agent 可能持续调用模型或工具直到耗尽配额。两类限额中间件分别从模型调用次数和工具调用次数两个维度设上限，超出后中断循环并上交当前结果：

```python
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)

agent = create_agent(
    model=llm,
    tools=tools,
    middleware=[
        # 模型调用：单轮最多 15 次、整条会话最多 30 次，超限后优雅收尾
        ModelCallLimitMiddleware(thread_limit=30, run_limit=15, exit_behavior="end"),
        # 工具调用：单轮最多 20 次、整条会话最多 40 次，超限用错误消息拦截并交还模型决策
        ToolCallLimitMiddleware(thread_limit=40, run_limit=20, exit_behavior="continue"),
    ],
)
```

- **适用场景**：容易陷入"调用失败—重试—再失败"循环的工具链；需要按单轮任务封顶模型与工具开销的生产服务；与 `recursion_limit` 形成双重保险。
- **不适用场景**：需要长程自主规划、单任务天然需要大量工具调用的研究型任务（此时应上调限额，或按任务类型区分限额策略）；仅做本地一次性调试且观察完整循环轨迹时。

人工审批中间件 `HumanInTheLoopMiddleware` 的完整写法见 16.5.2 节，此处不再重复。

### 17.1.7 运行时上下文：`context_schema` 与 `context` 传参

Agent 运行时常需要携带一批与单次会话相关的业务参数——当前用户、部门、权限等级、租户标识等。早期写法是把这些参数塞进 `config["configurable"]`，没有类型约束，工具和中间件只能靠字典键名读取，容易写错且难以调试。v1 提供了声明式的运行时上下文机制：用 `context_schema=` 声明上下文结构，调用时通过 `context=` 传入，工具与中间件从 `runtime.context` 中读取。

```python
"""
运行时上下文示例：声明上下文结构并在 invoke 时传入
模型名从环境变量 OPENAI_MODEL 读取，配置见 0.5 节
"""
import os

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

class AppContext(BaseModel):
    """单次任务的运行时上下文"""
    user_id: str
    department: str
    access_level: int = Field(ge=1, le=5, description="权限等级 1-5")

agent = create_agent(
    model=llm,
    tools=tools,
    context_schema=AppContext,
)

result = agent.invoke(
    {"messages": [("human", "查询我所在部门的销售报表")]},
    context=AppContext(user_id="u-1001", department="销售部", access_level=3),
)
```

工具或中间件内部通过运行时对象读取上下文（例如校验 `runtime.context.access_level` 是否满足工具所需权限）。需要注意区分两类传参：**运行时上下文**走 `context=`，承载业务参数；**会话记忆**仍走 `config={"configurable": {"thread_id": ...}}`，用于区分多轮会话线程。

- **适用场景**：多租户、多角色的业务 Agent；工具需要按用户身份/权限做差异化处理；希望上下文结构有类型校验、可在代码中补全与复查。
- **不适用场景**：无业务身份区分的纯演示任务；参数只是模型提示词的一部分、不被工具或中间件消费时，直接放入系统提示词即可。

### 17.1.8 标准内容块：`content_blocks` 跨厂商统一读取消息

不同厂商对模型输出的组织方式存在差异：文本、推理过程、工具调用在各家消息结构中的字段名和嵌套层级并不一致。v1 把消息内容抽象为统一的 **内容块（content blocks）** 结构，按块类型读取，业务代码不直接绑定某一厂商的消息字段。

```python
"""
content_blocks 标准内容块读取示例
遍历消息中的文本块、推理块与工具调用块，跨厂商保持一致读法
"""

result = agent.invoke({"messages": [("human", "分析这份数据并给出结论")]})

for msg in result["messages"]:
    for block in getattr(msg, "content_blocks", []) or []:
        if block["type"] == "text":
            # 文本块：常规自然语言内容
            print("文本:", block.get("text"))
        elif block["type"] == "reasoning":
            # 推理块：模型的思考过程（支持推理的厂商返回）
            print("推理:", block.get("reasoning"))
        elif block["type"] == "tool_call":
            # 工具调用块：工具名与结构化参数
            print("工具:", block.get("name"), block.get("args"))
```

- **适用场景**：需要同时接入多家厂商模型、统一做日志审计或后处理的系统；需要把推理过程单独提取展示或评估；解析工具调用块时希望屏蔽厂商字段差异。
- **不适用场景**：只使用单一厂商、且业务只需读取最终纯文本回答，直接访问消息 `content` 即可；早期不返回标准内容块的模型适配器上，需回退到 `content` 字段解析。

---

## 17.2 Agent与RAG的深度融合

```mermaid
flowchart TB
    subgraph R1["检索即工具"]
        A1["检索器封装为 Tool"]
        A2["Agent 按需自主调用"]
    end
    subgraph R2["多知识库路由"]
        B1["模型按问题选择目标知识库"]
    end
    subgraph R3["查询改写检索"]
        C1["自主生成优化后的检索查询"]
    end
    subgraph R4["自主评估闭环"]
        D1["评估结果充分性"]
        D2["不足则改写并二次检索"]
    end
```

<p align="center"><b>图 17-6 Agent 与 RAG 四种融合模式</b></p>

第9章讲解了RAG的基础流程——"检索→增强→生成"的线性管道。然而，在企业级应用中，RAG的需求远不止"对每个问题检索一次"那么简单。Agent的引入为RAG带来了质的飞跃：Agent可以**自主决定是否检索、检索什么、从哪个知识库检索、检索结果是否充分**。本节将深入讲解Agent与RAG的四种融合模式。

### 17.2.1 RAG作为Agent工具：检索即工具

最直接的融合方式是将检索器（Retriever）封装为Agent可调用的工具。这样，Agent在推理过程中可以像调用其他工具一样，按需调用检索能力。

```python
"""
代码17-1：将Retriever封装为Agent工具并构建RAG Agent
环境依赖：pip install -r requirements.txt
          （langchain>=1.5,<2；langgraph>=1.2.24,<2；langchain-openai；
            langchain-community；faiss-cpu；python-dotenv）
运行前置：已配置 OPENAI_API_KEY 与 OPENAI_MODEL 环境变量（见 0.5 节），
          已构建FAISS向量索引
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from typing import TypedDict, Annotated
import operator

load_dotenv()

# ========== 第一步：构建向量存储（模拟企业知识库） ==========

# 创建模拟的企业知识文档
documents = [
    Document(
        page_content="Runnable 协议自 LangChain v0.1 起就是框架的统一调用抽象，"
                     "LCEL 在 v0.2 成型；所有组件都实现 invoke()、stream()、batch() 方法，"
                     "v1 在此基础上把 Agent 入口统一到 create_agent。",
        metadata={"source": "LangChain更新日志", "category": "framework"}
    ),
    Document(
        page_content="公司请假制度：3天以内的请假由直属经理审批，"
                     "3-7天需要部门总监审批，7天以上需要VP审批。"
                     "所有请假申请必须通过HR系统提交。",
        metadata={"source": "HR制度手册", "category": "hr_policy"}
    ),
    Document(
        page_content="生产环境服务器配置：主服务器为64核128GB内存，"
                     "部署在阿里云华东2区。数据库为RDS MySQL 8.0，"
                     "配备32核64GB内存和2TB SSD存储。",
        metadata={"source": "运维文档", "category": "infrastructure"}
    ),
    Document(
        page_content="Python 支持类型参数语法（Type Parameter Syntax），"
                     "支持泛型函数和泛型类的更简洁定义方式。"
                     "同时改进了f-string的解析性能。",
        metadata={"source": "Python官方文档", "category": "tech_reference"}
    )
]

# 构建FAISS向量索引
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ========== 第二步：将Retriever封装为Tool ==========

@tool
def search_knowledge_base(query: str) -> str:
    """在企业知识库中搜索相关文档。

    适用场景：当需要查找公司内部制度、技术文档、产品规范等信息时使用。
    返回与查询最相关的文档片段。

    Args:
        query: 搜索查询语句，建议使用陈述句而非疑问句以获得更好的检索效果
    """
    docs = retriever.invoke(query)
    if not docs:
        return "未找到相关文档。"

    # 将检索结果格式化为带来源信息的文本
    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知来源")
        results.append(f"[文档{i}] (来源: {source})\n{doc.page_content}")

    return "\n\n".join(results)

@tool
def get_current_time() -> str:
    """获取当前系统时间。适用于需要时间相关判断的场景。"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ========== 第三步：构建RAG Agent ==========

# 定义Agent状态
class RAGAgentState(TypedDict):
    messages: Annotated[list, operator.add]

# 初始化模型并绑定工具（模型名从环境变量 OPENAI_MODEL 读取）
model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
tools = [search_knowledge_base, get_current_time]
model_with_tools = model.bind_tools(tools)

def agent_node(state: RAGAgentState) -> dict:
    """Agent决策节点：决定是调用工具还是直接回答"""
    system_prompt = SystemMessage(content=(
        "你是一个企业内部助手，可以查询公司知识库获取准确信息。"
        "当用户的问题涉及公司内部信息时，请使用search_knowledge_base工具查询。"
        "当回答不需要查询时，直接回答即可。"
        "始终基于检索到的文档内容回答，不要编造信息。"
    ))
    response = model_with_tools.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

def should_continue(state: RAGAgentState) -> str:
    """条件边：判断Agent是否应该继续调用工具"""
    last_message = state["messages"][-1]
    # 如果模型请求调用工具，继续执行工具节点
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "tools"
    # 否则，Agent已给出最终回答，结束
    return "end"

# 构建LangGraph工作流
builder = StateGraph(RAGAgentState)

# 添加节点
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

# 添加边
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {
    "tools": "tools",
    "end": END
})
builder.add_edge("tools", "agent")  # 工具执行后返回Agent节点继续推理

# 编译图
rag_agent = builder.compile()

# ========== 第四步：运行Agent ==========

# 测试用例：需要检索知识库的问题
result = rag_agent.invoke({
    "messages": [HumanMessage(content="请假5天需要谁审批？")]
})

# 打印最终回答
final_message = result["messages"][-1]
print(f"Agent回答：{final_message.content}")
# 预期输出：Agent会调用search_knowledge_base工具检索请假制度，
# 然后基于检索结果回答"5天请假需要部门总监审批"
```

这段代码展示了Agent与RAG融合的基本模式。与第9章的线性RAG管道相比，这种模式的核心优势在于**Agent拥有检索决策权**——它会根据用户问题的性质自主判断是否需要检索，而不是对每个问题都机械地执行一次检索。

### 17.2.2 多知识库路由Agent

企业中通常存在多个独立的知识库——技术文档库、HR政策库、产品手册库、客户案例库等。不同问题需要从不同知识库中检索信息。**多知识库路由Agent**通过让模型自主选择目标知识库，实现精准的检索定向。

```python
from typing import Literal

# 构建多个独立的知识库
tech_vectorstore = FAISS.from_documents(
    [doc for doc in documents if doc.metadata.get("category") == "tech_reference"],
    embeddings
)
hr_vectorstore = FAISS.from_documents(
    [doc for doc in documents if doc.metadata.get("category") == "hr_policy"],
    embeddings
)
infra_vectorstore = FAISS.from_documents(
    [doc for doc in documents if doc.metadata.get("category") == "infrastructure"],
    embeddings
)

# 为每个知识库创建独立的检索工具
@tool
def search_tech_docs(query: str) -> str:
    """搜索技术文档库：包含编程语言参考、框架文档、技术规范等。
    适用于技术问题、API查询、编码规范相关的检索。"""
    docs = tech_vectorstore.as_retriever(search_kwargs={"k": 3}).invoke(query)
    return _format_docs(docs, "技术文档")

@tool
def search_hr_policy(query: str) -> str:
    """搜索HR政策库：包含请假制度、报销规范、考勤管理等人事政策。
    适用于公司制度、福利待遇、行政审批相关的检索。"""
    docs = hr_vectorstore.as_retriever(search_kwargs={"k": 3}).invoke(query)
    return _format_docs(docs, "HR政策")

@tool
def search_infra_docs(query: str) -> str:
    """搜索基础设施文档库：包含服务器配置、网络架构、部署方案等。
    适用于运维问题、服务器配置、部署相关的检索。"""
    docs = infra_vectorstore.as_retriever(search_kwargs={"k": 3}).invoke(query)
    return _format_docs(docs, "基础设施")

def _format_docs(docs: list[Document], source_label: str) -> str:
    """统一的文档格式化函数"""
    if not docs:
        return f"在{source_label}库中未找到相关文档。"
    results = []
    for i, doc in enumerate(docs, 1):
        results.append(f"[{source_label}-{i}] {doc.page_content}")
    return "\n\n".join(results)

# 将多个知识库工具绑定给模型
multi_kb_tools = [search_tech_docs, search_hr_policy, search_infra_docs]
multi_kb_model = model.bind_tools(multi_kb_tools)
```

多知识库路由的关键优势在于**工具的区分性描述引导模型做出正确的知识库选择**。当用户问"服务器内存多大"时，模型会读取三个工具的描述，判断`search_infra_docs`最合适，从而精准地检索基础设施文档库，而不是在技术文档库中做无意义的检索。

```mermaid
flowchart TD
    Q["用户问题"] --> A["Agent 模型"]
    A --> D{"按工具描述选择知识库"}
    D --> T1["技术文档库检索工具"]
    D --> T2["HR 政策库检索工具"]
    D --> T3["基础设施库检索工具"]
    T1 --> R["汇总检索片段"]
    T2 --> R
    T3 --> R
    R --> A
```

<p align="center"><b>图 17-7 多知识库路由 Agent 架构</b></p>

如图 17-7 所示，模型依据各检索工具的区分性描述，把问题定向到对应知识库，避免跨库无意义检索。

### 17.2.3 自主检索决策：何时检索、检索什么

在更高级的融合模式中，Agent不仅决定"是否检索"，还决定"检索什么"——Agent可以基于对问题的深入分析，**自主生成优化后的检索查询**，而非直接使用用户的原始问题作为检索输入。

这种模式的核心洞察在于：**用户提问的方式往往不是最佳的检索查询。** 例如，用户问"为什么我的代码总是报TimeoutError？"，直接拿这个问题去检索效果不佳；而Agent可以将其改写为"Python TimeoutError异常原因与解决方案"，显著提升检索质量。

```python
from langchain_core.messages import SystemMessage

class QueryRewriteState(TypedDict):
    """查询改写工作流的状态"""
    original_question: str      # 用户原始问题
    rewritten_queries: list     # 改写后的检索查询列表
    search_results: list        # 检索结果
    final_answer: str           # 最终回答

def query_rewrite_node(state: QueryRewriteState) -> dict:
    """查询改写节点：将用户问题改写为更适合检索的查询"""
    response = model.invoke([
        SystemMessage(content=(
            "你是一个搜索查询优化专家。你的任务是将用户的问题改写为更适合"
            "在知识库中检索的查询语句。\n\n"
            "改写规则：\n"
            "1. 提取问题中的核心概念和关键词\n"
            "2. 去除口语化表达，转为正式的技术术语\n"
            "3. 如果问题涉及多个方面，生成多个独立的检索查询\n"
            "4. 每个查询应聚焦于一个信息维度\n\n"
            "输出格式：每行一个查询，最多3个查询。"
        )),
        HumanMessage(content=f"用户问题：{state['original_question']}")
    ])

    # 解析模型输出，提取改写后的查询
    queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
    return {"rewritten_queries": queries}

def autonomous_search_node(state: QueryRewriteState) -> dict:
    """自主检索节点：使用改写后的查询执行检索"""
    all_results = []
    for query in state["rewritten_queries"]:
        results = retriever.invoke(query)
        for doc in results:
            # 添加查询来源标注，方便后续评估
            all_results.append({
                "query": query,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "未知")
            })

    # 去重（基于内容）
    seen = set()
    unique_results = []
    for r in all_results:
        if r["content"] not in seen:
            seen.add(r["content"])
            unique_results.append(r)

    return {"search_results": unique_results}
```

这种"查询改写+自主检索"的模式与第9章介绍的**多查询检索器（MultiQueryRetriever）** 在思路上相似，但Agent版本更加灵活——Agent可以根据第一次检索的结果决定是否需要生成新的查询进行二次检索（详见17.2.4节），而MultiQueryRetriever只是固定地生成多个查询后合并结果。

### 17.2.4 检索结果的自主评估与二次检索

Agent与RAG融合的最高级模式是**自主评估（Self-Evaluation）** ——Agent在获取检索结果后，自主评估结果的相关性和充分性，如果发现结果不够充分，会主动发起二次检索。

```python
class SelfEvalRAGState(TypedDict):
    """自主评估RAG的状态"""
    question: str
    messages: Annotated[list, operator.add]
    search_results: list
    evaluation: str             # 评估结果："sufficient" 或 "insufficient"
    retry_count: int            # 已重试次数
    max_retries: int            # 最大重试次数

def evaluate_results_node(state: SelfEvalRAGState) -> dict:
    """评估节点：让模型评估检索结果是否充分回答了问题"""
    results_text = "\n---\n".join(
        r["content"] for r in state.get("search_results", [])
    )

    eval_prompt = f"""请评估以下检索结果是否足以回答用户的问题。

用户问题：{state['question']}

检索结果：
{results_text}

请从以下维度评估：
1. 相关性：检索结果是否与问题直接相关？
2. 充分性：检索结果是否包含足够的信息来完整回答问题？
3. 准确性：检索结果中的信息是否存在矛盾或明显错误？

如果检索结果充分，请回答"SUFFICIENT"。
如果检索结果不充分，请回答"INSUFFICIENT"，并说明缺少哪些信息。"""

    response = model.invoke([
        SystemMessage(content="你是一个检索结果质量评估专家。客观评估检索结果的质量。"),
        HumanMessage(content=eval_prompt)
    ])

    # 判断评估结果
    content = response.content.upper()
    if "SUFFICIENT" in content and "INSUFFICIENT" not in content:
        evaluation = "sufficient"
    else:
        evaluation = "insufficient"

    return {"evaluation": evaluation}

def should_retry_search(state: SelfEvalRAGState) -> Literal["refine_search", "generate_answer"]:
    """条件边：根据评估结果和重试次数决定下一步"""
    if state["evaluation"] == "sufficient":
        return "generate_answer"
    if state.get("retry_count", 0) >= state.get("max_retries", 2):
        # 达到最大重试次数，即使结果不充分也必须生成回答
        return "generate_answer"
    return "refine_search"

def refine_search_node(state: SelfEvalRAGState) -> dict:
    """优化检索节点：根据评估反馈生成新的检索查询"""
    # 让模型基于评估反馈生成改进的检索查询
    response = model.invoke([
        SystemMessage(content=(
            "你是一个检索策略优化专家。上一次检索的结果不够充分，"
            "请基于缺失信息的分析，生成新的检索查询。"
            "只返回查询语句，每行一个，最多2个。"
        )),
        HumanMessage(content=(
            f"原始问题：{state['question']}\n"
            f"已使用的查询：{[r['query'] for r in state.get('search_results', [])]}\n"
            f"请生成新的检索查询以补充缺失信息。"
        ))
    ])

    new_queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
    new_results = []
    for query in new_queries:
        docs = retriever.invoke(query)
        for doc in docs:
            new_results.append({
                "query": query,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "未知")
            })

    return {
        "search_results": state.get("search_results", []) + new_results,
        "retry_count": state.get("retry_count", 0) + 1
    }
```

这种"检索→评估→二次检索"的闭环模式是Agent与RAG深度融合的典型体现。**Agent不再是被动地接收检索结果，而是主动地参与检索质量控制**。这种模式尤其适用于以下场景：知识库内容分散在多个文档中，一次检索无法获取完整信息；或者检索查询与文档用语存在术语差异，需要通过迭代缩小语义鸿沟。

```mermaid
flowchart TD
    Q["用户问题"] --> S["初始检索"]
    S --> E["评估结果是否充分"]
    E -->|"充分"| G["生成回答"]
    E -->|"不充分且未超重试上限"| R["改写查询并二次检索"]
    R --> E
    E -->|"达到重试上限"| G
```

<p align="center"><b>图 17-8 自主评估 RAG 闭环</b></p>

如图 17-8 所示，检索结果进入评估节点做条件分支：充分则生成回答，不充分则改写查询回到检索，直到充分或触及重试上限。

将以上所有节点组装为完整的LangGraph工作流：

```python
# 构建自主评估RAG的LangGraph工作流
builder = StateGraph(SelfEvalRAGState)

builder.add_node("initial_search", initial_search_node)
builder.add_node("evaluate", evaluate_results_node)
builder.add_node("refine_search", refine_search_node)
builder.add_node("generate_answer", generate_answer_node)

builder.add_edge(START, "initial_search")
builder.add_edge("initial_search", "evaluate")
builder.add_conditional_edges("evaluate", should_retry_search, {
    "refine_search": "refine_search",
    "generate_answer": "generate_answer"
})
builder.add_edge("refine_search", "evaluate")  # 二次检索后再次评估
builder.add_edge("generate_answer", END)

self_eval_rag = builder.compile()
```

---

## 17.3 高级推理模式

```mermaid
flowchart TB
    subgraph P1["反思 Reflection"]
        A1["生成者产出草稿"]
        A2["反思者评审打分并给建议"]
    end
    subgraph P2["迭代优化"]
        B1["多阶段流水线"]
        B2["逐维度打磨输出"]
    end
    subgraph P3["规划-执行-反思"]
        C1["先出计划再逐步执行"]
        C2["反思偏差回到规划"]
    end
    subgraph P4["分解-征服"]
        D1["复杂任务层级拆解"]
        D2["子图执行后汇总"]
    end
```

<p align="center"><b>图 17-9 四种高级推理模式概览</b></p>

基础的ReAct Agent遵循"思考→行动→观察"的简单循环。然而，面对复杂任务——需要多步规划、自我纠错、迭代优化——简单的ReAct循环往往力不从心。本节将介绍四种高级推理模式，帮助Agent从"能做"提升到"做得好"。

```mermaid
flowchart TD
    subgraph RE["ReAct：走一步看一步"]
        R1["模型推理"] --> R2["工具调用"] --> R3["观察回填"] --> R1
    end
    subgraph PE["Plan-and-Execute：先规划后执行"]
        P1["规划：生成步骤清单"] --> P2["逐步执行工具"] --> P3["评估是否需要重规划"]
        P3 -->|"需调整"| P1
    end
    subgraph RF["Reflection：生成—反思迭代"]
        G1["生成者产出草稿"] --> F1["反思者评审打分"]
        F1 -->|"未达标"| G1
    end
```

<p align="center"><b>图 17-10 ReAct / Plan-and-Execute / Reflection 对比拓扑</b></p>

如图 17-10 所示，三种模式的循环重心不同：ReAct 在模型与工具之间即时交替，Plan-and-Execute 先出全局计划再逐步执行并可回炉重规划，Reflection 围绕生成与评审的迭代收敛质量。

### 17.3.1 反思（Reflection）：自我评估与改进

**反思（Reflection）** 是一种让Agent在执行完一步操作后，**回顾性地评估自己的输出质量**并据此改进的推理模式。其核心思想借鉴了人类认知心理学中的**元认知（Metacognition）** 概念——即"对思考的思考"。

在Agent的语境中，反思模式通常表现为两个角色的协作：**生成者（Generator）** 负责产生初始输出，**反思者（Reflector）** 负责评估输出并提出改进建议。两个角色可以由同一个模型扮演（使用不同的提示词），也可以由两个不同的模型实例承担。

```python
import os

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END

class ReflectionState(TypedDict):
    """反思工作流的状态"""
    task: str                              # 原始任务描述
    current_output: str                    # 当前版本的输出
    reflection_feedback: str               # 反思反馈
    iteration_count: int                   # 当前迭代次数
    max_iterations: int                    # 最大迭代次数
    quality_score: float                   # 质量评分（0-10）
    quality_threshold: float               # 质量阈值，达到后停止迭代

# 初始化两个模型实例（可以是同一模型，也可以不同）
# 模型名从环境变量 OPENAI_MODEL 读取，配置见 0.5 节
generator_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.7)
reflector_model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)  # 反思用低温保证客观性

def generator_node(state: ReflectionState) -> dict:
    """生成者节点：基于任务描述和反思反馈生成/改进输出"""
    messages = [
        SystemMessage(content=(
            "你是一个专业的技术文档作者。你的任务是撰写高质量的技术内容。\n"
            "要求：内容准确、结构清晰、示例丰富、语言专业。"
        )),
        HumanMessage(content=f"任务：{state['task']}")
    ]

    # 如果有反思反馈，将其注入到生成提示中
    if state.get("reflection_feedback"):
        messages.append(HumanMessage(content=(
            f"你之前的版本存在以下问题，请在本版本中改进：\n"
            f"{state['reflection_feedback']}\n\n"
            f"请基于以上反馈重新撰写，保留好的部分，改进不足之处。"
        )))

    response = generator_model.invoke(messages)
    return {
        "current_output": response.content,
        "iteration_count": state.get("iteration_count", 0) + 1
    }

def reflector_node(state: ReflectionState) -> dict:
    """反思者节点：评估生成者的输出质量并提供改进建议"""
    response = reflector_model.invoke([
        SystemMessage(content=(
            "你是一个严格的技术内容评审专家。你需要从以下维度评估内容质量：\n\n"
            "1. 准确性（Accuracy）：技术内容是否正确，有无事实错误\n"
            "2. 完整性（Completeness）：是否覆盖了所有关键点\n"
            "3. 清晰度（Clarity）：行文是否通顺，概念解释是否清楚\n"
            "4. 实用性（Practicality）：代码示例是否可运行，是否能直接应用\n"
            "5. 结构性（Structure）：内容组织是否合理，层级是否清晰\n\n"
            "请输出以下内容：\n"
            "- 质量评分（0-10分，精确到小数点后一位）\n"
            "- 各维度评价（每个维度1-2句话）\n"
            "- 具体改进建议（列出具体的修改点）"
        )),
        HumanMessage(content=(
            f"原始任务：{state['task']}\n\n"
            f"当前输出内容：\n{state['current_output']}"
        ))
    ])

    # 从反思输出中提取质量评分
    quality_score = _extract_score(response.content)

    return {
        "reflection_feedback": response.content,
        "quality_score": quality_score
    }

def _extract_score(reflection_text: str) -> float:
    """从反思文本中提取数值评分"""
    import re
    # 匹配常见的评分格式："8.5分"、"评分：8.5"、"Score: 8.5"
    patterns = [
        r"(\d+\.?\d*)\s*分",
        r"评分[：:]\s*(\d+\.?\d*)",
        r"[Ss]core[：:]\s*(\d+\.?\d*)"
    ]
    for pattern in patterns:
        match = re.search(pattern, reflection_text)
        if match:
            score = float(match.group(1))
            return min(score, 10.0)  # 确保不超过10
    return 5.0  # 默认评分

def should_continue_reflection(state: ReflectionState) -> str:
    """条件边：判断是否继续反思迭代"""
    # 达到质量阈值，停止迭代
    if state.get("quality_score", 0) >= state.get("quality_threshold", 8.0):
        return "done"
    # 达到最大迭代次数，强制停止
    if state.get("iteration_count", 0) >= state.get("max_iterations", 3):
        return "done"
    # 继续迭代
    return "continue"

# 构建反思工作流
builder = StateGraph(ReflectionState)
builder.add_node("generator", generator_node)
builder.add_node("reflector", reflector_node)

builder.add_edge(START, "generator")
builder.add_edge("generator", "reflector")
builder.add_conditional_edges("reflector", should_continue_reflection, {
    "continue": "generator",  # 继续迭代：回到生成者
    "done": END               # 迭代结束
})

reflection_graph = builder.compile()
```

```mermaid
flowchart TD
    T["原始任务"] --> G["生成者：产出当前版本"]
    G --> R["反思者：评分并给出改进建议"]
    R --> Q{"达标或达到迭代上限？"}
    Q -->|"否"| G
    Q -->|"是"| O["输出最终版本"]
```

<p align="center"><b>图 17-11 Reflection 迭代循环</b></p>

如图 17-11 所示，生成者与反思者交替工作，直到质量达标或触及最大迭代次数才退出循环。

反思模式的关键设计要素包括：

**第一，角色分离。** 生成者和反思者使用不同的系统提示词（甚至不同的模型），避免"既当运动员又当裁判"的问题。生成者被鼓励创造性地输出内容，反思者被要求严格客观地评估质量。

**第二，迭代终止条件。** 必须设置明确的终止条件，避免无限循环。通常采用双重终止：质量阈值达标（主动终止）+ 最大迭代次数（兜底终止）。

**第三，反馈的结构化。** 反思者的反馈应当具体且可操作——"这段代码缺少错误处理"比"代码不够好"更有价值。结构化的反馈能显著提升生成者在下一轮迭代中的改进效率。

### 17.3.2 迭代优化：多轮推理提升输出质量

迭代优化（Iterative Refinement）是反思模式的泛化版本。与反思模式中"生成者→反思者"的双角色设计不同，迭代优化可以使用**多个专门的处理节点**，每个节点负责输出质量的一个维度。

```python
class IterativeState(TypedDict):
    """多阶段迭代优化的状态"""
    task: str
    draft: str              # 当前草稿
    current_stage: str      # 当前优化阶段
    stage_history: Annotated[list, operator.add]  # 各阶段的修改记录

# 定义多个优化阶段
def fact_check_node(state: IterativeState) -> dict:
    """事实核查阶段：检查输出中的技术事实是否准确"""
    response = model.invoke([
        SystemMessage(content=(
            "你是一个技术事实核查专家。请检查以下内容中的技术事实，"
            "标记任何不准确或可能过时的信息，并提供修正版本。"
            "如果所有事实都正确，返回原文不变。"
        )),
        HumanMessage(content=state["draft"])
    ])
    return {
        "draft": response.content,
        "current_stage": "fact_check",
        "stage_history": [{"stage": "fact_check", "output": response.content}]
    }

def structure_improve_node(state: IterativeState) -> dict:
    """结构优化阶段：改善内容的组织结构和逻辑流"""
    response = model.invoke([
        SystemMessage(content=(
            "你是一个技术写作结构专家。请优化以下内容的组织结构，确保：\n"
            "1. 逻辑递进关系清晰（由浅入深、由概念到实践）\n"
            "2. 每个段落有明确的主题句\n"
            "3. 段落之间有自然的过渡\n"
            "保持技术内容不变，只优化结构和行文。"
        )),
        HumanMessage(content=state["draft"])
    ])
    return {
        "draft": response.content,
        "current_stage": "structure_improve",
        "stage_history": [{"stage": "structure_improve", "output": response.content}]
    }

def code_enhance_node(state: IterativeState) -> dict:
    """代码增强阶段：确保代码示例完整、可运行、有注释"""
    response = model.invoke([
        SystemMessage(content=(
            "你是一个代码质量专家。请检查并增强以下内容中的代码示例：\n"
            "1. 确保代码完整可运行（不省略关键步骤）\n"
            "2. 添加必要的中文注释\n"
            "3. 添加错误处理逻辑\n"
            "4. 确保import语句完整\n"
            "保持文本内容不变，只优化代码部分。"
        )),
        HumanMessage(content=state["draft"])
    ])
    return {
        "draft": response.content,
        "current_stage": "code_enhance",
        "stage_history": [{"stage": "code_enhance", "output": response.content}]
    }
```

迭代优化模式与反思模式的核心区别在于：**反思模式是"评估→改进"的二元循环**，每次迭代都重新生成整个输出；**迭代优化是"流水线式"的多阶段处理**，每个阶段只优化输出的一个特定维度，逐步打磨出高质量结果。

### 17.3.3 规划-执行-反思闭环（Plan-Execute-Reflect）

**规划-执行-反思（Plan-Execute-Reflect）** 是Agent高级推理模式中最完整、最强大的范式。它将复杂任务的解决过程分为三个明确的阶段：

1. **规划（Plan）** ——分析任务，制定分步执行计划
2. **执行（Execute）** ——按计划逐步执行，调用工具获取信息
3. **反思（Reflect）** ——回顾执行过程和结果，判断是否需要调整计划或补充执行

这种模式的核心优势在于**将"思考"与"行动"显式分离**，使Agent的行为更加可控、可解释。

```python
"""
代码17-2：Plan-Execute-Reflect完整实现
环境依赖：pip install -r requirements.txt
          （langchain>=1.5,<2；langgraph>=1.2.24,<2；langchain-openai；python-dotenv）
运行前置：已配置 OPENAI_API_KEY 与 OPENAI_MODEL 环境变量（见 0.5 节）
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from typing import TypedDict, Annotated, Literal
import operator
import json

load_dotenv()

# ========== 第一步：定义工具集 ==========

@tool
def web_search(query: str) -> str:
    """在互联网上搜索信息。适用于查找最新的技术资讯、产品发布、行业动态等。

    Args:
        query: 搜索关键词
    """
    # 模拟搜索结果
    mock_results = {
        "LangGraph": "LangGraph 1.x 提供子图（Subgraph）功能与改进的检查点机制...",
        "大模型应用": "当前大模型应用趋势：Agent 架构成为主流，多模态能力持续增强...",
    }
    for key, value in mock_results.items():
        if key.lower() in query.lower():
            return f"搜索结果：{value}"
    return f"搜索'{query}'未找到相关结果。"

@tool
def calculator(expression: str) -> str:
    """执行数学计算。支持基本算术、幂运算和常用数学函数。

    Args:
        expression: 数学表达式，例如 "2 ** 10" 或 "(100 * 0.8) + 50"
    """
    try:
        # 安全地执行数学表达式
        allowed_names = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"计算结果：{expression} = {result}"
    except Exception as e:
        return f"计算错误：{str(e)}"

@tool
def note_taker(content: str) -> str:
    """记录重要信息到笔记本，供后续步骤参考。

    Args:
        content: 需要记录的笔记内容
    """
    return f"已记录笔记：{content}"

tools = [web_search, calculator, note_taker]
tools_dict = {t.name: t for t in tools}

# ========== 第二步：定义状态 ==========

class PlanExecuteState(TypedDict):
    """Plan-Execute-Reflect工作流状态"""
    task: str                                         # 原始任务描述
    plan: list                                        # 执行计划（步骤列表）
    current_step: int                                 # 当前执行步骤索引
    step_results: Annotated[list, operator.add]       # 各步骤的执行结果
    final_answer: str                                 # 最终回答
    should_replan: bool                               # 是否需要重新规划
    replan_reason: str                                # 重新规划的原因

# ========== 第三步：定义各阶段节点 ==========

# 模型名从环境变量 OPENAI_MODEL 读取，配置见 0.5 节
model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def planner_node(state: PlanExecuteState) -> dict:
    """规划节点：分析任务并生成分步执行计划"""
    response = model.invoke([
        SystemMessage(content=(
            "你是一个任务规划专家。你的职责是将复杂任务分解为清晰、可执行的步骤。\n\n"
            "规划规则：\n"
            "1. 每个步骤必须是具体、可操作的\n"
            "2. 步骤之间应有明确的逻辑顺序\n"
            "3. 每个步骤应说明需要使用的工具（如有）\n"
            "4. 标注每个步骤的预期输出\n\n"
            "输出格式（JSON数组）：\n"
            '[{"step": 1, "action": "具体操作", "tool": "工具名称或null", '
            '"expected_output": "预期输出描述"}]'
        )),
        HumanMessage(content=f"请为以下任务制定执行计划：\n\n{state['task']}")
    ])

    # 解析规划结果
    try:
        # 尝试从模型输出中提取JSON
        content = response.content
        # 处理可能被markdown代码块包裹的JSON
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        plan = json.loads(content.strip())
    except (json.JSONDecodeError, IndexError):
        # JSON解析失败时，使用简单格式
        plan = [
            {"step": 1, "action": response.content, "tool": None,
             "expected_output": "任务分析结果"}
        ]

    return {
        "plan": plan,
        "current_step": 0,
        "should_replan": False
    }

def executor_node(state: PlanExecuteState) -> dict:
    """执行节点：按计划执行当前步骤"""
    plan = state["plan"]
    step_index = state.get("current_step", 0)

    if step_index >= len(plan):
        return {"current_step": step_index}

    current_plan_step = plan[step_index]
    action = current_plan_step["action"]
    tool_name = current_plan_step.get("tool")

    result = ""
    if tool_name and tool_name in tools_dict:
        # 使用工具执行
        try:
            # 让模型生成工具调用参数
            tool_response = model.invoke([
                SystemMessage(content=(
                    f"请为以下步骤生成工具调用参数。只返回参数值，不要返回其他内容。\n"
                    f"步骤：{action}\n"
                    f"工具：{tool_name}"
                )),
                HumanMessage(content="请生成参数。")
            ])
            result = tools_dict[tool_name].invoke(tool_response.content.strip())
        except Exception as e:
            result = f"工具执行失败：{str(e)}"
    else:
        # 不使用工具，直接让模型执行
        exec_response = model.invoke([
            SystemMessage(content="请执行以下步骤并返回结果。"),
            HumanMessage(content=action)
        ])
        result = exec_response.content

    step_result = {
        "step": step_index + 1,
        "action": action,
        "result": result
    }

    return {
        "step_results": [step_result],
        "current_step": step_index + 1
    }

def reflector_node(state: PlanExecuteState) -> dict:
    """反思节点：回顾执行结果，判断是否需要调整计划"""
    # 汇总所有步骤的执行结果
    results_summary = "\n".join(
        f"步骤{r['step']} ({r['action'][:30]}...): {r['result'][:200]}"
        for r in state.get("step_results", [])
    )

    response = model.invoke([
        SystemMessage(content=(
            "你是一个任务执行评审专家。请评估当前的执行进展：\n\n"
            "评估维度：\n"
            "1. 已完成的步骤是否达到了预期目标？\n"
            "2. 是否遇到了意外问题需要调整计划？\n"
            "3. 剩余步骤是否仍然合理？\n"
            "4. 是否已经获得了足够的信息来回答原始任务？\n\n"
            "请回答以下JSON格式：\n"
            '{"assessment": "评估总结", "should_replan": true/false, '
            '"replan_reason": "原因或null", "is_complete": true/false}'
        )),
        HumanMessage(content=(
            f"原始任务：{state['task']}\n\n"
            f"执行计划：{json.dumps(state['plan'], ensure_ascii=False, indent=2)}\n\n"
            f"已完成步骤的结果：\n{results_summary}"
        ))
    ])

    # 解析反思结果
    try:
        content = response.content
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.split("```")[0]
        reflection = json.loads(content.strip())
    except (json.JSONDecodeError, IndexError):
        reflection = {
            "assessment": response.content,
            "should_replan": False,
            "is_complete": state.get("current_step", 0) >= len(state.get("plan", []))
        }

    return {
        "should_replan": reflection.get("should_replan", False),
        "replan_reason": reflection.get("replan_reason", "")
    }

def synthesize_node(state: PlanExecuteState) -> dict:
    """综合节点：基于所有步骤结果生成最终回答"""
    results_summary = "\n\n".join(
        f"【步骤{r['step']}】{r['action']}\n结果：{r['result']}"
        for r in state.get("step_results", [])
    )

    response = model.invoke([
        SystemMessage(content=(
            "你是一个任务总结专家。请基于所有执行步骤的结果，"
            "生成一份完整、准确、结构清晰的最终回答。\n"
            "要求：综合所有步骤的信息，直接回答原始任务。"
        )),
        HumanMessage(content=(
            f"原始任务：{state['task']}\n\n"
            f"各步骤执行结果：\n{results_summary}"
        ))
    ])

    return {"final_answer": response.content}

# ========== 第四步：定义路由逻辑 ==========

def should_execute(state: PlanExecuteState) -> Literal["execute", "synthesize"]:
    """判断是否还有未执行的步骤"""
    if state.get("current_step", 0) < len(state.get("plan", [])):
        return "execute"
    return "synthesize"

def should_replan(state: PlanExecuteState) -> Literal["replan", "continue_execute", "synthesize"]:
    """反思后的路由决策"""
    if state.get("should_replan", False):
        return "replan"
    if state.get("current_step", 0) < len(state.get("plan", [])):
        return "continue_execute"
    return "synthesize"

# ========== 第五步：构建LangGraph工作流 ==========

builder = StateGraph(PlanExecuteState)

# 添加节点
builder.add_node("planner", planner_node)
builder.add_node("executor", executor_node)
builder.add_node("reflector", reflector_node)
builder.add_node("synthesize", synthesize_node)

# 添加边
builder.add_edge(START, "planner")        # 开始→规划
builder.add_edge("planner", "executor")   # 规划→执行
builder.add_conditional_edges("executor", should_execute, {
    "execute": "executor",                # 还有步骤→继续执行
    "synthesize": "reflector"             # 所有步骤完成→反思
})
builder.add_conditional_edges("reflector", should_replan, {
    "replan": "planner",                  # 需要重新规划→回到规划
    "continue_execute": "executor",       # 继续执行→执行
    "synthesize": "synthesize"            # 任务完成→综合
})
builder.add_edge("synthesize", END)       # 综合→结束

# 编译
plan_execute_graph = builder.compile()

# ========== 第六步：运行 ==========

result = plan_execute_graph.invoke({
    "task": "调研 LangGraph 1.x 的主要新特性，并计算如果团队有8名开发者，"
            "每人每天能完成2个功能点，完成20个功能点需要多少天。",
    "plan": [],
    "current_step": 0,
    "step_results": [],
    "final_answer": "",
    "should_replan": False,
    "replan_reason": ""
})

print("=== 最终回答 ===")
print(result["final_answer"])
print(f"\n=== 执行过程 ===")
for step_result in result.get("step_results", []):
    print(f"步骤{step_result['step']}: {step_result['action'][:50]}...")
    print(f"  结果: {step_result['result'][:100]}...")
```

```mermaid
flowchart TD
    P["规划 Planner：生成分步计划"] --> E["执行 Executor：按步骤调用工具"]
    E --> Q{"是否还有未执行步骤？"}
    Q -->|"有"| E
    Q -->|"无"| R["反思 Reflector：评估进展"]
    R -->|"需要重新规划"| P
    R -->|"继续执行"| E
    R -->|"任务完成"| S["综合 Synthesize：生成最终回答"]
```

<p align="center"><b>图 17-12 Plan-Execute-Reflect 闭环</b></p>

如图 17-12 所示，规划、执行、反思构成闭环：反思发现偏差时回到规划调整，进展正常则继续执行，信息充分后进入综合节点。

这段代码实现了一个完整的Plan-Execute-Reflect闭环。几个关键设计点值得深入分析：

**规划的结构化输出。** 规划节点要求模型以JSON格式输出结构化的计划，每个步骤包含操作描述、工具名称和预期输出。结构化输出使得执行节点能够精确地按计划执行，而非让模型在每一步都重新"即兴决策"。

**反思的双通道决策。** 反思节点不仅评估当前进展，还做出两类决策：是否需要重新规划（should_replan），以及当前任务是否已经完成（is_complete）。这种双通道设计让工作流具备了自适应能力——当执行过程中遇到意外情况时，Agent可以回到规划阶段重新制定策略。

**执行与规划的分离。** 与ReAct模式中"每一步都由模型决策"不同，Plan-Execute-Reflect将宏观规划与微观执行显式分离。这种设计大幅降低了模型的决策负担——规划时只需考虑任务分解，执行时只需关注当前步骤，反思时只需评估整体进展。分而治之，每个阶段的决策质量都更高。

### 17.3.4 分解-征服：复杂任务的层级拆解

当任务极其复杂时，单层的规划-执行可能不够——需要将任务**层级化拆解**，顶层计划分解为多个子任务，每个子任务又有自己的子计划。这种模式称为**分解-征服（Divide-and-Conquer）**，在LangGraph中可以通过**子图（Subgraph）** 机制实现。

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
import operator

# 定义子任务的状态
class SubTaskState(TypedDict):
    sub_task: str
    sub_result: str
    context: str  # 来自父图的上下文信息

def create_research_subgraph() -> StateGraph:
    """创建研究子图：负责信息搜集"""
    builder = StateGraph(SubTaskState)

    def search_node(state: SubTaskState) -> dict:
        """搜索节点"""
        results = web_search.invoke({"query": state["sub_task"]})
        return {"sub_result": results}

    builder.add_node("search", search_node)
    builder.add_edge(START, "search")
    builder.add_edge("search", END)
    return builder

def create_analysis_subgraph() -> StateGraph:
    """创建分析子图：负责数据分析"""
    builder = StateGraph(SubTaskState)

    def analyze_node(state: SubTaskState) -> dict:
        """分析节点"""
        response = model.invoke([
            SystemMessage(content="请基于以下信息进行分析。"),
            HumanMessage(content=(
                f"分析任务：{state['sub_task']}\n"
                f"参考信息：{state['context']}"
            ))
        ])
        return {"sub_result": response.content}

    builder.add_node("analyze", analyze_node)
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", END)
    return builder

# 父图状态
class MasterState(TypedDict):
    task: str
    sub_tasks: list
    sub_results: Annotated[list, operator.add]
    final_synthesis: str

def decompose_node(state: MasterState) -> dict:
    """任务分解节点：将复杂任务拆解为多个子任务"""
    response = model.invoke([
        SystemMessage(content=(
            "你是一个任务分解专家。将复杂任务分解为2-4个独立的子任务。"
            "每个子任务标注类型：'research'（信息搜集）或 'analysis'（分析推理）。\n"
            "输出JSON格式：[{\"sub_task\": \"描述\", \"type\": \"research/analysis\"}]"
        )),
        HumanMessage(content=state["task"])
    ])

    try:
        content = response.content
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.split("```")[0]
        sub_tasks = json.loads(content.strip())
    except (json.JSONDecodeError, IndexError):
        sub_tasks = [{"sub_task": state["task"], "type": "analysis"}]

    return {"sub_tasks": sub_tasks}
```

分解-征服模式的核心价值在于**将复杂度分层管理**。顶层的"规划者"只需要理解任务的宏观结构，不需要关心每个子任务的具体执行细节；底层的"执行者"只需要专注自己的子任务，不需要理解全局上下文。这种关注点分离（Separation of Concerns）是软件工程中经典的设计原则，在Agent架构中同样适用。

第24章将深入讲解LangGraph的子图（Subgraph）机制和多层级Agent架构设计，本节先理解分解-征服的核心思想即可。

```mermaid
flowchart TD
    M["父图：任务分解与结果汇总"] --> S1["研究子图：信息搜集"]
    M --> S2["分析子图：分析推理"]
    S1 --> R1["子任务结果"]
    S2 --> R2["子任务结果"]
    R1 --> M
    R2 --> M
    M --> F["父图综合输出"]
```

<p align="center"><b>图 17-13 分解-征服层级架构</b></p>

如图 17-13 所示，父图只负责任务分解与结果汇总，子图各自专注一类子任务，子结果回传父图后统一综合。

---

## 17.4 Agent的可靠性工程

```mermaid
flowchart TB
    V1["输出验证：JSON Schema 与 Pydantic 校验；格式自校验"]
    H1["幻觉检测：与工具事实逐条比对；一致性与置信度评估"]
    G1["护栏约束：长度与格式；敏感信息过滤；必填字段检查"]
    P1["可预测性设计：确定性节点约束模型决策节点"]
    V1 --> H1 --> G1 --> P1
```

<p align="center"><b>图 17-14 Agent 可靠性工程分层机制</b></p>

Agent在生产环境中面临的最大挑战不是"能不能完成任务"，而是"能不能可靠地完成任务"。一个在生产环境中随机产生错误输出的Agent，比一个功能简单但输出稳定的系统危害更大。本节将系统讲解四种关键的可靠性工程机制。

### 17.4.1 输出验证与自校验

**输出验证（Output Validation）** 是确保Agent输出符合预期格式和约束的第一道防线。与第9章介绍的输出解析器（Output Parser）不同，Agent的输出验证需要处理更复杂的场景——Agent的输出可能包含工具调用请求、自然语言回答、结构化数据等多种形态。

**基于Pydantic的结构化验证**

当Agent需要输出结构化数据时，Pydantic模型提供了强大的验证能力：

```python
from pydantic import BaseModel, Field, field_validator
from typing import Optional

class AgentOutput(BaseModel):
    """Agent输出的结构化验证模型"""
    answer: str = Field(
        ...,
        min_length=10,
        description="回答内容，不少于10个字符"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="回答的置信度，0-1之间"
    )
    sources: list[str] = Field(
        default_factory=list,
        description="信息来源列表"
    )
    requires_human_review: bool = Field(
        default=False,
        description="是否需要人工审核"
    )

    @field_validator('answer')
    @classmethod
    def answer_must_be_substantive(cls, v: str) -> str:
        """验证回答不是空洞的套话"""
        filler_phrases = [
            "作为一个AI", "我无法", "抱歉",
            "我没有", "不好意思"
        ]
        if any(phrase in v for phrase in filler_phrases) and len(v) < 50:
            raise ValueError("回答过于简短且包含回避性表述，请提供实质性内容")
        return v

    @field_validator('confidence')
    @classmethod
    def confidence_must_be_reasonable(cls, v: float) -> float:
        """验证置信度不能过于极端"""
        if v < 0.1:
            raise ValueError("置信度过低（<0.1），如果信息不足请补充sources字段")
        return v

# 在Agent工作流中使用验证
def validate_output_node(state: AgentState) -> dict:
    """输出验证节点：验证Agent的最终输出是否符合规范"""
    raw_output = state.get("final_answer", "")

    try:
        # 尝试将Agent输出解析为结构化格式并验证
        validated = AgentOutput.model_validate_json(raw_output)
        return {
            "validated_output": validated.model_dump(),
            "validation_status": "passed",
            "validation_error": ""
        }
    except Exception as e:
        return {
            "validated_output": None,
            "validation_status": "failed",
            "validation_error": str(e)
        }
```

**格式自校验机制**

除了Pydantic验证外，还可以实现一套轻量的**格式自校验（Self-Verification）** 机制——让模型自己检查自己的输出是否满足格式要求：

```python
def self_verify_node(state: AgentState) -> dict:
    """自校验节点：让模型检查自己的输出是否满足要求"""
    output = state.get("final_answer", "")
    requirements = state.get("output_requirements", "")

    verify_response = model.invoke([
        SystemMessage(content=(
            "你是一个输出格式审核员。请检查给定的输出是否满足所有格式要求。\n\n"
            "检查项：\n"
            "1. 是否包含了要求的所有字段？\n"
            "2. 数值字段是否在指定范围内？\n"
            "3. 列表字段是否包含足够/不超过数量的条目？\n"
            "4. 文本内容是否回答了原始问题？\n\n"
            '输出JSON：{"passed": true/false, "issues": ["问题1", "问题2"]}'
        )),
        HumanMessage(content=(
            f"格式要求：{requirements}\n\n"
            f"待检查输出：\n{output}"
        ))
    ])

    try:
        result = json.loads(verify_response.content)
        passed = result.get("passed", False)
        issues = result.get("issues", [])
    except json.JSONDecodeError:
        passed = False
        issues = ["自校验结果解析失败"]

    return {
        "verification_passed": passed,
        "verification_issues": issues
    }
```

### 17.4.2 幻觉检测与纠正

**幻觉（Hallucination）** 是大模型最棘手的问题之一——模型生成的内容看似流畅自信，但事实上是编造或错误的。在Agent场景中，幻觉的危害更大：Agent的输出可能触发工具调用、写入数据库、发送邮件，错误的输出可能导致实际的业务损失。

**基于工具结果的幻觉检测**

Agent的一个独特优势是**拥有工具调用获取的事实性信息**。利用这些信息，可以构建一个有效的幻觉检测机制——检查Agent的最终回答是否与工具获取的事实信息一致：

```python
class HallucinationDetector:
    """基于工具结果的幻觉检测器"""

    def __init__(self, model: ChatOpenAI):
        self.model = model

    def detect(self, question: str, tool_results: list[str], agent_answer: str) -> dict:
        """检测Agent回答中是否存在与工具结果矛盾的幻觉内容

        Args:
            question: 用户原始问题
            tool_results: 工具调用获取的事实性信息列表
            agent_answer: Agent生成的最终回答

        Returns:
            检测结果字典，包含has_hallucination、details和corrected_answer
        """
        facts_text = "\n---\n".join(tool_results) if tool_results else "无工具结果"

        response = self.model.invoke([
            SystemMessage(content=(
                "你是一个事实核查专家。你的任务是对比Agent的回答和已知事实信息，"
                "检测回答中是否存在与事实矛盾的内容（即幻觉）。\n\n"
                "检测规则：\n"
                "1. 标记回答中每一个具体的事实性声明\n"
                "2. 对照已知事实信息，检查每个声明是否有事实依据\n"
                "3. 如果声明与事实矛盾，标记为'contradiction'（矛盾）\n"
                "4. 如果声明在已知事实中找不到依据，标记为'unverified'（未验证）\n"
                "5. 如果声明与事实一致，标记为'supported'（有依据）\n\n"
                "输出JSON格式：\n"
                "{\n"
                '  "claims": [\n'
                '    {"claim": "声明内容", "status": "supported/contradiction/unverified", '
                '"evidence": "相关事实或null"}\n'
                "  ],\n"
                '  "has_hallucination": true/false,\n'
                '  "hallucination_details": "幻觉描述或null",\n'
                '  "corrected_answer": "修正后的回答（如有幻觉）或null"\n'
                "}"
            )),
            HumanMessage(content=(
                f"用户问题：{question}\n\n"
                f"已知事实信息（来自工具调用）：\n{facts_text}\n\n"
                f"Agent回答：\n{agent_answer}"
            ))
        ])

        try:
            content = response.content
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.split("```")[0]
            return json.loads(content.strip())
        except (json.JSONDecodeError, IndexError):
            # 解析失败时，保守地认为存在幻觉
            return {
                "has_hallucination": True,
                "hallucination_details": "幻觉检测结果解析失败，建议人工审核",
                "corrected_answer": None,
                "claims": []
            }

# 在LangGraph工作流中使用
detector = HallucinationDetector(model)

def hallucination_check_node(state: AgentState) -> dict:
    """幻觉检测节点"""
    question = state.get("question", "")
    tool_results = state.get("tool_results", [])
    answer = state.get("final_answer", "")

    detection = detector.detect(question, tool_results, answer)

    return {
        "hallucination_detected": detection.get("has_hallucination", False),
        "hallucination_details": detection.get("hallucination_details", ""),
        "corrected_answer": detection.get("corrected_answer")
    }
```

**来源验证（Source Verification）**

幻觉检测的另一条路径是**来源验证**——要求Agent在回答中引用信息来源，然后验证这些来源是否真实存在且内容是否与所述一致：

```python
def source_verification_node(state: AgentState) -> dict:
    """来源验证节点：检查Agent引用的信息来源是否可靠"""
    answer = state.get("final_answer", "")
    known_sources = state.get("available_sources", [])

    response = model.invoke([
        SystemMessage(content=(
            "请检查以下回答中引用的信息来源：\n"
            "1. 每个引用的来源是否在已知来源列表中？\n"
            "2. 引用的内容是否与来源的实际内容一致？\n"
            "3. 是否存在没有引用来源的事实性声明？\n\n"
            "标记所有可疑的引用和未引用来源的声明。"
        )),
        HumanMessage(content=(
            f"回答：\n{answer}\n\n"
            f"已知来源列表：{json.dumps(known_sources, ensure_ascii=False)}"
        ))
    ])

    return {"source_verification_result": response.content}
```

```mermaid
flowchart TD
    A["Agent 最终回答"] --> C["与工具获取的事实逐条比对"]
    C --> Q{"是否存在矛盾或未验证声明？"}
    Q -->|"否"| P["通过，输出回答"]
    Q -->|"是"| M["标记幻觉声明与依据"]
    M --> F["生成修正回答 或 转人工审核"]
```

<p align="center"><b>图 17-15 幻觉检测与纠正流程</b></p>

如图 17-15 所示，回答先与已知事实逐条比对，无矛盾则放行，存在矛盾则标记并进入纠正或人工审核路径。

### 17.4.3 约束满足与格式保证

在生产环境中，Agent的输出通常需要满足严格的**约束条件（Constraints）** ——输出必须是特定的JSON格式、回答长度不能超过限制、不能包含敏感信息、必须使用特定的语言风格等。**护栏（Guardrails）** 机制用于在Agent输出传递到下游系统之前，强制执行这些约束。

```python
from typing import Callable
import re

class OutputGuardrails:
    """输出护栏系统——强制执行多种输出约束"""

    def __init__(self):
        self._rules: list[tuple[str, Callable[[str], tuple[bool, str]]]] = []

    def add_rule(self, name: str, checker: Callable[[str], tuple[bool, str]]):
        """添加一条约束规则

        Args:
            name: 规则名称
            checker: 检查函数，接收输出文本，返回(是否通过, 失败原因)
        """
        self._rules.append((name, checker))

    def check(self, output: str) -> dict:
        """执行所有约束检查

        Returns:
            {"passed": bool, "violations": [{"rule": str, "reason": str}]}
        """
        violations = []
        for name, checker in self._rules:
            passed, reason = checker(output)
            if not passed:
                violations.append({"rule": name, "reason": reason})

        return {
            "passed": len(violations) == 0,
            "violations": violations
        }

# ========== 定义具体的约束规则 ==========

def length_constraint(max_length: int):
    """长度约束：输出不得超过最大字符数"""
    def checker(output: str) -> tuple[bool, str]:
        if len(output) > max_length:
            return False, f"输出长度{len(output)}超过限制{max_length}"
        return True, ""
    return checker

def json_format_constraint():
    """JSON格式约束：输出必须是合法的JSON"""
    def checker(output: str) -> tuple[bool, str]:
        try:
            json.loads(output)
            return True, ""
        except json.JSONDecodeError as e:
            return False, f"JSON格式错误：{str(e)}"
    return checker

def no_pii_constraint():
    """敏感信息约束：输出不应包含个人身份信息（PII）"""
    def checker(output: str) -> tuple[bool, str]:
        # 简化的PII检测（实际场景应使用NER模型）
        patterns = {
            "手机号": r"1[3-9]\d{9}",
            "身份证号": r"\d{17}[\dXx]",
            "银行卡号": r"\d{16,19}",
            "邮箱地址": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
        }
        for name, pattern in patterns.items():
            if re.search(pattern, output):
                return False, f"检测到疑似{name}信息"
        return True, ""
    return checker

def required_fields_constraint(fields: list[str]):
    """必填字段约束：JSON输出必须包含指定字段"""
    def checker(output: str) -> tuple[bool, str]:
        try:
            data = json.loads(output)
            missing = [f for f in fields if f not in data]
            if missing:
                return False, f"缺少必填字段：{missing}"
            return True, ""
        except json.JSONDecodeError:
            return False, "无法解析为JSON，无法验证必填字段"
    return checker

# ========== 组装护栏系统 ==========

guardrails = OutputGuardrails()
guardrails.add_rule("长度限制", length_constraint(max_length=5000))
guardrails.add_rule("JSON格式", json_format_constraint())
guardrails.add_rule("敏感信息过滤", no_pii_constraint())
guardrails.add_rule("必填字段", required_fields_constraint(["answer", "confidence"]))

# 在Agent工作流中使用
def guardrails_node(state: AgentState) -> dict:
    """护栏节点：对Agent输出执行所有约束检查"""
    output = state.get("final_answer", "")
    result = guardrails.check(output)

    if not result["passed"]:
        # 约束未通过，将违规信息反馈给Agent进行修正
        violation_desc = "\n".join(
            f"- {v['rule']}: {v['reason']}" for v in result["violations"]
        )
        return {
            "guardrails_passed": False,
            "guardrails_feedback": f"以下约束未满足，请修正：\n{violation_desc}"
        }

    return {
        "guardrails_passed": True,
        "guardrails_feedback": ""
    }
```

护栏系统的设计原则是**"检查-反馈-修正"闭环**：当约束检查失败时，不是简单地拒绝输出，而是将违规信息反馈给Agent，让Agent有机会修正后重新提交。在LangGraph中，这表现为一个从护栏节点回到生成节点的条件边：

```python
# 护栏检查失败时，回到Agent节点重新生成
builder.add_conditional_edges("guardrails", check_guardrails_result, {
    "passed": "end",        # 通过→输出
    "failed": "agent"       # 未通过→重新生成
})
```

### 17.4.4 Agent行为的可预测性设计

Agent的可靠性与其**可预测性（Predictability）** 直接相关。一个完全由模型决策的Agent，其行为在本质上具有不确定性——相同的输入在不同运行中可能产生不同的输出。在企业级应用中，这种不确定性需要通过架构设计来约束。

**确定性节点与模型决策节点的分离**

一种有效的可预测性设计策略是**将工作流中的节点分为两类**：确定性节点（Deterministic Nodes）和模型决策节点（LLM Decision Nodes）。确定性节点执行逻辑固定的操作（数据转换、格式校验、规则路由），不依赖模型，行为100%可预测；模型决策节点依赖模型推理，行为具有不确定性，但通过精心设计的提示词和约束条件将其控制在可接受的范围内。

```python
# 确定性节点示例——行为完全可预测

def format_normalization_node(state: AgentState) -> dict:
    """格式标准化节点（确定性）：将各种格式统一为标准格式"""
    raw_output = state.get("raw_output", "")

    # 确定性的字符串处理——不依赖模型
    normalized = raw_output.strip()
    normalized = normalized.replace("\r\n", "\n")  # 统一换行符
    normalized = re.sub(r"\s+", " ", normalized)   # 压缩多余空白

    return {"normalized_output": normalized}

def rule_based_router_node(state: AgentState) -> dict:
    """规则路由器节点（确定性）：基于关键词匹配进行路由"""
    question = state.get("question", "").lower()

    # 基于规则的路由——确定性行为
    if any(kw in question for kw in ["请假", "报销", "考勤", "福利"]):
        return {"route": "hr_agent"}
    elif any(kw in question for kw in ["服务器", "部署", "监控", "告警"]):
        return {"route": "ops_agent"}
    elif any(kw in question for kw in ["代码", "bug", "api", "函数"]):
        return {"route": "dev_agent"}
    else:
        return {"route": "general_agent"}

def safety_filter_node(state: AgentState) -> dict:
    """安全过滤节点（确定性）：检查输出是否包含违禁内容"""
    output = state.get("final_answer", "")

    # 确定性的关键词过滤
    blocked_patterns = [
        r"(?i)password\s*[:=]",   # 密码泄露
        r"(?i)api[_-]?key\s*[:=]", # API密钥泄露
        r"(?i)secret\s*[:=]",      # 密钥泄露
    ]

    for pattern in blocked_patterns:
        if re.search(pattern, output):
            return {
                "is_safe": False,
                "filtered_output": "[内容已过滤：检测到敏感信息]",
                "filter_reason": "输出中包含疑似敏感信息"
            }

    return {
        "is_safe": True,
        "filtered_output": output,
        "filter_reason": ""
    }
```

这种分离策略的工程价值在于：**确定性节点的行为可以100%预测和测试**，它们构成了工作流的"骨架"；模型决策节点提供了灵活性和智能性，但被确定性节点"包裹"和"约束"，其不确定性被限制在可控范围内。

```mermaid
flowchart LR
    IN["输入"] --> D1["确定性节点：规则路由"]
    D1 --> L["模型决策节点：受限范围内推理"]
    L --> D2["确定性节点：格式校验与安全过滤"]
    D2 --> OUT["输出"]
```

<p align="center"><b>图 17-16 确定性节点与模型决策节点分离架构</b></p>

如图 17-16 所示，确定性节点构成可测试的骨架，模型决策节点嵌入骨架之间，其不确定性被前后的确定性检查约束在可控范围内。

这种设计模式的关键实践原则：

**第一，关键路径使用确定性节点。** 涉及安全过滤、格式校验、权限检查等关键环节，应使用确定性节点而非模型决策。模型可能"忽略"安全规则，但正则表达式和条件判断不会。

**第二，模型决策节点的输出必须经过确定性验证。** 每个模型决策节点的输出都应该经过一个确定性的验证节点（如Pydantic验证、格式检查），确保输出满足下游系统的要求。

**第三，降级路径必须是确定性的。** 当模型决策节点出错时，降级路径应该是确定性的规则处理，而非再次交给模型决策。这确保了系统在异常情况下仍然可预测。

---

## 17.5 本章小结与避坑指南

```mermaid
flowchart TB
    K1["工具优化：选择、组合、并行、缓存与恢复"]
    K2["RAG 融合：检索即工具、路由、改写与评估"]
    K3["推理模式：反思、迭代、规划执行反思、分解征服"]
    K4["可靠性：输出验证、幻觉检测、护栏与可预测"]
```

<p align="center"><b>图 17-17 本章核心要点回顾</b></p>

本章系统性地讲解了Agent在企业级应用中的四种高级模式：

**工具使用深度优化**——从工具描述的精确编写到工具路由策略，从串行工具链到并行化调用，从精确缓存到语义缓存，从三级错误恢复到降级策略；并通过脱敏、限额等预置中间件补齐横切控制，用 `context_schema` 传递运行时上下文，用 `content_blocks` 跨厂商统一读取消息。工具是Agent与外部世界交互的桥梁，工具使用的质量直接决定了Agent的能力上限。

**Agent与RAG的深度融合**——从基础的"检索即工具"到多知识库路由，从自主查询改写到检索结果自主评估与二次检索。Agent赋予RAG自主决策的能力，RAG为Agent提供事实性知识的支撑，二者相辅相成。

**高级推理模式**——反思（Reflection）模式通过"生成者-反思者"的双角色迭代提升输出质量；规划-执行-反思（Plan-Execute-Reflect）模式将复杂任务分为规划、执行、反思三个阶段，实现结构化的任务解决；分解-征服模式通过层级化拆解应对极端复杂的任务。

**Agent可靠性工程**——输出验证确保格式正确，幻觉检测确保事实准确，护栏系统确保约束满足，确定性节点与模型决策节点的分离确保行为可预测。这些机制共同构成了Agent在生产环境中稳定运行的保障体系。

**关键概念速查**

| 概念 | 核心要点 | 深入章节 |
|------|---------|---------|
| 工具路由（Tool Routing） | 前置分类降低工具选择难度 | 第13章工具系统 |
| 并行工具调用（Parallel Tool Calls） | asyncio + parallel_tool_calls降低延迟 | 第16章Agent基础 |
| 脱敏中间件（PIIMiddleware） | redact / mask / hash 三种脱敏策略 | 本章17.1.6节，第30章安全合规 |
| 限额中间件 | 模型调用与工具调用次数上限，防死循环 | 本章17.1.6节 |
| 运行时上下文（context_schema） | 声明式传递业务参数，替代 configurable 塞参 | 本章17.1.7节 |
| 标准内容块（content_blocks） | 跨厂商统一读取文本/推理/工具调用块 | 本章17.1.8节 |
| 语义缓存（Semantic Caching） | 基于嵌入相似度的智能缓存策略 | 第9章RAG |
| 检索即工具（Retrieval as Tool） | 将Retriever封装为Agent可调用的Tool | 第9章RAG、第13章Tools |
| 多知识库路由 | Agent自主选择目标知识库 | 第9章RAG |
| 自主评估RAG | 检索→评估→二次检索闭环 | 第9章RAG |
| 反思（Reflection） | 生成者-反思者双角色迭代 | 第24章设计模式 |
| 规划-执行-反思（Plan-Execute-Reflect） | 三阶段结构化任务解决范式 | 第24章设计模式 |
| 分解-征服（Divide-and-Conquer） | 层级化任务拆解+子图执行 | 第24章设计模式 |
| 输出验证（Output Validation） | Pydantic模型验证+格式自校验 | 第16章Agent基础 |
| 幻觉检测（Hallucination Detection） | 基于工具结果的事实性核查 | 第29章评估 |
| 护栏（Guardrails） | 强制执行输出约束的检查系统 | 第30章安全合规 |
| 可预测性设计（Predictability） | 确定性节点+模型决策节点分离 | 第35章架构设计 |

---

## 17.6 常见误区与避坑指南

| 误区 | 正确做法 |
|------|----------|
| 工具描述只写一句话，如"搜索信息" | 工具描述应包含适用场景、不适用场景、参数约束和示例，这是模型选择工具的唯一依据 |
| 将20个工具全部绑定给模型，不做路由 | 工具数量超过10个时应引入路由策略，先分类再选工具，降低模型决策难度 |
| 对所有工具都启用并行调用 | 只有无数据依赖的工具才应并行执行；有依赖关系的工具必须串行，否则后续工具会因缺少输入而失败 |
| Agent每次都直接拿用户原始问题做检索 | 用户问题的表述方式通常不是最佳检索查询，应引入查询改写节点优化检索效果 |
| 反思模式中只使用一个模型实例 | 生成者和反思者应使用不同的系统提示词（甚至不同的temperature），避免"自我评价偏差" |
| Plan-Execute-Reflect中没有重规划路径 | 反思节点必须能触发重新规划，否则当执行过程中遇到意外时Agent无法自适应调整 |
| 只依赖模型生成输出，不做任何验证 | 生产环境必须在Agent输出后添加验证节点（Pydantic验证、幻觉检测、护栏检查），模型输出不可直接传递到下游 |
| 将安全检查也交给模型决策 | 安全过滤、敏感信息检测等关键环节应使用确定性节点（正则匹配、规则引擎），不能依赖模型"自觉" |
| 反思迭代没有设置终止条件 | 必须设置质量阈值和最大迭代次数双重终止条件，否则可能陷入无限循环 |
| 工具执行失败时直接抛出异常 | 工具执行节点应捕获异常并将错误信息作为ToolMessage反馈给模型，让模型自主决定重试、降级或告知用户 |
