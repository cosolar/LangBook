# 第35章 LLM应用架构设计模式

> **章节概述**：本章从架构设计视角系统讲解LLM应用的设计原则、经典架构模式与LLM应用特有的设计模式。前述章节聚焦于LangChain与LangGraph的框架使用与底层原理，但构建生产级LLM应用不仅需要掌握框架工具，更需要建立正确的架构思维。LLM应用与传统Web应用在架构层面存在本质差异：LLM调用具有高延迟与不确定性、提示词工程引入了新的"编程"范式、检索增强生成模糊了数据层与计算层的边界、多智能体协作挑战了传统的服务拆分策略。本章将从关注点分离、可扩展性、可观测性、容错弹性四大设计原则出发，深入剖析单体架构、微服务架构、事件驱动架构与分层架构在LLM场景下的适配与变体，重点讲解编排器模式、路由器模式、缓存代理模式、级联模式与仲裁者模式五种LLM应用特有设计模式，最终覆盖知识库架构、会话存储架构与可扩展性设计的工程实践。
>
> **前置知识**：第4章核心概念总览（理解LangChain组件体系）、第9章RAG实战（掌握检索增强生成流程）、第16章Agent基础（理解智能体决策循环）、第20章LangGraph架构（理解图编排设计哲学）、第34章框架底层原理（理解Runnable与Callbacks机制）
>
> **环境与口径**：本章示例基于 LangChain 1.x / LangGraph 1.x，运行环境为 Python 3.13+；代码中的模型名统一从环境变量 `OPENAI_MODEL` 读取（配置见 0.5 节），示例默认省略 `import os` 等导入细节。
>
> **学习目标**：
> - 掌握LLM应用架构设计的四大核心原则，理解LLM应用与传统Web应用的架构差异
> - 熟练运用单体架构、微服务架构、事件驱动架构与分层架构，理解各架构在LLM场景下的适配与变体
> - 深入理解编排器模式、路由器模式、缓存代理模式、级联模式与仲裁者模式五种LLM特有设计模式
> - 掌握知识库架构、会话存储架构与向量数据库选型的工程实践
> - 理解水平扩展、读写分离与异步处理等可扩展性设计策略在LLM场景下的应用

---

## 35.1 架构设计原则

LLM应用的架构设计需要遵循一组特定的原则，这些原则既继承了传统分布式系统的设计智慧，又针对LLM的独特性质进行了适配。本节将系统阐述四大核心设计原则。

### 35.1.1 关注点分离：模型、编排、数据、接口

**关注点分离（Separation of Concerns）**是软件架构设计的基础原则。在LLM应用中，这一原则体现为四个核心关注点的清晰划分：

**模型层（Model Layer）**：负责与大语言模型的交互，包括提示词构造、模型调用、响应解析。这一层的职责是屏蔽不同模型API的差异，对上层提供统一的调用接口。

**编排层（Orchestration Layer）**：负责工作流的编排与调度，包括链式调用、条件路由、循环控制、并行执行。这一层的职责是将业务逻辑分解为可组合的执行步骤。

**数据层（Data Layer）**：负责知识的存储与检索，包括文档管理、向量索引、会话历史、检查点持久化。这一层的职责是提供高效的知识访问与状态管理能力。

**接口层（Interface Layer）**：负责与外部系统的交互，包括API网关、WebSocket服务、消息队列消费者。这一层的职责是处理协议转换、认证授权与流量控制。

```python
"""
关注点分离的架构实践：四层分离的LLM应用骨架。
"""
from typing import Any, Dict, List, Optional
from abc import ABC, abstractmethod

# ──────────── 模型层 ────────────

class ModelService:
    """
    模型层：封装LLM调用逻辑，屏蔽API差异。
    上层只需调用generate()方法，无需关心底层使用哪个模型。
    """

    def __init__(self, model_name: str | None = None):
        from langchain_openai import ChatOpenAI
        self.llm = ChatOpenAI(model=model_name or os.getenv("OPENAI_MODEL"), temperature=0)

    def generate(self, prompt: str, **kwargs) -> str:
        """统一的模型调用接口。"""
        response = self.llm.invoke(prompt, **kwargs)
        return response.content

    def generate_with_context(self, prompt: str, context: str, **kwargs) -> str:
        """带上下文的模型调用接口。"""
        full_prompt = f"参考信息：\n{context}\n\n问题：{prompt}"
        return self.generate(full_prompt, **kwargs)

# ──────────── 编排层 ────────────

class OrchestrationService:
    """
    编排层：负责工作流的编排与调度。
    不直接调用模型，而是通过模型层间接调用。
    """

    def __init__(self, model_service: ModelService, data_service: "DataService"):
        self.model = model_service
        self.data = data_service

    def rag_query(self, question: str) -> Dict[str, Any]:
        """RAG查询编排：检索 → 生成 → 返回。"""
        # 步骤1：从数据层检索相关文档
        documents = self.data.search(question, top_k=5)
        context = "\n".join(doc.page_content for doc in documents)

        # 步骤2：通过模型层生成回答
        answer = self.model.generate_with_context(question, context)

        return {
            "question": question,
            "answer": answer,
            "sources": [doc.metadata for doc in documents],
        }

# ──────────── 数据层 ────────────

class DataService:
    """
    数据层：负责知识的存储与检索。
    对上层提供search()接口，屏蔽底层向量数据库的差异。
    """

    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def search(self, query: str, top_k: int = 5) -> List[Any]:
        """检索相关文档。"""
        return self.vectorstore.similarity_search(query, k=top_k)

    def ingest(self, documents: List[Any]) -> None:
        """导入文档到知识库。"""
        self.vectorstore.add_documents(documents)

# ──────────── 接口层 ────────────

class APIService:
    """
    接口层：负责HTTP API的暴露与请求处理。
    不包含业务逻辑，只负责协议转换与参数校验。
    """

    def __init__(self, orchestration: OrchestrationService):
        self.orchestration = orchestration

    def handle_query(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """处理查询请求。"""
        question = request.get("question", "")
        if not question:
            return {"error": "问题不能为空"}

        result = self.orchestration.rag_query(question)
        return {"status": "success", "data": result}
```

**关注点分离的核心收益**：

1. **可替换性**：模型层可以无缝切换不同的大模型（如从一种闭源模型切换到另一种），不影响编排层和接口层
2. **可测试性**：每一层可以独立测试，模型层可以使用FakeListLLM模拟，数据层可以使用内存向量库
3. **可演进性**：各层可以独立演进，如数据层从FAISS迁移到Milvus，不影响其他层

### 35.1.2 可扩展性设计：插件化与模块化

LLM应用的可扩展性设计需要应对两类变化：**功能扩展**（新增工具、新增检索源、新增模型）和**性能扩展**（并发量增长、数据量增长、请求量增长）。

**插件化设计**是应对功能扩展的核心策略。其核心思想是：**将可变部分抽象为插件接口，通过注册机制动态加载**。

```python
"""
插件化设计实践：可扩展的工具注册与调度系统。
"""
from typing import Any, Callable, Dict, List, Optional, Type
from pydantic import BaseModel, Field

class ToolPlugin(BaseModel):
    """工具插件定义。"""
    name: str = Field(..., description="工具名称")
    description: str = Field(..., description="工具描述")
    handler: Callable = Field(..., description="工具处理函数")
    enabled: bool = Field(default=True, description="是否启用")

    class Config:
        arbitrary_types_allowed = True

class ToolRegistry:
    """
    工具注册中心：支持动态注册、发现与调度工具插件。
    新增工具只需调用register()方法，无需修改调度逻辑。
    """

    def __init__(self):
        self._tools: Dict[str, ToolPlugin] = {}

    def register(self, tool: ToolPlugin) -> None:
        """注册工具插件。"""
        self._tools[tool.name] = tool
        print(f"[注册] 工具 '{tool.name}' 已注册")

    def unregister(self, name: str) -> None:
        """注销工具插件。"""
        if name in self._tools:
            del self._tools[name]
            print(f"[注销] 工具 '{name}' 已注销")

    def get_tool(self, name: str) -> Optional[ToolPlugin]:
        """获取指定工具。"""
        tool = self._tools.get(name)
        if tool and tool.enabled:
            return tool
        return None

    def list_tools(self, enabled_only: bool = True) -> List[ToolPlugin]:
        """列出所有工具。"""
        tools = list(self._tools.values())
        if enabled_only:
            tools = [t for t in tools if t.enabled]
        return tools

    def get_tools_description(self) -> str:
        """生成工具描述列表，供LLM的function calling使用。"""
        descriptions = []
        for tool in self.list_tools():
            descriptions.append(f"- {tool.name}: {tool.description}")
        return "\n".join(descriptions)

# 使用示例
registry = ToolRegistry()

# 注册工具插件
registry.register(ToolPlugin(
    name="web_search",
    description="搜索互联网获取最新信息",
    handler=lambda query: f"搜索结果：{query}",
))

registry.register(ToolPlugin(
    name="calculator",
    description="执行数学计算",
    handler=lambda expr: eval(expr),
))

# 动态发现与调度
tool = registry.get_tool("web_search")
if tool:
    result = tool.handler("LangChain最新版本")
    print(result)
```

**模块化设计**是插件化的补充，强调将系统分解为高内聚、低耦合的模块。在LLM应用中，典型的模块划分包括：

| 模块 | 职责 | 依赖 |
|------|------|------|
| 核心推理模块 | LLM调用、提示词管理 | 模型API |
| 知识检索模块 | 文档管理、向量检索 | 向量数据库 |
| 工具执行模块 | 工具注册、调用、结果处理 | 外部API |
| 会话管理模块 | 对话历史、状态持久化 | 数据库 |
| 监控告警模块 | Token统计、延迟追踪、异常告警 | 日志系统 |

### 35.1.3 可观测性设计：全链路追踪

LLM应用的可观测性比传统应用更为重要，因为LLM的输出具有不确定性，仅靠单元测试无法覆盖所有场景。**全链路追踪（Distributed Tracing）**是LLM应用可观测性的核心手段。

```python
"""
全链路追踪设计实践：基于LangSmith的追踪体系。
"""
import time
import uuid
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

@dataclass
class TraceSpan:
    """
    追踪跨度：记录一个操作的完整信息。
    """
    trace_id: str                    # 全局追踪ID
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    operation: str = ""              # 操作名称
    start_time: float = 0.0
    end_time: float = 0.0
    input_data: Any = None
    output_data: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    children: List["TraceSpan"] = field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        """耗时（毫秒）。"""
        return (self.end_time - self.start_time) * 1000

    def add_child(self, child: "TraceSpan") -> None:
        """添加子跨度。"""
        self.children.append(child)

class TracingService:
    """
    追踪服务：管理追踪跨度的创建与收集。
    """

    def __init__(self):
        self._traces: Dict[str, TraceSpan] = {}

    def start_trace(self, operation: str, input_data: Any = None) -> TraceSpan:
        """开始一个新的追踪。"""
        trace_id = str(uuid.uuid4())[:8]
        span = TraceSpan(
            trace_id=trace_id,
            operation=operation,
            start_time=time.time(),
            input_data=input_data,
        )
        self._traces[trace_id] = span
        return span

    def start_span(self, parent: TraceSpan, operation: str,
                    input_data: Any = None) -> TraceSpan:
        """在父跨度下创建子跨度。"""
        span = TraceSpan(
            trace_id=parent.trace_id,
            operation=operation,
            start_time=time.time(),
            input_data=input_data,
        )
        parent.add_child(span)
        return span

    def end_span(self, span: TraceSpan, output_data: Any = None) -> None:
        """结束跨度。"""
        span.end_time = time.time()
        span.output_data = output_data

    def get_trace(self, trace_id: str) -> Optional[TraceSpan]:
        """获取追踪详情。"""
        return self._traces.get(trace_id)

    def print_trace(self, span: TraceSpan, indent: int = 0) -> None:
        """打印追踪树。"""
        prefix = "  " * indent
        print(f"{prefix}[{span.operation}] {span.duration_ms:.1f}ms")
        for child in span.children:
            self.print_trace(child, indent + 1)

# 使用示例
tracer = TracingService()

# 模拟RAG查询的全链路追踪
root = tracer.start_trace("rag_query", input_data="LangChain是什么？")

# 追踪检索步骤
retrieve_span = tracer.start_span(root, "retrieve", input_data="LangChain是什么？")
time.sleep(0.1)  # 模拟检索耗时
tracer.end_span(retrieve_span, output_data="3 documents found")

# 追踪生成步骤
generate_span = tracer.start_span(root, "generate", input_data="prompt with context")
time.sleep(0.2)  # 模拟生成耗时
tracer.end_span(generate_span, output_data="LangChain是一个...")

tracer.end_span(root, output_data="回答生成完成")

# 打印追踪树
tracer.print_trace(root)
# 输出：
# [rag_query] 300.5ms
#   [retrieve] 100.2ms
#   [generate] 200.3ms
```

**LLM应用可观测性的三大支柱**：

1. **追踪（Tracing）**：记录请求在系统中的完整路径，包括每一步的输入、输出与耗时
2. **指标（Metrics）**：聚合关键业务指标，如Token消耗量、平均响应时间、缓存命中率
3. **日志（Logging）**：记录详细的调试信息，如完整的提示词、模型参数、异常堆栈

### 35.1.4 容错与弹性设计

LLM应用的容错设计面临独特挑战：模型API可能超时或限流、输出可能格式错误或包含幻觉、工具调用可能失败。**弹性设计（Resilience Design）**的目标是确保系统在面对这些不确定性时仍能提供可接受的服务质量。

```python
"""
容错与弹性设计实践：重试、降级与熔断。
"""
import time
import asyncio
from typing import Any, Callable, Optional
from dataclasses import dataclass

@dataclass
class RetryConfig:
    """重试配置。"""
    max_retries: int = 3             # 最大重试次数
    base_delay: float = 1.0          # 基础延迟（秒）
    max_delay: float = 30.0          # 最大延迟（秒）
    exponential_base: float = 2.0    # 指数退避基数

class ResilientModelService:
    """
    弹性模型服务：封装重试、降级与熔断逻辑。
    """

    def __init__(
        self,
        primary_model: Any,
        fallback_model: Optional[Any] = None,
        retry_config: Optional[RetryConfig] = None,
    ):
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.retry_config = retry_config or RetryConfig()
        self._failure_count = 0
        self._circuit_open = False
        self._circuit_open_time = 0.0

    def generate(self, prompt: str, **kwargs) -> str:
        """
        带弹性保护的生成方法。
        执行流程：熔断检查 → 重试调用 → 降级处理
        """
        # 熔断检查
        if self._circuit_open:
            if time.time() - self._circuit_open_time > 60:
                # 熔断恢复：尝试半开状态
                self._circuit_open = False
                self._failure_count = 0
            else:
                # 熔断中：直接降级
                return self._fallback(prompt, **kwargs)

        # 重试调用
        last_error = None
        for attempt in range(self.retry_config.max_retries):
            try:
                result = self.primary_model.invoke(prompt, **kwargs)
                self._failure_count = 0  # 成功后重置失败计数
                return result.content
            except Exception as e:
                last_error = e
                self._failure_count += 1

                # 指数退避
                delay = min(
                    self.retry_config.base_delay * (
                        self.retry_config.exponential_base ** attempt
                    ),
                    self.retry_config.max_delay,
                )
                print(f"[重试] 第{attempt + 1}次重试，{delay:.1f}s后重试，原因：{e}")
                time.sleep(delay)

        # 重试耗尽：触发熔断
        if self._failure_count >= 5:
            self._circuit_open = True
            self._circuit_open_time = time.time()
            print("[熔断] 主模型熔断开启，后续请求将降级处理")

        # 降级处理
        return self._fallback(prompt, **kwargs)

    def _fallback(self, prompt: str, **kwargs) -> str:
        """降级处理：使用备用模型或返回预设回答。"""
        if self.fallback_model:
            try:
                result = self.fallback_model.invoke(prompt, **kwargs)
                return result.content
            except Exception as e:
                print(f"[降级] 备用模型也失败：{e}")

        return "抱歉，当前服务暂时不可用，请稍后重试。"
```

**容错设计的核心策略**：

| 策略 | 适用场景 | 实现要点 |
|------|----------|----------|
| 重试 | 临时性故障（网络超时、API限流） | 指数退避 + 抖动，避免重试风暴 |
| 降级 | 主模型不可用 | 备用模型或预设回答，保证基本可用性 |
| 熔断 | 持续性故障 | 失败计数超过阈值后熔断，定期尝试恢复 |
| 超时 | 所有外部调用 | 设置合理的超时时间，避免无限等待 |
| 幂等 | 重试场景 | 确保重复调用不会产生副作用 |

### 35.1.5 四类应用架构模式：边界、组合与演进

抛开框架实现，生产级 LLM 应用常见的架构模式可归为四类：**RAG 知识增强**、**Agent 自主决策**、**工作流编排**、**模型网关**。它们不是互斥选项，而是按职责边界组合在一起。

| 模式 | 核心职责 | 适用边界 | 典型失败模式 |
|------|----------|----------|-------------|
| **RAG 知识增强** | 把外部知识引入生成过程 | 事实性问答、知识更新频繁、答案需要可溯源 | 检索不到、检索噪声过大、上下文超出窗口 |
| **Agent 自主决策** | 自主规划步骤并调用工具 | 目标开放、执行步骤事先无法枚举 | 循环失控、工具误用、调用成本不可控 |
| **工作流编排** | 串联固定或半固定的执行步骤 | 流程可枚举、需要可控与可审计 | 分支僵化、难以覆盖例外场景 |
| **模型网关** | 统一模型接入、路由、缓存、限流与降级 | 多模型并存、需要集中治理 | 网关成为单点、治理策略与业务逻辑耦合 |

**组合方式**：模型网关横切在所有链路之上；RAG 作为 Agent 与工作流共同的知识来源；Agent 可以嵌套在工作流的某个节点中；工作流则为 Agent 提供外层约束与审计边界。如图 35-1 所示，四类模式通过这种层次关系配合，而不是各自独立部署一套系统。

```mermaid
flowchart TB
    GW["模型网关：接入、路由、缓存、限流、降级"]
    subgraph APP["应用链路"]
        RAG["RAG 知识增强"]
        AG["Agent 自主决策"]
        WF["工作流编排"]
    end
    GW --> APP
    WF --> RAG
    WF --> AG
    AG --> RAG
```

<p align="center"><b>图 35-1 四类架构模式的边界与组合关系</b></p>

**演进路径**：架构通常从单链（Prompt → LLM → 解析）起步，流程变复杂后引入编排图（显式状态、分支、循环与检查点），当出现明确的分工协作需求时再走向多智能体。演进的触发条件是流程复杂度、可观测性要求与团队规模，而不是技术新潮；过早拆成多智能体，会显著增加调试链路与调用成本。

在具体项目中选择哪一类模式，可以按图 35-2 的决策顺序判断：先看是否依赖外部私有知识，再看是否需要动态规划与工具调用，最后看流程能否枚举；多模型并存时再叠加模型网关。

```mermaid
flowchart TD
    Q1{"回答是否依赖外部私有知识?"}
    Q1 -->|"是"| R1["优先 RAG"]
    Q1 -->|"否"| Q2{"步骤是否需要动态规划与工具调用?"}
    Q2 -->|"是"| A1["Agent，外层套工作流约束"]
    Q2 -->|"否"| Q3{"流程步骤是否可以枚举?"}
    Q3 -->|"是"| W1["工作流编排"]
    Q3 -->|"否"| A2["轻量 Agent 或单链"]
    GW["多模型并存时叠加模型网关"]
```

<p align="center"><b>图 35-2 架构模式选择决策树</b></p>

---

## 35.2 经典架构模式

LLM应用的架构选择需要根据应用规模、团队能力与业务需求进行权衡。本节将分析四种经典架构模式在LLM场景下的适配与变体。

### 35.2.1 单体架构：简单应用的快速构建

**单体架构（Monolithic Architecture）**将所有功能模块打包在一个部署单元中。对于LLM应用，单体架构意味着模型调用、检索、编排、API服务都在同一个进程中运行。

**适用场景**：原型验证、内部工具、低并发场景、团队规模较小

```python
"""
单体架构的LLM应用示例：所有功能在一个进程中运行。
"""
from fastapi import FastAPI
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

app = FastAPI()

# ──────────── 全局初始化（应用启动时执行） ────────────

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_texts(["示例文档内容"], embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的问答助手，请基于以下上下文回答问题：\n{context}"),
    ("human", "{question}"),
])

chain = retriever | prompt | llm

# ──────────── API端点 ────────────

@app.post("/query")
async def query(question: str):
    """查询端点：直接调用链式组合。"""
    response = chain.invoke({"question": question})
    return {"answer": response.content}

@app.post("/ingest")
async def ingest(texts: list[str]):
    """导入端点：直接操作向量库。"""
    vectorstore.add_texts(texts)
    return {"status": "success", "count": len(texts)}
```

**单体架构的优劣势分析**：

| 维度 | 优势 | 劣势 |
|------|------|------|
| 开发效率 | 无服务间通信开销，调试简单 | 代码耦合度高，修改风险大 |
| 部署运维 | 单一部署单元，运维简单 | 无法按模块独立扩缩容 |
| 性能 | 进程内调用，延迟最低 | 资源竞争，一个模块的故障影响全局 |
| 团队协作 | 适合小团队快速迭代 | 代码冲突频繁，不适合大团队 |

### 35.2.2 微服务架构：大模型服务的拆分策略

**微服务架构（Microservices Architecture）**将系统拆分为多个独立部署的服务，每个服务负责一个业务领域。在LLM应用中，微服务架构的关键挑战是**服务边界的划分**——拆得太细会增加通信开销，拆得太粗会失去微服务的优势。

**LLM应用的推荐拆分策略**：

```
┌─────────────────────────────────────────────────────┐
│                    API 网关                           │
│              （路由、认证、限流）                       │
└──────────┬──────────┬──────────┬────────────────────┘
           │          │          │
    ┌──────↓──┐ ┌─────↓────┐ ┌──↓──────────┐
    │ 对话服务 │ │ 检索服务  │ │ 工具执行服务 │
    │         │ │          │ │             │
    │ LLM调用 │ │ 向量检索  │ │ 工具注册    │
    │ 提示词  │ │ 文档管理  │ │ 工具调度    │
    │ 会话管理│ │ 切分嵌入  │ │ 结果处理    │
    └─────────┘ └──────────┘ └─────────────┘
           │          │          │
    ┌──────↓──────────↓──────────↓──────────┐
    │            共享基础设施层               │
    │  消息队列 │ 配置中心 │ 服务注册与发现   │
    └───────────────────────────────────────┘
```

```python
"""
微服务架构的LLM应用示例：对话服务与检索服务分离。
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx

# ──────────── 对话服务（独立部署） ────────────

class QueryRequest(BaseModel):
    question: str
    session_id: str = "default"

chat_app = FastAPI(title="对话服务")

@chat_app.post("/chat")
async def chat(request: QueryRequest):
    """
    对话端点：调用检索服务获取上下文，再调用LLM生成回答。
    """
    # 调用检索服务
    async with httpx.AsyncClient() as client:
        search_response = await client.post(
            "http://retrieval-service:8001/search",
            json={"query": request.question, "top_k": 5},
        )
        if search_response.status_code != 200:
            raise HTTPException(status_code=500, detail="检索服务不可用")
        search_result = search_response.json()

    # 构造提示词并调用LLM
    context = "\n".join(search_result["documents"])
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"))
    prompt = f"基于以下上下文回答问题：\n{context}\n\n问题：{request.question}"
    response = llm.invoke(prompt)

    return {"answer": response.content, "sources": search_result["sources"]}

# ──────────── 检索服务（独立部署） ────────────

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

retrieval_app = FastAPI(title="检索服务")

@retrieval_app.post("/search")
async def search(request: SearchRequest):
    """
    检索端点：从向量数据库中检索相关文档。
    """
    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings

    vectorstore = FAISS.load_local("index", OpenAIEmbeddings(),
                                    allow_dangerous_deserialization=True)
    docs = vectorstore.similarity_search(request.query, k=request.top_k)

    return {
        "documents": [doc.page_content for doc in docs],
        "sources": [doc.metadata for doc in docs],
    }
```

**微服务架构的关键决策**：

1. **服务粒度**：按业务领域拆分（对话、检索、工具），而非按技术层拆分（避免分布式单体）
2. **通信方式**：同步调用使用gRPC/REST，异步调用使用消息队列
3. **数据一致性**：每个服务拥有独立的数据存储，通过事件驱动保证最终一致性

### 35.2.3 事件驱动架构：异步工作流

**事件驱动架构（Event-Driven Architecture）**通过事件的生产与消费实现服务间的松耦合。在LLM应用中，事件驱动架构特别适合处理长时间运行的推理任务（如文档摘要、批量翻译、多轮分析）。

```python
"""
事件驱动架构的LLM应用示例：异步文档处理流水线。
"""
import asyncio
from typing import Any, Callable, Dict, List
from dataclasses import dataclass, field
from enum import Enum

class EventType(str, Enum):
    """事件类型枚举。"""
    DOCUMENT_UPLOADED = "document_uploaded"
    DOCUMENT_CHUNKED = "document_chunked"
    CHUNK_EMBEDDED = "chunk_embedded"
    INDEX_COMPLETED = "index_completed"
    QUERY_SUBMITTED = "query_submitted"
    QUERY_COMPLETED = "query_completed"

@dataclass
class Event:
    """事件定义。"""
    type: EventType
    payload: Dict[str, Any]
    timestamp: float = 0.0

class EventBus:
    """
    事件总线：管理事件的发布与订阅。
    支持多个订阅者监听同一事件类型。
    """

    def __init__(self):
        self._subscribers: Dict[EventType, List[Callable]] = {}

    def subscribe(self, event_type: EventType, handler: Callable) -> None:
        """订阅事件。"""
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(handler)

    async def publish(self, event: Event) -> None:
        """发布事件，通知所有订阅者。"""
        handlers = self._subscribers.get(event.type, [])
        import time
        event.timestamp = time.time()
        for handler in handlers:
            try:
                await handler(event)
            except Exception as e:
                print(f"[事件处理异常] {event.type}: {e}")

# ──────────── 事件处理器 ────────────

async def on_document_uploaded(event: Event) -> None:
    """文档上传事件处理：触发切分。"""
    doc_content = event.payload["content"]
    print(f"[切分] 开始切分文档，长度：{len(doc_content)}")
    # 模拟切分逻辑
    chunks = [doc_content[i:i+500] for i in range(0, len(doc_content), 500)]
    # 发布切分完成事件
    await event_bus.publish(Event(
        type=EventType.DOCUMENT_CHUNKED,
        payload={"chunks": chunks, "doc_id": event.payload["doc_id"]},
    ))

async def on_document_chunked(event: Event) -> None:
    """文档切分事件处理：触发嵌入。"""
    chunks = event.payload["chunks"]
    print(f"[嵌入] 开始嵌入 {len(chunks)} 个文本块")
    # 模拟嵌入逻辑
    await event_bus.publish(Event(
        type=EventType.CHUNK_EMBEDDED,
        payload={"doc_id": event.payload["doc_id"], "chunk_count": len(chunks)},
    ))

async def on_chunk_embedded(event: Event) -> None:
    """嵌入完成事件处理：触发索引构建。"""
    print(f"[索引] 文档 {event.payload['doc_id']} 索引构建完成")
    await event_bus.publish(Event(
        type=EventType.INDEX_COMPLETED,
        payload={"doc_id": event.payload["doc_id"]},
    ))

# ──────────── 初始化事件总线 ────────────

event_bus = EventBus()
event_bus.subscribe(EventType.DOCUMENT_UPLOADED, on_document_uploaded)
event_bus.subscribe(EventType.DOCUMENT_CHUNKED, on_document_chunked)
event_bus.subscribe(EventType.CHUNK_EMBEDDED, on_chunk_embedded)

# ──────────── 触发事件 ────────────

async def main():
    await event_bus.publish(Event(
        type=EventType.DOCUMENT_UPLOADED,
        payload={"doc_id": "doc-001", "content": "这是一份很长的文档..." * 100},
    ))

# asyncio.run(main())
```

**事件驱动架构在LLM场景下的优势**：

1. **解耦**：文档上传、切分、嵌入、索引各环节松耦合，可独立演进
2. **异步**：长时间运行的推理任务不阻塞主线程，提升用户体验
3. **可扩展**：每个事件处理器可以独立扩缩容
4. **可观测**：事件流天然提供完整的处理链路追踪

### 35.2.4 分层架构：接入层→编排层→模型层→数据层

**分层架构（Layered Architecture）**是LLM应用最常用的架构模式，它将系统分为四个水平层，每层只依赖其下层。这一架构在前述"关注点分离"原则的基础上，进一步明确了层间依赖关系与通信规范。

```
┌─────────────────────────────────────────┐
│           接入层（API Gateway）          │
│  HTTP/WebSocket │ 认证授权 │ 限流熔断    │
├─────────────────────────────────────────┤
│           编排层（Orchestration）         │
│  LangGraph工作流 │ Agent调度 │ 状态管理   │
├─────────────────────────────────────────┤
│           模型层（Model Service）         │
│  LLM调用 │ 提示词模板 │ 输出解析         │
├─────────────────────────────────────────┤
│           数据层（Data Service）          │
│  向量检索 │ 文档存储 │ 会话持久化         │
└─────────────────────────────────────────┘
```

```python
"""
分层架构的LLM应用完整示例。
"""
from typing import Any, Dict, List, Optional
from abc import ABC, abstractmethod

# ──────────── 数据层 ────────────

class DataLayer:
    """
    数据层：提供知识的存储与检索能力。
    对上层暴露search()和ingest()接口。
    """

    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """检索相关文档。"""
        docs = self.vectorstore.similarity_search(query, k=top_k)
        return [{"content": d.page_content, "metadata": d.metadata} for d in docs]

    def ingest(self, texts: List[str], metadatas: Optional[List[Dict]] = None) -> int:
        """导入文档。"""
        self.vectorstore.add_texts(texts, metadatas=metadatas)
        return len(texts)

# ──────────── 模型层 ────────────

class ModelLayer:
    """
    模型层：封装LLM调用逻辑。
    对上层暴露generate()和generate_with_context()接口。
    """

    def __init__(self, model_name: str | None = None):
        from langchain_openai import ChatOpenAI
        self.llm = ChatOpenAI(model=model_name or os.getenv("OPENAI_MODEL"), temperature=0)

    def generate(self, prompt: str, **kwargs) -> str:
        """生成回答。"""
        return self.llm.invoke(prompt, **kwargs).content

    def generate_with_context(self, question: str, context: str) -> str:
        """带上下文生成回答。"""
        prompt = f"基于以下参考信息回答问题：\n\n{context}\n\n问题：{question}"
        return self.generate(prompt)

# ──────────── 编排层 ────────────

class OrchestrationLayer:
    """
    编排层：协调模型层与数据层完成业务逻辑。
    不直接处理HTTP请求，只负责业务编排。
    """

    def __init__(self, model: ModelLayer, data: DataLayer):
        self.model = model
        self.data = data

    def rag_query(self, question: str) -> Dict[str, Any]:
        """RAG查询编排。"""
        documents = self.data.search(question)
        context = "\n\n".join(d["content"] for d in documents)
        answer = self.model.generate_with_context(question, context)
        return {"answer": answer, "sources": documents}

    def simple_query(self, question: str) -> Dict[str, Any]:
        """简单查询编排（不检索）。"""
        answer = self.model.generate(question)
        return {"answer": answer}

# ──────────── 接入层 ────────────

class APILayer:
    """
    接入层：处理HTTP请求，调用编排层。
    只负责协议转换与参数校验，不包含业务逻辑。
    """

    def __init__(self, orchestration: OrchestrationLayer):
        self.orchestration = orchestration

    def handle_query(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """处理查询请求。"""
        question = request.get("question", "").strip()
        use_rag = request.get("use_rag", True)

        if not question:
            return {"error": "问题不能为空", "status": 400}

        try:
            if use_rag:
                result = self.orchestration.rag_query(question)
            else:
                result = self.orchestration.simple_query(question)
            return {"status": 200, "data": result}
        except Exception as e:
            return {"error": str(e), "status": 500}
```

**分层架构的严格依赖规则**：上层可以调用下层的接口，但下层不能调用上层。这一规则确保了：

- 数据层不依赖模型层（向量库不关心谁在调用它）
- 模型层不依赖编排层（LLM调用不关心业务逻辑）
- 编排层不依赖接入层（业务逻辑不关心请求来源）
---

## 35.3 LLM应用特有模式

LLM应用的架构设计不仅需要借鉴传统模式，更需要针对LLM的独特性质设计专门的架构模式。本节将深入讲解五种LLM应用特有的设计模式。

### 35.3.1 编排器模式（Orchestrator Pattern）

**编排器模式**是LLM应用最核心的架构模式。一个中央编排器负责接收用户请求，协调多个专业模块（检索器、生成器、工具执行器等）完成复杂任务。LangGraph的StateGraph本质上就是编排器模式的框架化实现。

**模式结构**：

```
用户请求
    │
    ↓
┌──────────────┐
│   编排器      │ ← 中央决策与调度
│  (Orchestrator)│
└──┬───┬───┬──┘
   │   │   │
   ↓   ↓   ↓
 ┌───┐┌───┐┌───┐
 │检索││生成││工具│ ← 专业模块
 │器  ││器  ││执行│
 └───┘└───┘└───┘
```

```python
"""
编排器模式实战：基于LangGraph的多步骤研究助手。
"""
from typing import Annotated, TypedDict
import operator

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

# ──────────── 状态定义 ────────────

class ResearchState(TypedDict):
    """研究助手状态。"""
    question: str
    search_queries: list[str]
    search_results: Annotated[list[str], operator.add]
    analysis: str
    final_report: str

# ──────────── 编排器节点 ────────────

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

def plan_search(state: ResearchState) -> dict:
    """
    规划节点：分析问题，生成搜索查询。
    这是编排器的"决策"环节。
    """
    response = llm.invoke(
        f"针对以下问题，生成3个最有效的搜索查询词，每行一个：\n{state['question']}"
    )
    queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
    return {"search_queries": queries}

def execute_search(state: ResearchState) -> dict:
    """
    搜索节点：执行搜索查询。
    这是编排器的"执行"环节。
    """
    results = []
    for query in state["search_queries"]:
        # 模拟搜索结果
        results.append(f"关于'{query}'的搜索结果：相关文档1，相关文档2")
    return {"search_results": results}

def analyze_results(state: ResearchState) -> dict:
    """
    分析节点：综合分析搜索结果。
    这是编排器的"整合"环节。
    """
    all_results = "\n".join(state["search_results"])
    response = llm.invoke(
        f"基于以下搜索结果，进行深入分析：\n{all_results}\n\n原始问题：{state['question']}"
    )
    return {"analysis": response.content}

def generate_report(state: ResearchState) -> dict:
    """
    报告节点：生成最终研究报告。
    这是编排器的"输出"环节。
    """
    response = llm.invoke(
        f"基于分析结果，撰写一份结构化的研究报告：\n{state['analysis']}"
    )
    return {"final_report": response.content}

# ──────────── 构建编排图 ────────────

graph = StateGraph(ResearchState)
graph.add_node("plan", plan_search)
graph.add_node("search", execute_search)
graph.add_node("analyze", analyze_results)
graph.add_node("report", generate_report)

graph.add_edge(START, "plan")
graph.add_edge("plan", "search")
graph.add_edge("search", "analyze")
graph.add_edge("analyze", "report")
graph.add_edge("report", END)

orchestrator = graph.compile()

# 执行
result = orchestrator.invoke({
    "question": "LangGraph与LangChain的区别是什么？",
    "search_queries": [],
    "search_results": [],
    "analysis": "",
    "final_report": "",
})

print(result["final_report"])
```

**编排器模式的设计要点**：

1. **状态驱动**：编排器通过共享状态协调各模块，而非通过直接调用
2. **可中断**：每个节点执行后可以暂停（通过Checkpointer），支持人工审批
3. **可回溯**：状态快照支持时间旅行调试，可以回退到任意步骤重新执行

### 35.3.2 路由器模式（Router Pattern）

**路由器模式**根据用户请求的特征，将其路由到最合适的处理链路。这一模式在LLM应用中尤为重要，因为不同类型的请求需要不同的处理策略——简单问答直接调用LLM、知识查询走RAG链路、复杂推理走Agent链路。

```python
"""
路由器模式实战：智能请求分发系统。
"""
from typing import Any, Dict, Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

class RouteDecision(BaseModel):
    """路由决策结果。"""
    route: Literal["simple_qa", "rag_query", "agent_task"] = Field(
        description="路由目标：simple_qa=简单问答，rag_query=知识查询，agent_task=复杂任务"
    )
    reason: str = Field(description="路由原因")

class QueryRouter:
    """
    查询路由器：根据问题特征选择最佳处理链路。
    """

    def __init__(self):
        self.llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
        self.router_llm = self.llm.with_structured_output(RouteDecision)

    def route(self, question: str) -> Dict[str, Any]:
        """
        路由决策：分析问题特征，选择处理链路。
        """
        decision = self.router_llm.invoke([
            SystemMessage(content=(
                "你是一个查询路由器。根据用户问题的特征，选择最合适的处理链路：\n"
                "- simple_qa：简单的事实性问答，不需要检索外部知识\n"
                "- rag_query：需要检索知识库才能回答的问题\n"
                "- agent_task：需要多步骤推理或使用工具的复杂任务"
            )),
            HumanMessage(content=f"问题：{question}"),
        ])

        return {
            "route": decision.route,
            "reason": decision.reason,
        }

# ──────────── 三条处理链路 ────────────

def simple_qa_handler(question: str) -> str:
    """简单问答处理链路。"""
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    return llm.invoke(question).content

def rag_query_handler(question: str) -> str:
    """RAG查询处理链路。"""
    # 实际实现中会调用检索服务
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    return f"[RAG模式] 基于知识库回答：{question}"

def agent_task_handler(question: str) -> str:
    """Agent任务处理链路。"""
    # 实际实现中会调用Agent服务
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    return f"[Agent模式] 多步骤推理：{question}"

# ──────────── 路由分发 ────────────

router = QueryRouter()

handlers = {
    "simple_qa": simple_qa_handler,
    "rag_query": rag_query_handler,
    "agent_task": agent_task_handler,
}

def dispatch(question: str) -> Dict[str, Any]:
    """
    完整的路由分发流程：路由决策 → 链路选择 → 执行处理。
    """
    route_result = router.route(question)
    handler = handlers.get(route_result["route"], simple_qa_handler)
    answer = handler(question)

    return {
        "question": question,
        "route": route_result["route"],
        "reason": route_result["reason"],
        "answer": answer,
    }

# 使用示例
result = dispatch("Python的列表推导式怎么用？")
print(f"路由：{result['route']}，原因：{result['reason']}")
```

**路由器模式的设计要点**：

1. **路由决策的准确性**：路由器本身也是一个LLM调用，需要确保其分类准确率足够高
2. **降级策略**：当路由器无法确定链路时，应降级到最通用的处理链路
3. **路由开销**：路由决策本身有延迟和Token消耗，简单场景可考虑基于规则的路由

### 35.3.3 缓存代理模式（Cache Proxy Pattern）

**缓存代理模式**在LLM调用前增加一层缓存，对相同或相似的查询直接返回缓存结果，避免重复调用LLM。这一模式在LLM应用中尤为重要，因为LLM调用成本高、延迟大。

```python
"""
缓存代理模式实战：语义缓存与精确缓存的双层设计。
"""
import hashlib
import json
import time
from typing import Any, Dict, List, Optional

from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

class SemanticCache:
    """
    语义缓存：基于语义相似度匹配缓存结果。
    当新查询与已缓存查询的语义相似度超过阈值时，直接返回缓存结果。
    """

    def __init__(self, similarity_threshold: float = 0.95):
        self.embeddings = OpenAIEmbeddings()
        self.similarity_threshold = similarity_threshold
        self._cache_store: Dict[str, str] = {}  # query_hash → answer
        self._vector_index: Optional[FAISS] = None
        self._query_texts: List[str] = []

    def get(self, query: str) -> Optional[str]:
        """
        查询缓存：先精确匹配，再语义匹配。
        """
        # 精确匹配
        query_hash = self._hash(query)
        if query_hash in self._cache_store:
            print(f"[缓存命中] 精确匹配")
            return self._cache_store[query_hash]

        # 语义匹配
        if self._vector_index is not None:
            results = self._vector_index.similarity_search_with_score(query, k=1)
            if results:
                doc, score = results[0]
                # FAISS的L2距离越小越相似，需要转换为相似度
                if score < (1 - self.similarity_threshold):
                    cached_hash = doc.metadata["query_hash"]
                    print(f"[缓存命中] 语义匹配，相似度：{1 - score:.3f}")
                    return self._cache_store[cached_hash]

        return None

    def set(self, query: str, answer: str) -> None:
        """
        存入缓存：同时更新精确缓存和语义索引。
        """
        query_hash = self._hash(query)
        self._cache_store[query_hash] = answer

        # 更新语义索引
        self._query_texts.append(query)
        self._vector_index = FAISS.from_texts(
            self._query_texts,
            self.embeddings,
            metadatas=[{"query_hash": self._hash(q)} for q in self._query_texts],
        )

    def _hash(self, text: str) -> str:
        """生成文本哈希。"""
        return hashlib.md5(text.encode("utf-8")).hexdigest()

class CachedModelService:
    """
    带缓存的模型服务：在LLM调用前检查缓存。
    """

    def __init__(self, cache: Optional[SemanticCache] = None):
        self.llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
        self.cache = cache or SemanticCache()

    def generate(self, prompt: str) -> str:
        """
        生成回答：先查缓存，未命中再调用LLM。
        """
        # 查询缓存
        cached = self.cache.get(prompt)
        if cached:
            return cached

        # 调用LLM
        print(f"[LLM调用] 缓存未命中，调用模型生成")
        result = self.llm.invoke(prompt).content

        # 存入缓存
        self.cache.set(prompt, result)

        return result
```

**缓存代理模式的设计要点**：

1. **缓存粒度**：可以缓存完整回答（粗粒度），也可以缓存中间结果如检索文档（细粒度）
2. **缓存失效**：知识库更新后，相关缓存需要失效；时间敏感的查询不应缓存
3. **语义相似度阈值**：阈值过高导致缓存命中率低，阈值过低导致返回不相关结果

### 35.3.4 级联模式（Cascade Pattern）

**级联模式**将多个LLM按能力或成本排列成级联链，优先使用低成本模型，仅在低成本模型无法满足需求时才升级到高成本模型。这一模式的核心思想是**"够用就好"**——不必每个请求都使用高成本模型。

```python
"""
级联模式实战：多模型级联的成本优化系统。
"""
from typing import Any, Dict, List, Optional
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class QualityAssessment(BaseModel):
    """质量评估结果。"""
    is_satisfactory: bool = Field(description="回答是否满足要求")
    confidence: float = Field(ge=0, le=1, description="置信度")
    reason: str = Field(description="评估原因")

class CascadeModelService:
    """
    级联模型服务：按成本从低到高排列模型，
    低成本模型无法满足需求时自动升级。
    """

    def __init__(self):
        # 按能力与成本从低到高排列（具体分层由部署配置决定）
        self.models = [
            {"name": "轻量模型", "tier": "低", "llm": ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)},
            {"name": "主力模型", "tier": "中", "llm": ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)},
            {"name": "重型模型", "tier": "高", "llm": ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)},
        ]
        self.assessor = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0).with_structured_output(
            QualityAssessment
        )

    def generate(self, prompt: str, min_confidence: float = 0.8) -> Dict[str, Any]:
        """
        级联生成：从低成本模型开始，逐步升级。
        """
        for model_info in self.models:
            model_name = model_info["name"]
            llm = model_info["llm"]
            tier = model_info["tier"]

            print(f"[级联] 尝试模型：{model_name}（层级：{tier}）")

            # 调用当前模型
            answer = llm.invoke(prompt).content

            # 评估回答质量
            assessment = self.assessor.invoke([
                {"role": "system", "content": (
                    "评估以下回答是否满足原始问题的要求。"
                    "考虑完整性、准确性和相关性。"
                )},
                {"role": "user", "content": f"问题：{prompt}\n\n回答：{answer}"},
            ])

            print(f"[评估] 置信度：{assessment.confidence:.2f}，"
                  f"是否满意：{assessment.is_satisfactory}")

            if assessment.confidence >= min_confidence:
                return {
                    "answer": answer,
                    "model_used": model_name,
                    "confidence": assessment.confidence,
                    "tier": tier,
                }

            print(f"[升级] {model_name}置信度不足，升级到更高级模型")

        # 所有模型都无法满足，返回最高级模型的结果
        return {
            "answer": answer,
            "model_used": self.models[-1]["name"],
            "confidence": assessment.confidence,
            "tier": self.models[-1]["tier"],
        }
```

**级联模式的设计要点**：

1. **模型排列顺序**：按成本从低到高排列，确保大部分请求被低成本模型处理
2. **质量评估**：评估器本身也是一个LLM调用，需要控制其成本和延迟
3. **升级策略**：可以基于置信度阈值升级，也可以基于问题类型直接路由到指定模型

### 35.3.5 仲裁者模式（Arbiter Pattern）

**仲裁者模式**让多个LLM独立生成回答，然后由一个仲裁者从中选择或综合较优答案。这一模式的核心思想是**"集思广益"**——不同模型可能在不同方面表现优异，仲裁者负责取长补短。

```python
"""
仲裁者模式实战：多模型投票与综合系统。
"""
from typing import Any, Dict, List
from langchain_openai import ChatOpenAI

class ArbiterService:
    """
    仲裁者服务：多模型生成 + 仲裁者综合。
    """

    def __init__(self):
        # 候选模型列表
        self.candidate_models = [
            ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.3),
            ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.3),
        ]
        # 仲裁者模型
        self.arbiter = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

    def generate(self, prompt: str) -> Dict[str, Any]:
        """
        多模型生成 + 仲裁者综合。
        """
        # 步骤1：各候选模型独立生成回答
        candidate_answers = []
        for i, model in enumerate(self.candidate_models):
            answer = model.invoke(prompt).content
            candidate_answers.append({
                "model_index": i,
                "answer": answer,
            })
            print(f"[候选{i}] 生成完成，长度：{len(answer)}")

        # 步骤2：仲裁者综合各候选回答
        candidates_text = "\n\n".join(
            f"--- 候选回答 {i+1} ---\n{c['answer']}"
            for i, c in enumerate(candidate_answers)
        )

        arbiter_prompt = (
            f"以下是多个AI模型对同一问题的回答。请综合各回答的优点，"
            f"生成一个更完整、更准确的最终回答。\n\n"
            f"原始问题：{prompt}\n\n"
            f"{candidates_text}"
        )

        final_answer = self.arbiter.invoke(arbiter_prompt).content

        return {
            "answer": final_answer,
            "candidate_count": len(candidate_answers),
            "candidates": candidate_answers,
        }
```

**仲裁者模式的变体**：

| 变体 | 策略 | 适用场景 |
|------|------|----------|
| 投票仲裁 | 多数表决选择答案 | 事实性问答，答案确定性强 |
| 综合仲裁 | 仲裁者综合各答案优点 | 开放性问答，需要全面视角 |
| 评审仲裁 | 仲裁者评分后选较优 | 质量敏感场景，如代码生成 |
| 混合仲裁 | 先投票筛选，再综合优化 | 高质量要求场景 |
---

## 35.4 数据架构设计

数据架构是LLM应用架构的重要组成部分。与传统应用不同，LLM应用的数据架构需要特别关注知识的表示与检索、会话的持久化与恢复、向量数据库的选型与部署。

### 35.4.1 知识库架构：文档→切分→嵌入→索引

知识库是RAG应用的核心基础设施，其架构设计直接影响检索质量与系统性能。一个完整的知识库架构包含四个核心环节：

```
原始文档
    │
    ↓
┌──────────┐
│ 文档加载  │ ← 支持PDF、Word、HTML、Markdown等格式
└────┬─────┘
     │
     ↓
┌──────────┐
│ 文档切分  │ ← 按语义边界切分，保持上下文完整性
└────┬─────┘
     │
     ↓
┌──────────┐
│ 向量嵌入  │ ← 将文本转换为高维向量表示
└────┬─────┘
     │
     ↓
┌──────────┐
│ 索引构建  │ ← 构建高效的向量索引结构
└──────────┘
```

```python
"""
知识库架构实战：完整的文档处理流水线。
"""
from typing import Any, Dict, List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

class KnowledgeBase:
    """
    知识库：封装文档加载、切分、嵌入与索引的完整流水线。
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL"),
    ):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.vectorstore: Optional[FAISS] = None

    def ingest_documents(self, documents: List[Document]) -> int:
        """
        导入文档：切分 → 嵌入 → 索引。
        返回导入的文本块数量。
        """
        # 步骤1：切分文档
        chunks = self.text_splitter.split_documents(documents)
        print(f"[切分] 原始文档 {len(documents)} 个 → 切分为 {len(chunks)} 个文本块")

        # 步骤2：嵌入并构建索引
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)

        print(f"[索引] 索引构建完成，总文本块数：{self.vectorstore.index.ntotal}")
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> List[Document]:
        """
        检索相关文档。
        """
        if self.vectorstore is None:
            return []
        return self.vectorstore.similarity_search(query, k=top_k)

    def search_with_score(self, query: str, top_k: int = 5) -> List[tuple]:
        """
        检索相关文档（带相似度分数）。
        """
        if self.vectorstore is None:
            return []
        return self.vectorstore.similarity_search_with_score(query, k=top_k)

# 使用示例
kb = KnowledgeBase(chunk_size=500, chunk_overlap=50)

# 导入文档
docs = [
    Document(page_content="LangChain是一个用于构建LLM应用的开源框架...", metadata={"source": "intro.md"}),
    Document(page_content="LangGraph是LangChain生态中的工作流编排框架...", metadata={"source": "langgraph.md"}),
]
kb.ingest_documents(docs)

# 检索
results = kb.search("LangGraph是什么？")
for doc in results:
    print(f"[{doc.metadata['source']}] {doc.page_content[:100]}...")
```

**知识库架构的关键设计决策**：

1. **切分策略**：RecursiveCharacterTextSplitter按语义边界递归切分，比固定长度切分更好地保持上下文完整性
2. **嵌入模型**：OpenAI的text-embedding-3-small在成本与质量之间取得良好平衡；对中文场景可考虑BGE或M3E
3. **索引类型**：FAISS适合开发调试，Milvus/Pinecone适合生产部署

### 35.4.2 会话存储架构：短期+长期记忆

LLM应用的会话存储需要区分短期记忆（当前对话上下文）和长期记忆（跨会话的用户偏好与历史摘要）。这一架构设计直接影响对话的连贯性与个性化能力。

```python
"""
会话存储架构实战：短期记忆与长期记忆的双层设计。
"""
import json
import time
from typing import Any, Dict, List, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

class ShortTermMemory:
    """
    短期记忆：存储当前对话的消息历史。
    通常存储在内存中，会话结束后清除。
    """

    def __init__(self, max_messages: int = 50):
        self.max_messages = max_messages
        self._sessions: Dict[str, List[BaseMessage]] = {}

    def add_message(self, session_id: str, message: BaseMessage) -> None:
        """添加消息到会话历史。"""
        if session_id not in self._sessions:
            self._sessions[session_id] = []

        self._sessions[session_id].append(message)

        # 超过最大消息数时，保留最近的消息
        if len(self._sessions[session_id]) > self.max_messages:
            self._sessions[session_id] = self._sessions[session_id][-self.max_messages:]

    def get_messages(self, session_id: str) -> List[BaseMessage]:
        """获取会话历史。"""
        return self._sessions.get(session_id, [])

    def clear(self, session_id: str) -> None:
        """清除会话历史。"""
        self._sessions.pop(session_id, None)

class LongTermMemory:
    """
    长期记忆：存储跨会话的用户偏好与历史摘要。
    通常持久化到数据库。
    """

    def __init__(self):
        self._user_profiles: Dict[str, Dict[str, Any]] = {}
        self._conversation_summaries: Dict[str, List[str]] = {}

    def save_preference(self, user_id: str, key: str, value: Any) -> None:
        """保存用户偏好。"""
        if user_id not in self._user_profiles:
            self._user_profiles[user_id] = {}
        self._user_profiles[user_id][key] = value

    def get_preferences(self, user_id: str) -> Dict[str, Any]:
        """获取用户偏好。"""
        return self._user_profiles.get(user_id, {})

    def save_conversation_summary(self, user_id: str, summary: str) -> None:
        """保存对话摘要。"""
        if user_id not in self._conversation_summaries:
            self._conversation_summaries[user_id] = []
        self._conversation_summaries[user_id].append(summary)

    def get_recent_summaries(self, user_id: str, count: int = 5) -> List[str]:
        """获取最近的对话摘要。"""
        summaries = self._conversation_summaries.get(user_id, [])
        return summaries[-count:]

class ConversationManager:
    """
    对话管理器：协调短期记忆与长期记忆。
    """

    def __init__(self):
        self.short_term = ShortTermMemory(max_messages=50)
        self.long_term = LongTermMemory()

    def get_context(self, session_id: str, user_id: str) -> Dict[str, Any]:
        """
        获取完整的对话上下文：短期记忆 + 长期记忆。
        """
        return {
            "messages": self.short_term.get_messages(session_id),
            "preferences": self.long_term.get_preferences(user_id),
            "recent_summaries": self.long_term.get_recent_summaries(user_id),
        }

    def add_exchange(self, session_id: str, user_id: str,
                     question: str, answer: str) -> None:
        """
        添加一轮对话交换。
        """
        self.short_term.add_message(session_id, HumanMessage(content=question))
        self.short_term.add_message(session_id, AIMessage(content=answer))

    def end_session(self, session_id: str, user_id: str, summary: str) -> None:
        """
        结束会话：将对话摘要保存到长期记忆。
        """
        self.long_term.save_conversation_summary(user_id, summary)
        self.short_term.clear(session_id)
```

**会话存储架构的关键设计决策**：

1. **短期记忆的容量**：过大会导致Token消耗过多，过小会丢失重要上下文。建议50-100条消息
2. **长期记忆的粒度**：可以存储对话摘要（粗粒度）或关键事实（细粒度），根据业务需求选择
3. **记忆检索**：长期记忆可以通过向量检索实现语义匹配，而非简单的键值查询

### 35.4.3 向量数据库选型与部署架构

向量数据库是LLM应用的核心基础设施，选型决策直接影响检索性能、可扩展性与运维成本。

```python
"""
向量数据库选型对比与统一接口封装。
"""
from typing import Any, Dict, List, Optional
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

class VectorStoreFactory:
    """
    向量数据库工厂：根据配置创建对应的向量存储实例。
    提供统一的接口，屏蔽不同向量数据库的差异。
    """

    @staticmethod
    def create(store_type: str, **kwargs) -> VectorStore:
        """
        创建向量存储实例。
        支持的store_type：faiss, chroma, pinecone, milvus
        """
        from langchain_openai import OpenAIEmbeddings
        embeddings = kwargs.get("embeddings", OpenAIEmbeddings())

        if store_type == "faiss":
            from langchain_community.vectorstores import FAISS
            return FAISS.from_texts([], embeddings)

        elif store_type == "chroma":
            from langchain_community.vectorstores import Chroma
            return Chroma.from_texts([], embeddings, persist_directory=kwargs.get("persist_directory"))

        elif store_type == "pinecone":
            from langchain_pinecone import PineconeVectorStore
            index_name = kwargs.get("index_name", "default")
            return PineconeVectorStore(index_name=index_name, embedding=embeddings)

        elif store_type == "milvus":
            from langchain_milvus import Milvus
            return Milvus.from_texts([], embeddings, connection_args=kwargs.get("connection_args"))

        else:
            raise ValueError(f"不支持的向量数据库类型：{store_type}")
```

**向量数据库选型对比**：

| 特性 | FAISS | Chroma | Pinecone | Milvus |
|------|-------|--------|----------|--------|
| 部署方式 | 本地内存 | 本地/持久化 | 云服务 | 自部署/云服务 |
| 适合场景 | 开发调试 | 小规模应用 | 快速上线 | 大规模生产 |
| 容量定位 | 受内存限制 | 中小规模 | 托管大容量 | 可扩展大容量 |
| 持久化 | 需手动保存 | 自动持久化 | 云端托管 | 支持持久化 |
| 混合检索 | 不支持 | 支持 | 支持 | 支持 |
| 运维成本 | 无 | 低 | 中 | 高 |
| 中文支持 | 依赖嵌入模型 | 依赖嵌入模型 | 依赖嵌入模型 | 依赖嵌入模型 |

---

## 35.5 可扩展性设计

LLM应用的可扩展性设计需要同时应对两类增长：**请求量增长**（更多用户、更高并发）和**数据量增长**（更多文档、更大知识库）。本节将讲解三种核心可扩展性策略。

### 35.5.1 水平扩展策略

**水平扩展（Horizontal Scaling）**通过增加服务实例数量提升处理能力，是LLM应用应对请求量增长的首选策略。

```python
"""
水平扩展策略：无状态服务设计。
"""
from typing import Any, Dict, Optional

class StatelessModelService:
    """
    无状态模型服务：所有状态外部化，支持水平扩展。
    核心原则：服务实例不保存任何会话状态，
    所有状态通过外部存储（Redis、数据库）管理。
    """

    def __init__(self, model_name: str | None = None):
        from langchain_openai import ChatOpenAI
        self.llm = ChatOpenAI(model=model_name or os.getenv("OPENAI_MODEL"), temperature=0)
        # 不在实例中保存任何会话状态

    def generate(self, prompt: str, context: Optional[str] = None) -> str:
        """
        无状态生成：每次调用都是独立的，不依赖之前的调用。
        """
        if context:
            full_prompt = f"参考信息：\n{context}\n\n问题：{prompt}"
        else:
            full_prompt = prompt

        return self.llm.invoke(full_prompt).content

# 部署时可以启动多个实例，通过负载均衡分发请求
# 每个实例都是无状态的，可以随时增减
```

**水平扩展的关键设计原则**：

1. **无状态**：服务实例不保存会话状态，所有状态外部化到Redis或数据库
2. **幂等性**：相同的请求无论被哪个实例处理，结果都一致
3. **可发现性**：服务实例通过服务注册中心自动注册与发现

### 35.5.2 读写分离

**读写分离（Read-Write Separation）**将读操作与写操作路由到不同的存储实例，提升整体吞吐量。在LLM应用中，知识库的检索（读）远多于文档导入（写），天然适合读写分离。

```python
"""
读写分离策略：知识库的读写分离设计。
"""
from typing import Any, Dict, List, Optional
from langchain_core.documents import Document

class ReadWriteSplitKnowledgeBase:
    """
    读写分离的知识库：写入主库，读取从库。
    """

    def __init__(self, primary_store, replica_stores: list):
        """
        primary_store：主库（支持读写）
        replica_stores：从库列表（只支持读）
        """
        self.primary = primary_store
        self.replicas = replica_stores
        self._read_index = 0  # 轮询计数器

    def search(self, query: str, top_k: int = 5) -> List[Document]:
        """
        读操作：从从库中轮询选择一个执行检索。
        """
        if not self.replicas:
            return self.primary.similarity_search(query, k=top_k)

        # 轮询选择从库
        replica = self.replicas[self._read_index % len(self.replicas)]
        self._read_index += 1

        return replica.similarity_search(query, k=top_k)

    def ingest(self, documents: List[Document]) -> int:
        """
        写操作：写入主库，然后同步到从库。
        """
        # 写入主库
        self.primary.add_documents(documents)

        # 同步到从库（实际实现中可以使用异步复制）
        for replica in self.replicas:
            replica.add_documents(documents)

        return len(documents)
```

### 35.5.3 异步处理与队列

**异步处理与队列（Async Processing with Queue）**将耗时的LLM调用从同步请求链路中剥离，通过消息队列实现异步处理。这一策略特别适合文档导入、批量翻译、长文本生成等耗时操作。

```python
"""
异步处理与队列策略：基于消息队列的异步文档处理。
"""
import asyncio
import uuid
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from enum import Enum

class TaskStatus(str, Enum):
    """任务状态。"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class AsyncTask:
    """异步任务。"""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    task_type: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None

class AsyncTaskQueue:
    """
    异步任务队列：管理异步任务的提交与执行。
    """

    def __init__(self, max_workers: int = 5):
        self._queue: asyncio.Queue = asyncio.Queue()
        self._tasks: Dict[str, AsyncTask] = {}
        self._max_workers = max_workers
        self._handlers: Dict[str, Any] = {}

    def register_handler(self, task_type: str, handler) -> None:
        """注册任务处理器。"""
        self._handlers[task_type] = handler

    async def submit(self, task_type: str, payload: Dict[str, Any]) -> str:
        """提交异步任务，返回任务ID。"""
        task = AsyncTask(task_type=task_type, payload=payload)
        self._tasks[task.task_id] = task
        await self._queue.put(task)
        return task.task_id

    async def get_status(self, task_id: str) -> Optional[AsyncTask]:
        """查询任务状态。"""
        return self._tasks.get(task_id)

    async def start_workers(self) -> None:
        """启动工作协程。"""
        workers = [
            asyncio.create_task(self._worker(f"worker-{i}"))
            for i in range(self._max_workers)
        ]
        await asyncio.gather(*workers)

    async def _worker(self, name: str) -> None:
        """工作协程：从队列中取出任务并执行。"""
        while True:
            task = await self._queue.get()
            task.status = TaskStatus.PROCESSING

            handler = self._handlers.get(task.task_type)
            if not handler:
                task.status = TaskStatus.FAILED
                task.error = f"未注册的任务类型：{task.task_type}"
                continue

            try:
                result = await handler(task.payload)
                task.status = TaskStatus.COMPLETED
                task.result = result
            except Exception as e:
                task.status = TaskStatus.FAILED
                task.error = str(e)
            finally:
                self._queue.task_done()

# 使用示例
async def handle_document_ingest(payload: Dict[str, Any]) -> Dict[str, Any]:
    """文档导入处理器。"""
    await asyncio.sleep(2)  # 模拟耗时操作
    return {"ingested_count": len(payload.get("documents", []))}

async def main():
    queue = AsyncTaskQueue(max_workers=3)
    queue.register_handler("document_ingest", handle_document_ingest)

    # 提交异步任务
    task_id = await queue.submit("document_ingest", {"documents": ["doc1", "doc2"]})
    print(f"任务已提交，ID：{task_id}")

    # 查询任务状态
    task = await queue.get_status(task_id)
    print(f"任务状态：{task.status}")
```

---

## 35.6 本章小结

本章从架构设计视角系统讲解了LLM应用的设计原则、经典架构模式与特有设计模式，涵盖了以下核心内容：

**架构设计原则**：
- 关注点分离将LLM应用划分为模型、编排、数据、接口四个核心层，确保各层职责清晰、独立演进
- 插件化设计通过注册机制实现功能扩展，模块化设计通过高内聚低耦合实现系统分解
- 全链路追踪通过追踪、指标、日志三大支柱实现LLM应用的可观测性
- 容错与弹性设计通过重试、降级、熔断、超时、幂等五大策略应对LLM调用的不确定性

**经典架构模式**：
- 单体架构适合原型验证与内部工具，开发效率高但扩展性受限
- 微服务架构按业务领域拆分，适合大规模应用但增加了通信与运维复杂度
- 事件驱动架构通过事件总线实现松耦合，特别适合异步工作流场景
- 分层架构通过严格的层间依赖规则，确保架构的清晰性与可维护性

**LLM应用特有模式**：
- 编排器模式通过中央编排器协调多个专业模块，LangGraph是其框架化实现
- 路由器模式根据请求特征智能分发到最佳处理链路
- 缓存代理模式通过语义缓存避免重复的LLM调用，显著降低成本与延迟
- 级联模式按成本排列模型，优先使用低成本模型，必要时升级
- 仲裁者模式让多个模型集思广益，由仲裁者综合较优答案

**数据架构与可扩展性**：
- 知识库架构涵盖文档加载、切分、嵌入、索引四个核心环节
- 会话存储架构区分短期记忆与长期记忆，实现对话的连贯性与个性化
- 水平扩展、读写分离与异步处理是应对请求量与数据量增长的核心策略

## 35.7 常见误区与避坑指南

| 误区 | 正确做法 |
|------|----------|
| 所有LLM应用都必须用微服务架构 | 原型阶段用单体架构快速验证，规模增长后再逐步拆分 |
| 路由器模式一定能提升性能 | 路由决策本身有延迟和Token消耗，简单场景用规则路由更高效 |
| 语义缓存的相似度阈值越高越好 | 阈值过高导致缓存命中率极低，建议0.90-0.95之间 |
| 级联模式总是比单模型更省钱 | 级联模式增加了评估调用的成本，简单场景直接用单模型更优 |
| 向量数据库越大越好 | 开发阶段用FAISS足够，生产阶段根据数据量和并发需求选择 |
| 读写分离可以完全消除数据不一致 | 主从同步有延迟，对实时性要求高的场景需要读主库 |
| 异步队列可以解决所有延迟问题 | 异步增加了系统复杂度，对实时性要求高的场景仍需同步处理 |
| 容错设计只需要重试 | 重试+降级+熔断+超时+幂等，五者缺一不可 |