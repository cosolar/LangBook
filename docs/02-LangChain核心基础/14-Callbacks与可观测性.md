# 第14章 Callbacks与可观测性

> **章节概述**：可观测性（Observability）是大模型应用从原型走向生产的分水岭。一个缺乏可观测性的大模型应用如同黑箱：无法回答"这次回答为什么出错""消耗了多少 Token""调用了哪些工具""延迟花在了哪一步"。LangChain 的 Callbacks 机制提供了全链路的事件钩子接口，把链、模型、工具、检索器在执行过程中的关键节点暴露出来；结合 LangSmith 等远端平台，可以完成追踪、调试、指标统计与质量评估。本章先讲清回调机制的原理——事件类型、处理器生命周期、注册与传播方式、与 LangSmith 的关系，再展开自定义处理器开发、异步并发陷阱、成本统计实践，以及生产环境的监控、告警与日志集成。
>
> **前置知识**：第12章 Chains 与 LCEL、第13章 Tools 与 Toolkits
>
> **学习目标**：
> - 理解 Callbacks 的事件驱动模型与处理器生命周期
> - 掌握回调的三种注册方式与传播规则
> - 能够开发 Token 统计、延迟分析、工具审计、流式输出等自定义处理器
> - 理解异步与并发场景下回调的常见陷阱与规避方法
> - 掌握 LangSmith 集成、元数据标注与评估的基本用法
> - 了解生产环境的指标体系、告警阈值与结构化日志实践

---

## 14.1 可观测性：LLM 应用的生产底线

### 14.1.1 为什么 LLM 应用需要可观测性

传统软件的可观测性关注三大支柱：日志（Logs）、指标（Metrics）、追踪（Traces）。大模型应用在此基础上还有一组独特需求，因为它的执行过程包含概率性生成、外部工具调用与多步编排，失败模式比传统接口更分散。

1. **Token 消耗追踪**：每次模型调用的 Token 数量直接决定成本，不同模型、不同上下文长度的费用差异很大，必须按调用与按用户归集。
2. **延迟分析**：模型调用的延迟波动大，一次请求可能包含多次模型推理、多次工具调用与检索，需要定位耗时集中在哪一步。
3. **工具调用审计**：模型可能调用任何已挂载的工具，需要记录每次工具调用的输入、输出与成败，便于安全审查与问题复盘。
4. **提示词与版本追踪**：提示词的微小变化可能导致输出显著变化，追踪需要关联当时使用的提示词版本、模型版本与配置参数。
5. **错误归因**：链式调用中，错误可能发生在检索、模型、工具或解析任一环节，需要通过事件时序精确定位出错节点。

缺少这些观测手段时，线上问题只能依赖用户反馈复现，排查周期长且无法量化趋势；可观测性不是锦上添花的功能，而是应用上线的前置条件。

### 14.1.2 三大支柱在 LLM 场景的延伸

**日志**记录离散事件：一次工具调用、一次模型结束、一次异常，通常附带时间戳、标识与关键上下文。日志面向排障，需要结构化、可检索，并对敏感内容脱敏。

**指标**是可聚合的数值：调用次数、错误率、Token 总量、平均延迟与分位数延迟、工具成功率等。指标面向趋势监控与容量规划，需要按时间窗口聚合。

**追踪**把一次请求内所有节点的执行组织成一棵树：节点之间有父子关系，每个节点记录输入、输出、起止时间与状态。追踪面向单次请求的完整复盘，是 LLM 应用最核心的观测形态。

在大模型应用中，这三者通常由同一套回调事件驱动产生：回调处理器在事件发生时写日志、累加指标、或上报追踪记录。

### 14.1.3 Callbacks 在整体架构中的位置

Callbacks 是 LangChain 运行时内置的钩子机制：链、模型、工具、检索器在执行到关键节点时，会回调注册到当前运行上下文的处理器，把事件与数据交出去。应用代码不需要在每个业务步骤中手写埋点，运行时按统一协议触发事件；自定义处理器、控制台打印、远端追踪平台都通过这套接口接入。

```mermaid
flowchart TB
    subgraph RUN["执行链路"]
        P["Prompt 模板"] --> C["Chat 模型"]
        C --> T["工具或检索器"]
        T --> O["输出解析器"]
    end
    RUN --> CM["Callback Manager 回调管理器"]
    CM --> H1["控制台处理器"]
    CM --> H2["自定义指标处理器"]
    CM --> H3["LangSmith 追踪处理器"]
```

<p align="center"><b>图 14-1 事件流与处理器结构</b></p>

如图 14-1 所示，执行链路中的各个组件产生事件，统一交给回调管理器分发；管理器再把事件分发给已注册的各个处理器。处理器之间彼此独立，一个处理器的故障不影响其他处理器，也不应当阻断主链路。

---

## 14.2 Callbacks 架构深度解析

### 14.2.1 回调事件体系

LangChain 定义了覆盖 Runnable 生命周期的完整事件体系，按组件类型分组。每个组件一般对应开始、结束、错误三类事件，模型额外提供逐 Token 的流式事件。

| 事件 | 触发时机 | 主要参数 |
|------|----------|----------|
| `on_llm_start` | 模型调用开始 | 序列化信息、提示词、调用参数 |
| `on_llm_new_token` | 模型生成新 Token | Token 片段、消息块 |
| `on_llm_end` | 模型调用结束 | 响应结果、Token 用量 |
| `on_llm_error` | 模型调用出错 | 错误对象 |
| `on_chain_start` | 链开始执行 | 序列化信息、输入 |
| `on_chain_end` | 链执行结束 | 输出 |
| `on_chain_error` | 链执行出错 | 错误对象 |
| `on_tool_start` | 工具开始执行 | 序列化信息、输入字符串 |
| `on_tool_end` | 工具执行结束 | 输出 |
| `on_tool_error` | 工具执行出错 | 错误对象 |
| `on_retriever_start` | 检索器开始检索 | 序列化信息、查询 |
| `on_retriever_end` | 检索器检索结束 | 文档列表 |

理解事件体系时需要注意：开始事件与结束事件成对出现，错误事件在异常路径上替代结束事件；统计类处理器应当同时处理正常结束与错误路径，避免计数只增不减。

### 14.2.2 Handler 生命周期：配对、run 树与标识关联

每个处理器方法对应一个事件钩子。一次完整的请求会形成一棵运行树：顶层链是根节点，其下的模型、工具、检索器是子节点，子节点内部还可能嵌套更深的链。运行时为每次执行分配 `run_id`，父子节点通过标识关联，处理器据此还原层级关系。

处理器的生命周期遵循以下规则：

- **开始事件初始化状态**：在 `on_chain_start` 或 `on_llm_start` 中按 `run_id` 记录开始时间、初始化计数器。
- **结束事件汇总状态**：在对应的 `on_*_end` 中读取开始阶段保存的状态，计算耗时或累加用量。
- **错误事件收尾状态**：在 `on_*_error` 中标记失败，避免等待一个不会到来的结束事件。
- **状态按 `run_id` 隔离**：嵌套调用会产生多个并发或嵌套的节点，状态字典的键必须使用 `run_id`，不能用单一变量记录当前值，否则父子节点会互相覆盖。

```mermaid
flowchart TD
    R["顶层链 run"] --> L["模型节点"]
    R --> T["工具节点"]
    R --> V["检索节点"]
    L --> L1["开始事件"]
    L --> L2["结束或错误事件"]
    T --> T1["开始事件"]
    T --> T2["结束或错误事件"]
    V --> V1["开始事件"]
    V --> V2["结束或错误事件"]
```

<p align="center"><b>图 14-2 一次调用的运行树与事件配对</b></p>

运行树的层级关系在复盘时尤为重要：顶层链的耗时等于其下所有节点耗时的叠加，而错误往往只发生在某一个子节点。处理器按 `run_id` 记录父子关联后，才能还原出"哪一步慢、哪一步失败"的完整路径，而不是只看到一串平铺的事件。

### 14.2.3 回调的注册方式

回调有三种注册途径，适用场景各不相同。

**构造时注册**：在创建模型或工具实例时传入 `callbacks` 列表，对该实例的所有调用生效。适合为特定组件固定挂载处理器。

**调用时注册（推荐）**：在 `invoke`、`stream` 等调用的 `config` 中传入 `callbacks`，只对本次调用生效。这种方式最灵活，便于按请求挂载不同处理器，也便于在多请求环境中隔离状态。

**全局注册**：通过回调管理器配置全局处理器，对后续所有调用默认生效。全局注册适合开发环境的统一调试，但在生产环境中容易造成状态共享与误挂载，应谨慎使用。

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 模型名从环境变量 OPENAI_MODEL 读取，配置方式见 0.5 节
handler = MyCallbackHandler()

# 方式一：构造时注册
chat = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    temperature=0.0,
    callbacks=[handler],
)

# 方式二：调用时注册（推荐，按请求隔离）
chain = prompt | chat | StrOutputParser()
result = chain.invoke(
    {"input": "你好"},
    config={"callbacks": [handler]},
)
```

### 14.2.4 回调的传播机制

在链的顶层注册的回调，会自动沿着 Runnable 链向下传播到所有子组件。也就是说，不需要在模型、工具、检索器上分别挂载同一个处理器；顶层一次注册，内部各节点的事件都会被该处理器收到。

传播规则有两点需要注意：一是子组件注册的处理器只作用于自身及其内部，不会向上层传播；二是调用时传入的处理器会与组件构造时注册的处理器合并，共同参与事件分发。排查"某个事件没被记录"时，先确认处理器注册在哪一层、事件由哪个层级的组件产生。

### 14.2.5 与 LangSmith 的关系

LangSmith 是 LangChain 官方提供的远端可观测性平台。从机制上看，LangSmith 的追踪器本质上也是一个回调处理器：它实现各类 `on_*` 方法，把事件序列化为追踪记录，通过网络上报到 LangSmith 后端。启用追踪环境变量后，运行时会自动注册这个远端处理器。

因此，自定义处理器与 LangSmith 不是替代关系，而是互补：进程内处理器适合做实时指标、本地日志与即时判断；LangSmith 适合持久化追踪、跨请求检索、提示词与数据集管理、离线评估。生产环境常见组合是本地处理器产出指标与告警数据，LangSmith 保存完整追踪链路供复盘。

---

## 14.3 自定义回调处理器开发

### 14.3.1 Token 消耗追踪器与成本统计实践

Token 统计是最基础也最常用的自定义处理器。模型结束事件返回的响应中携带 `token_usage`，通常包含提示 Token、补全 Token 与总 Token 三项；处理器在 `on_llm_end` 中累加这些字段，即可得到单次会话与批量调用的用量。

```python
from typing import Any, Dict

from langchain_core.callbacks import BaseCallbackHandler

class TokenUsageTracker(BaseCallbackHandler):
    """Token 消耗追踪器"""

    def __init__(self):
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.call_count = 0

    def on_llm_end(self, response, **kwargs):
        """LLM 调用结束时累计 Token"""
        self.call_count += 1
        if response.llm_output and "token_usage" in response.llm_output:
            usage = response.llm_output["token_usage"]
            self.total_tokens += usage.get("total_tokens", 0)
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)

    def get_summary(self) -> Dict[str, Any]:
        """获取 Token 使用摘要"""
        return {
            "call_count": self.call_count,
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }

    def reset(self):
        """重置计数器"""
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.call_count = 0

# 使用
tracker = TokenUsageTracker()
result = chain.invoke({"input": "你好"}, config={"callbacks": [tracker]})
print(tracker.get_summary())
```

**成本统计实践**需要注意以下几点：

- **用量归集维度**：除总量外，建议按模型、按工具调用链、按用户或会话标识归集；`config` 中的 `metadata` 可以携带用户标识与业务标签，处理器从中读取。
- **成本估算方式**：费用等于各类 Token 乘以对应单价，单价按模型与输入输出分别维护一张费率表；不要把单价写死在处理器代码里，模型换代或切换供应商时只需更新配置。
- **数据不完整的处理**：部分模型或代理网关可能不返回用量字段，此时应记录缺失次数，不能把缺失当作零用量。
- **采样与脱敏**：高并发下全量记录明细成本高，可对明细采样、对指标全量统计；记录内容中不得落盘敏感个人信息，必要时先脱敏。
- **处理器生命周期**：追踪器实例按请求创建、随请求结束输出摘要；跨请求共享同一实例会造成用量混算。

### 14.3.2 延迟分析器

延迟分析器按节点统计执行耗时，定位链路中的瓶颈步骤。开始事件记录时间戳，结束事件计算差值并按节点名称累加。

```python
import time

from langchain_core.callbacks import BaseCallbackHandler

class LatencyProfiler(BaseCallbackHandler):
    """延迟分析器"""

    def __init__(self):
        self.start_times = {}
        self.latencies = {}

    def on_chain_start(self, serialized, inputs, **kwargs):
        run_id = kwargs.get("run_id")
        self.start_times[run_id] = time.time()

    def on_chain_end(self, outputs, **kwargs):
        run_id = kwargs.get("run_id")
        if run_id in self.start_times:
            latency = time.time() - self.start_times[run_id]
            name = kwargs.get("name", "unknown")
            self.latencies[name] = self.latencies.get(name, 0) + latency

    def on_llm_start(self, serialized, prompts, **kwargs):
        run_id = kwargs.get("run_id")
        self.start_times[run_id] = time.time()

    def on_llm_end(self, response, **kwargs):
        run_id = kwargs.get("run_id")
        if run_id in self.start_times:
            latency = time.time() - self.start_times[run_id]
            self.latencies["llm_call"] = self.latencies.get("llm_call", 0) + latency

    def get_report(self) -> str:
        """生成延迟报告"""
        report = "=== 延迟分析报告 ===\n"
        for name, latency in sorted(self.latencies.items(), key=lambda x: -x[1]):
            report += f"  {name}: {latency:.3f}s\n"
        total = sum(self.latencies.values())
        report += f"  总计: {total:.3f}s\n"
        return report

# 使用
profiler = LatencyProfiler()
result = chain.invoke({"input": "你好"}, config={"callbacks": [profiler]})
print(profiler.get_report())
```

延迟统计应区分累计耗时与单次耗时：多轮循环中同一节点会执行多次，累加值反映总占比，平均值与最大值反映单次波动。生产环境更关注分位数延迟（如 P95、P99），而不是平均值，因为长尾请求往往影响最差体验。

### 14.3.3 工具调用审计器

工具审计器记录每次工具调用的时间、名称、输入、输出与状态，用于安全审查与问题追溯。开始事件写入一条待完成记录，结束或错误事件回填结果与状态。

```python
import json
from datetime import datetime

from langchain_core.callbacks import BaseCallbackHandler

class ToolAuditHandler(BaseCallbackHandler):
    """工具调用审计器"""

    def __init__(self):
        self.audit_log = []

    def on_tool_start(self, serialized, input_str, **kwargs):
        """记录工具调用开始"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "tool_name": serialized.get("name", "unknown"),
            "input": input_str,
            "status": "started",
        }
        self.audit_log.append(entry)

    def on_tool_end(self, output, **kwargs):
        """记录工具调用完成"""
        if self.audit_log and self.audit_log[-1]["status"] == "started":
            self.audit_log[-1]["status"] = "completed"
            self.audit_log[-1]["output"] = str(output)[:500]

    def on_tool_error(self, error, **kwargs):
        """记录工具调用错误"""
        if self.audit_log and self.audit_log[-1]["status"] == "started":
            self.audit_log[-1]["status"] = "error"
            self.audit_log[-1]["error"] = str(error)

    def get_audit_report(self) -> str:
        """生成审计报告"""
        return json.dumps(self.audit_log, indent=2, ensure_ascii=False)

# 使用
auditor = ToolAuditHandler()
result = agent.invoke({"input": "搜索 Python 最新版本"}, config={"callbacks": [auditor]})
print(auditor.get_audit_report())
```

审计记录中输入与输出可能包含用户隐私或业务敏感数据，落盘前应按字段脱敏；输出长度也需要截断，避免一次大结果撑爆日志存储。审计器按请求实例化，请求结束后再批量持久化，而不是在每次事件中同步写库。

### 14.3.4 流式输出处理器

流式处理器响应 `on_llm_new_token` 事件，逐 Token 把模型输出呈现给用户，避免等待完整结果。

```python
from langchain_core.callbacks import BaseCallbackHandler

class StreamingHandler(BaseCallbackHandler):
    """流式输出处理器"""

    def __init__(self, prefix: str = "AI: "):
        self.prefix = prefix
        self.first_token = True

    def on_llm_new_token(self, token, **kwargs):
        """处理新生成的 Token"""
        if self.first_token:
            print(self.prefix, end="", flush=True)
            self.first_token = False
        print(token, end="", flush=True)

    def on_llm_end(self, response, **kwargs):
        """LLM 输出结束"""
        print()  # 换行
        self.first_token = True

# 使用
streaming_handler = StreamingHandler()
result = chain.invoke({"input": "写一首诗"}, config={"callbacks": [streaming_handler]})
```

需要注意，回调方式的流式输出与链路级 `stream` / `astream` 并不冲突：链路流式负责把消息块推送到应用层，`on_llm_new_token` 负责在运行时内部观察 Token 流。对外接口优先使用链路级流式，回调内的 Token 处理多用于观测与旁路展示。

### 14.3.5 异步与并发场景下的回调陷阱

在异步链路与高并发服务中，回调处理器最容易出现状态与阻塞问题。以下陷阱需要在设计处理器时主动规避。

**陷阱一：共享状态导致竞态**。如果把同一个处理器实例挂载到并发的多个请求上，计数器、时间字典等内部状态会被多个请求同时读写，出现计数错乱与覆盖。正确做法是每个请求创建独立的处理器实例，通过调用时 `config` 传入；跨请求需要汇总的指标，由处理器把单次结果上报到外部聚合系统，而不是共享内存变量。

**陷阱二：同步处理器阻塞异步链路**。在异步链路上使用只实现同步方法的处理器，运行时通常需要把同步方法放到线程池中执行；如果处理器内部再做阻塞 IO（同步写库、同步 HTTP 请求），会占用线程并拖慢整体吞吐。IO 型处理器应实现异步方法，或把耗时操作放入队列由后台消费。

**陷阱三：处理器内部异常影响主流程**。处理器是旁路逻辑，不应当因为自身错误而中断主链路。每个钩子方法内部建议加异常保护：记录处理器自身错误后返回，避免异常向上传播导致正常业务请求失败。

**陷阱四：状态键使用不当**。嵌套与并发节点共享同一个处理器时，状态必须按 `run_id` 存取；用单一"当前节点"变量记录时间，会在父子节点或并发节点之间互相覆盖。

**陷阱五：回调中执行重逻辑**。回调被高频触发（逐 Token 事件尤其频繁），在其中做序列化大对象、远程调用、复杂计算都会放大开销。回调内只做轻量记录与转发，重处理放到请求结束后的汇总阶段。

---

## 14.4 LangSmith 集成与链路追踪

### 14.4.1 LangSmith 概述

LangSmith 是 LangChain 官方提供的可观测性平台，主要能力包括：链路追踪（可视化展示链的执行流程与节点层级）、性能分析（Token 消耗、延迟、错误率）、提示词管理（版本控制与 A/B 测试）、数据集评估（自动化测试与质量评估）、标注与反馈（人工标注与反馈收集）。

选择观测方案时，需要区分三类需求：实时告警依赖进程内指标处理器，延迟低、可控性强；长期复盘依赖远端追踪平台，便于跨时间检索与团队协作；离线评估依赖数据集与打分流程。三者可以同时启用，事件由同一套回调分发，互不干扰。对于数据合规要求高的场景，追踪内容应做字段级脱敏，敏感上下文不上报远端。

### 14.4.2 LangSmith 配置

最简单的接入方式是通过环境变量配置，运行时会自动注册远端追踪处理器。

```python
import os

# 方式一：环境变量配置（推荐）
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-langsmith-api-key"
os.environ["LANGCHAIN_PROJECT"] = "my-project"  # 项目名称
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"

# 方式二：运行时显式注册追踪处理器
from langchain_core.tracers import LangChainTracer
from langsmith import Client

tracer = LangChainTracer(
    project_name="my-project",
    client=Client(api_key="your-langsmith-api-key"),
)

result = chain.invoke(
    {"input": "你好"},
    config={"callbacks": [tracer]},
)
```

配置时注意区分项目与环境：开发、预发、生产应使用不同项目，避免调试追踪混入生产数据；API 密钥通过环境变量注入，不要写进代码仓库。

### 14.4.3 链路追踪详解

启用追踪后，每次链执行都会记录完整的追踪信息：节点层级、每个节点的输入输出、起止时间、Token 用量与状态。复盘一次问题请求时，可以沿运行树逐层查看：先看顶层链是否成功，再定位是模型节点、工具节点还是检索节点出了问题，节点的输入输出为判断错误原因提供直接依据。

### 14.4.4 自定义元数据与标签

通过调用 `config` 可以为一次运行附加元数据与标签，便于在平台中按维度检索与聚合。

```python
result = chain.invoke(
    {"input": "你好"},
    config={
        "metadata": {
            "user_id": "user-001",
            "environment": "production",
            "version": "1.0.0",
        },
        "tags": ["production", "chatbot", "v1"],
        "run_name": "user_greeting",
    },
)
```

元数据适合存放结构化的业务标识，标签适合存放可筛选的类别信息。追踪数据的检索效率很大程度上取决于这些字段是否规范、统一。

### 14.4.5 LangSmith 的评估功能

LangSmith 可以把应用与评估数据集连接起来：构造包含问题与标准答案的数据集，定义评估函数，批量运行目标应用并打分。评估结果与追踪记录关联，便于从低分案例回溯到具体链路。

```python
from langsmith import Client
from langsmith.evaluation import evaluate

client = Client()

# 创建数据集
dataset = client.create_dataset("qa_dataset")
client.create_examples(
    dataset_id=dataset.id,
    inputs=[
        {"question": "Python 的 GIL 是什么？"},
        {"question": "什么是 RAG？"},
    ],
    outputs=[
        {"answer": "GIL 是全局解释器锁..."},
        {"answer": "RAG 是检索增强生成..."},
    ],
)

# 定义评估函数
def accuracy_evaluator(run, example):
    predicted = run.outputs["output"]
    expected = example.outputs["answer"]
    score = 1.0 if expected.lower() in predicted.lower() else 0.0
    return {"key": "accuracy", "score": score}

# 运行评估
results = evaluate(
    target=chain.invoke,
    data="qa_dataset",
    evaluators=[accuracy_evaluator],
)
```

评估是离线回归手段：提示词、检索策略、模型版本调整后，都应在同一数据集上复跑，确认质量没有回退。

---

## 14.5 生产环境可观测性最佳实践

### 14.5.1 监控指标体系

生产监控需要覆盖调用规模、质量、成本与工具健康四个方面。下面的监控处理器在进程内归集基础指标，定期导出到外部指标系统。

```python
import statistics
from datetime import datetime

from langchain_core.callbacks import BaseCallbackHandler

class ProductionMonitor(BaseCallbackHandler):
    """生产环境监控器"""

    def __init__(self):
        self.metrics = {
            "llm_calls": 0,
            "llm_errors": 0,
            "total_tokens": 0,
            "latencies": [],
            "tool_calls": 0,
            "tool_errors": 0,
        }
        self._start_times = {}

    def on_llm_start(self, serialized, prompts, **kwargs):
        run_id = kwargs.get("run_id")
        self._start_times[run_id] = datetime.now()
        self.metrics["llm_calls"] += 1

    def on_llm_end(self, response, **kwargs):
        run_id = kwargs.get("run_id")
        if run_id in self._start_times:
            latency = (datetime.now() - self._start_times[run_id]).total_seconds()
            self.metrics["latencies"].append(latency)
        if response.llm_output and "token_usage" in response.llm_output:
            self.metrics["total_tokens"] += response.llm_output["token_usage"].get("total_tokens", 0)

    def on_llm_error(self, error, **kwargs):
        self.metrics["llm_errors"] += 1

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.metrics["tool_calls"] += 1

    def on_tool_error(self, error, **kwargs):
        self.metrics["tool_errors"] += 1

    def get_metrics(self) -> dict:
        latencies = self.metrics["latencies"]
        return {
            "llm_calls": self.metrics["llm_calls"],
            "llm_error_rate": self.metrics["llm_errors"] / max(self.metrics["llm_calls"], 1),
            "total_tokens": self.metrics["total_tokens"],
            "avg_latency": statistics.mean(latencies) if latencies else 0,
            "p95_latency": statistics.quantiles(latencies, n=20)[18] if len(latencies) > 20 else 0,
            "tool_calls": self.metrics["tool_calls"],
            "tool_error_rate": self.metrics["tool_errors"] / max(self.metrics["tool_calls"], 1),
        }
```

指标设计上，错误率与分位数延迟比绝对值更有预警价值；Token 指标需要同时看总量与单会话均值，总量反映成本规模，均值反映单轮效率。

指标归集还要注意周期与口径：实时指标按分钟或秒级窗口聚合，用于告警；日级与周级汇总用于成本分析与容量规划。同一指标在不同处理器中的口径应当一致，例如错误率的分母是模型调用次数还是完整请求次数，需要明确定义，避免各看板数字互相矛盾。跨服务的指标还应携带统一的请求标识，使一次业务请求在各组件中的记录能够串接起来。

### 14.5.2 告警策略

告警阈值应结合业务基线设定，先观测一段时间的正常水位，再确定触发线，避免上线初期频繁误报。

```python
class AlertManager:
    """告警管理器"""

    def __init__(self):
        self.thresholds = {
            "error_rate": 0.1,        # 错误率超过 10% 告警
            "p95_latency": 30.0,      # P95 延迟超过 30 秒告警
            "token_rate": 100000,     # 每小时 Token 超过 10 万告警
            "tool_error_rate": 0.2,   # 工具错误率超过 20% 告警
        }

    def check_alerts(self, metrics: dict) -> list[str]:
        """检查是否触发告警"""
        alerts = []
        if metrics["llm_error_rate"] > self.thresholds["error_rate"]:
            alerts.append(f"LLM 错误率过高：{metrics['llm_error_rate']:.1%}")
        if metrics["p95_latency"] > self.thresholds["p95_latency"]:
            alerts.append(f"P95 延迟过高：{metrics['p95_latency']:.1f}s")
        if metrics["tool_error_rate"] > self.thresholds["tool_error_rate"]:
            alerts.append(f"工具错误率过高：{metrics['tool_error_rate']:.1%}")
        return alerts
```

告警应分级处理：致命错误（大面积失败、成本异常飙升）立即通知，性能劣化进入观察清单；每条告警附带时间窗口、影响范围与关联追踪链接，便于值班人员快速定位。

### 14.5.3 结构化日志集成

结构化日志把事件组织为字段化的键值对，便于日志系统检索与聚合。处理器在事件发生时写入 JSON 格式日志，敏感字段在写入前脱敏。

```python
import json
import logging

from langchain_core.callbacks import BaseCallbackHandler

class StructuredLoggingHandler(BaseCallbackHandler):
    """结构化日志处理器"""

    def __init__(self, logger_name: str = "langchain"):
        self.logger = logging.getLogger(logger_name)

    def on_llm_end(self, response, **kwargs):
        usage = response.llm_output.get("token_usage", {}) if response.llm_output else {}
        log_entry = {
            "event": "llm_end",
            "token_usage": usage,
            "run_id": str(kwargs.get("run_id", "")),
        }
        self.logger.info(json.dumps(log_entry, ensure_ascii=False))

    def on_tool_end(self, output, **kwargs):
        log_entry = {
            "event": "tool_end",
            "output_preview": str(output)[:200],
            "run_id": str(kwargs.get("run_id", "")),
        }
        self.logger.info(json.dumps(log_entry, ensure_ascii=False))

    def on_chain_error(self, error, **kwargs):
        log_entry = {
            "event": "chain_error",
            "error": str(error),
            "run_id": str(kwargs.get("run_id", "")),
        }
        self.logger.error(json.dumps(log_entry, ensure_ascii=False))
```

日志内容需要控制粒度：逐 Token 事件不写日志，模型完整提示词与工具完整输出按需记录并截断；日志级别按事件类型区分，错误单独标记便于检索。

### 14.5.4 异步回调

异步应用中，处理器可以实现异步钩子方法，与链路的异步调度保持一致。异步方法内同样要遵守轻量原则，避免在钩子里做阻塞等待。

```python
import asyncio

from langchain_core.callbacks import BaseCallbackHandler

class AsyncCallbackHandler(BaseCallbackHandler):
    """异步回调处理器"""

    async def on_llm_start(self, serialized, prompts, **kwargs):
        """异步 LLM 开始回调"""
        await self._async_log("llm_start", serialized)

    async def on_llm_end(self, response, **kwargs):
        """异步 LLM 结束回调"""
        await self._async_log("llm_end", {})

    async def _async_log(self, event: str, data: dict):
        """异步日志记录"""
        await asyncio.sleep(0)  # 模拟异步操作
        print(f"[Async] {event}: {data}")

# 使用异步回调
async def run_with_async_callback():
    handler = AsyncCallbackHandler()
    result = await chain.ainvoke(
        {"input": "你好"},
        config={"callbacks": [handler]},
    )
    return result
```

---

## 14.6 本章小结与避坑指南

### 核心要点回顾

1. **可观测性是生产底线**：没有可观测性的大模型应用不应上线，观测覆盖成本、延迟、工具与错误归因。
2. **Callbacks 是核心机制**：事件驱动、处理器挂钩子，本地指标处理器与远端追踪平台都基于这套机制。
3. **生命周期按 `run_id` 管理**：开始、结束、错误事件配对，嵌套状态按标识隔离。
4. **回调自动传播**：顶层注册的处理器会作用于链内所有子组件。
5. **LangSmith 是官方追踪平台**：与本地处理器互补，负责持久化链路、数据集与评估。
6. **并发下注意隔离**：每请求独立处理器实例，状态按 `run_id` 存取，处理器内不做重逻辑。
7. **监控指标要全面**：错误率、分位数延迟、Token 消耗、工具成功率都需要归集与告警。

### 常见误区与避坑指南
**误区一：只在开发时使用回调**

错误做法：开发阶段用详细输出调试，上线后移除所有观测钩子。
正确做法：生产环境保留指标、日志与追踪处理器，只调整记录粒度与采样策略。

**误区二：回调中执行耗时操作**

错误做法：在回调里同步写库、发 HTTP 请求或处理大对象。
正确做法：回调只做轻量记录与转发，耗时操作入队后台异步处理。

**误区三：异步链路使用阻塞处理器**

错误做法：在异步链路上挂载只做阻塞 IO 的同步处理器。
正确做法：IO 型处理器实现异步方法，或把外部操作交给后台消费。

**误区四：不设置告警**

错误做法：只收集指标，不设定阈值与通知渠道。
正确做法：基于业务基线设定分级告警，附带影响范围与追踪链接。

**误区五：过度追踪**

错误做法：记录每条消息的完整内容，导致存储膨胀与敏感信息暴露。
正确做法：只记录关键字段，明细采样，敏感数据脱敏。

**误区六：跨请求共享处理器状态**

错误做法：用一个全局处理器实例累加所有请求的计数。
正确做法：每请求实例化处理器，汇总指标交由外部聚合系统完成。
