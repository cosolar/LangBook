# 附录F LangChain / LangGraph 版本迁移指南

> 本附录是全书 0.x 旧写法到 1.x 主线写法的权威对照表。版本口径以 2026-12-01 实况为准（LangChain 1.5.x、LangGraph 1.2.x、Python 3.13+；框架最低要求 Python 3.11，本书统一在 3.13 上验证），包间约束见前言 0.5 节与附录 C。表中旧写法仅用于对照迁移，新代码一律按"新写法"列实现。

---

## F.1 升级前准备

1. 备份当前代码与运行环境，用 `pip freeze > requirements-lock.txt` 记录升级前的精确版本。
2. 确认 Python 版本为 3.13+（推荐 3.13 / 3.14；框架最低要求 Python 3.11，本书统一在 3.13 上验证）。
3. 先按附录 C 的说明安装全书统一依赖：`pip install -r requirements.txt`，避免手工拼装出不兼容的包组合。
4. 通读 F.4 对照表，区分"必须改"与"建议改"两类条目，再按 F.2 的步骤逐项迁移。

## F.2 从 0.x 升级到 1.x 的操作步骤

1. **更新依赖与运行时**：将依赖声明改为 `requirements.txt` 中的区间约束，升级 Python 到 3.13+。
2. **替换 Agent 入口**：把旧版 Agent 执行器调用替换为 `langchain.agents.create_agent`，模型、工具、提示词、中间件、检查点、长期记忆按新签名传入。
3. **替换链与记忆主线**：Legacy 链类与 Memory 类从核心主线包移除；短期记忆改由 checkpointer 按 `thread_id` 管理，跨会话长期记忆由 Store 承担。确需对照旧代码时，单独安装 `langchain-classic`。
4. **对齐结构化输出与中间件**：把提示词约束、修复型解析器替换为模型侧结构化输出策略；把分散的前置 / 后置钩子收拢为 middleware 中间件。
5. **更新上下文与流式约定**：运行时上下文改走 `context_schema` / `context` / `runtime.context`；流式监听方把旧节点名 `agent` 同步为 `model`。
6. **pydantic 迁移**：移除 `pydantic_v1` 兼容导入，模型类按 pydantic v2 写法校验与导出。
7. **验证与清理**：在测试环境跑通用例并开启 LangSmith 追踪，核对每一步输入输出；最后清理旧导入、旧配置与兼容层残留。

## F.3 哪些必须改、哪些只是建议改

### F.3.1 必须改（不改无法在 1.x 主线运行）

| 类别 | 说明 |
|---|---|
| Agent 旧执行器入口 | 旧的 React 风格执行器工厂、`initialize_agent`、`AgentExecutor` 不再作为新代码入口，必须替换为 `create_agent` |
| Legacy 链类 | `LLMChain`、`ConversationChain`、`SequentialChain` 等预定义链类已不在核心主线包中，需要改为 LCEL 管道或 `create_agent` / LangGraph 图 |
| 旧 Memory 类 | `langchain.memory` 下的 `ConversationBufferMemory` 等记忆类归入 `langchain-classic`，主线记忆改用 checkpointer + Store |
| pydantic v1 | `pydantic_v1` 兼容导入与 v1 模型写法必须迁移到 pydantic v2 |
| 钉死旧版本号的依赖 | 钉死 0.x 小版本号、或使用已不兼容旧区间的依赖声明，必须改为 `requirements.txt` 的统一区间 |

### F.3.2 建议改（可运行，但推荐对齐主线写法）

| 类别 | 说明 |
|---|---|
| 提示词参数 | `prompt=` 参数统一改为 `system_prompt=`；复杂多角色消息用 `ChatPromptTemplate` 组装 |
| 模型钩子 | `pre_model_hook` / `post_model_hook` 收拢为 middleware 中间件的 `before_model` / `after_model` |
| 上下文传递 | 不再通过 `config["configurable"]` 传业务上下文，改用 `context_schema` / `context` / `runtime.context` |
| 流式节点名 | 流式事件中的旧节点名 `agent` 同步为 `model`，避免监听逻辑漏判 |
| 输出解析兜底 | 不再依赖 `OutputFixingParser` 反复修复，优先使用结构化输出策略 |

## F.4 新旧写法对照表

| 旧写法（0.x / Legacy） | 新写法（1.x） | 说明 | 影响章节 |
|---|---|---|---|
| `from langchain.agents import create_react_agent`（**已弃用**，本书唯一保留旧名的位置） | `from langchain.agents import create_agent` | v1 唯一的 Agent 工厂函数。签名：`create_agent(model, tools, system_prompt=..., middleware=[...], response_format=..., state_schema=..., context_schema=..., checkpointer=..., store=...)`；旧 React 风格执行器不再作为新代码入口 | 第16–18章 |
| `create_react_agent`（**已弃用**）调用中的 `prompt=` 参数 | `create_agent(model, tools, system_prompt=...)` | 系统提示词统一走 `system_prompt` 参数；多角色消息模板另用 `ChatPromptTemplate` 组装 | 第16章 |
| `state_modifier=` 参数 | `system_prompt=` | 旧版状态修饰参数由 `system_prompt` 承接，用法同上 | 第16章 |
| `initialize_agent(llm, tools, ...)` / `AgentExecutor` | `create_agent(model, tools, ...)` | 旧版执行器的构造与运行方式由 `create_agent` 取代，循环、审批、状态管理交给中间件与 LangGraph | 第16–18章 |
| `pre_model_hook` / `post_model_hook` | middleware 中间件：`before_model` / `after_model`（`wrap_model_call` 包裹整次模型调用） | 横切逻辑（历史摘要、敏感信息脱敏、人工审批、调用次数限制）收拢为可复用组件。预置中间件从 `langchain.agents.middleware` 导入 | 第17章 |
| 提示词约束 + `OutputFixingParser` 兜底修复 | `response_format=` + `ToolStrategy` / `ProviderStrategy`；结构化结果取 `result["structured_response"]` | 由模型侧策略保证输出符合 schema，解析器不再承担反复修复职责 | 第5、17章 |
| 流式消息 / 回调中的节点名 `agent` | 节点名 `model` | v1 流式上报按 `model` 节点进行，监听方需同步更新节点名判断逻辑 | 第14、17章 |
| 通过 `config["configurable"]` 向工具 / 中间件传业务上下文 | 定义 `context_schema=`，调用时 `invoke(..., context=...)`，工具 / 中间件经 `runtime.context` 读取 | 上下文与图状态分离；`configurable` 只保留 `thread_id` 等运行配置 | 第17、21章 |
| `langchain.memory.ConversationBufferMemory`、`ConversationChain`、`LLMChain` | 短期记忆：checkpointer + `thread_id`；长期记忆：`Store`；旧链类与记忆类仅在对照历史代码时归入 `langchain-classic` | v1 不再以 Memory 类作为记忆主线；对话历史由图状态与检查点管理 | 第11、20章 |
| `LLMChainExtractor`、`MultiQueryRetriever`、`OutputFixingParser` | 对应能力迁入 `langchain-classic`；新代码优先使用 v1 检索器与结构化输出策略 | 这些旧组件不在核心主线包中，需要时单独安装 `langchain-classic`，并在代码注释中标注历史方案 | 第8、9、12章 |
| `chain.run(input)` | `chain.invoke(input)` | 统一 Runnable 调用协议；`run()` 为 Legacy 入口，流式与批量分别使用 `stream()` / `batch()` | 第12章 |
| `from langchain.chat_models import ChatOpenAI`、`from langchain.llms import OpenAI` 等旧路径 | `from langchain_openai import ChatOpenAI` 等 Partner Package 导入 | 模型集成已拆分为独立包，按服务商安装对应 Partner Package | 第5章 |
| `RunnableWithMessageHistory` 包装层 | checkpointer + `thread_id`；需要跨会话记忆时接入 `Store` | 消息历史不再由链包装层注入，改由检查点按会话线程恢复 | 第11、20章 |
| `pydantic_v1` / v1 风格 `BaseModel` | pydantic v2（`pydantic>=2.14,<3`） | v1 框架全面基于 pydantic v2；字段校验、`model_dump()` 等导出接口以 v2 为准 | 第5章 |

### F.4.1 中间件与检查点迁移示例

```python
"""
Agent 迁移对照示例：create_agent + middleware + checkpointer
运行前置：已安装 langchain、langchain-openai，模型名从环境变量读取
"""

import os
from langchain.agents import create_agent
from langchain.agents.middleware import (
    SummarizationMiddleware,
    HumanInTheLoopMiddleware,
    PIIMiddleware,
)
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL"))
tools = []  # 替换为项目中实际注册的工具列表

# 预置中间件：历史摘要、敏感信息脱敏、人工审批
middleware = [
    # 历史达到触发条件后摘要压缩，保留最近 20 条消息
    SummarizationMiddleware(
        model=model,
        trigger=("tokens", 4000),
        keep=("messages", 20),
    ),
    # 邮箱等 PII 信息在入参与输出中脱敏
    PIIMiddleware("email", strategy="redact", apply_to_input=True),
    # 人工审批：命中指定工具时暂停，等待 approve / edit / reject 决策
    HumanInTheLoopMiddleware(
        interrupt_on={
            "tool_name": {"allowed_decisions": ["approve", "edit", "reject"]}
        }
    ),
]

# 检查点后端：按 thread_id 保存同一段会话的状态
checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="你是一个谨慎的业务助手，涉及敏感操作时先等待审批。",
    middleware=middleware,
    checkpointer=checkpointer,
)

# 同一段会话复用同一 thread_id，即可恢复历史上下文
config = {"configurable": {"thread_id": "session-001"}}
result = agent.invoke({"messages": [("human", "帮我查一下订单 A100 的明细")]}, config=config)
```

### F.4.2 结构化输出迁移示例

```python
"""
结构化输出对照：模型侧策略产出 schema 合规结果
沿用 F.4.1 已定义的 model 与 tools；OrderSchema 为目标 pydantic v2 模型
"""

from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=tools,
    response_format=OrderSchema,  # 目标结构化模型
)

# 结构化结果从返回字典的 structured_response 字段读取
result = agent.invoke({"messages": [("human", "整理一笔订单：商品笔记本，数量 2，单价 6999")]})
structured = result["structured_response"]
```

## F.5 常见迁移问题

**问题一：安装后导入旧包报 `ModuleNotFoundError`。** 核心主线包已不再携带 Legacy Chain、Memory 与旧 Retriever。确需运行旧代码时，单独 `pip install langchain-classic`，新代码不要继续引用这些旧路径。

**问题二：升级后模型调用报 pydantic 校验错误。** 多为 v1 模型类或 `pydantic_v1` 兼容导入残留。对照 F.4 表迁移到 pydantic v2，并检查字段默认值与校验器写法。

**问题三：Agent 循环次数或审批行为与旧版不一致。** 旧执行器的循环与审批由框架内部决定；v1 中循环边界由 LangGraph 状态与条件边控制，审批与次数限制由对应中间件承担，需显式配置。

**问题四：流式输出里找不到 `agent` 节点。** v1 模型节点上报名为 `model`，请同步更新监听与渲染逻辑。

---

> **说明**：本附录条目随官方 1.x 版本演进补充；迁移前建议对照官方发布说明核对当前版本的参数签名。
