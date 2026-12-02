# 附录E 常见报错与解决方案大全（排错手册）

> 本附录整理 LangChain/LangGraph 开发中最常见的报错信息、根因分析和解决方案。每条按"报错原文 → 成因 → 解决方案"三段组织，读者可以根据报错关键信息快速定位问题。示例基于 Python 3.13+ 与 LangChain 1.x / LangGraph 1.x，包间版本约束见附录 C。

---

## E.1 API 与密钥相关错误

### E.1.1 AuthenticationError / Unauthorized（401）

**报错原文**：

```
openai.AuthenticationError: Error code: 401 - {'error': {'message': 'Incorrect API key provided', 'type': 'invalid_request_error'}}
```

**成因**：API 密钥无效、过期或未设置环境变量；或使用了错误的 API Base URL。

**解决方案**：

```bash
# 1. 检查环境变量是否设置（PowerShell）
$env:OPENAI_API_KEY

# 2. 在当前会话设置环境变量
$env:OPENAI_API_KEY="sk-your-key-here"

# 3. 使用 python-dotenv 加载 .env 文件
```

```python
from dotenv import load_dotenv

load_dotenv()  # 读取 .env 文件中的 OPENAI_API_KEY
```

> 不建议在代码中硬编码密钥；显式传参仅用于本地临时调试。

### E.1.2 RateLimitError（429）

**报错原文**：

```
openai.RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit exceeded', 'type': 'rate_limit_error'}}
```

**成因**：请求频率超过 API 限制，或 Token 用量超过套餐限额。

**解决方案**：

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.rate_limiters import InMemoryRateLimiter  # LangChain 1.x

# 方案 1：使用内置速率限制器
rate_limiter = InMemoryRateLimiter(
    requests_per_second=3,        # 每秒请求数
    check_every_n_seconds=0.1,    # 检查间隔
    max_bucket_size=10,            # 突发容量
)
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), rate_limiter=rate_limiter)

# 方案 2：使用 tenacity 自动退避重试
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def safe_invoke(llm, input_data):
    return llm.invoke(input_data)
```

### E.1.3 BadRequestError（400，上下文超限）

**报错原文**：

```
openai.BadRequestError: Error code: 400 - {'error': {'message': "This model's maximum context length is exceeded."}}
```

**成因**：输入 Token 数超过模型的上下文窗口限制；或消息格式不符合 API 规范。当前主流模型上下文处于 40 万 Token 量级，旗舰长上下文型号可达百万 Token 量级，具体上限以官方文档为准。

**解决方案**：

```python
def truncate_context(conversation_history, max_messages=20):
    """超过限制时丢弃最早的消息，保留最近历史"""
    if len(conversation_history) <= max_messages:
        return conversation_history
    return conversation_history[-max_messages:]

# 方案 2：在 RAG 场景使用上下文压缩检索器，减少送入模型的文档片段
# 方案 3：改用上下文窗口更长的型号（型号以厂商官方文档为准）
```

---

## E.2 向量库相关错误

### E.2.1 向量维度不匹配

**报错原文**：

```
ValueError: Dimension mismatch: query vector has 1536 dimensions, but the collection has 768 dimensions
```

**成因**：查询时使用的嵌入模型与建索引时不同；或不同批次文档使用了不同的嵌入模型。

**解决方案**：

```python
from langchain_openai import OpenAIEmbeddings

# 正确做法：索引和检索使用同一个嵌入模型实例
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(docs, embeddings)
results = vectorstore.similarity_search(query, k=5)

# 错误做法：建索引用 large、检索用 small，二者维度不一致，检索时直接报错
# index_embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
# query_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
```

### E.2.2 Chroma 数据库锁定

**报错原文**：

```
sqlite3.OperationalError: database is locked
```

**成因**：多个进程同时写入同一个 Chroma 数据库文件；或进程异常退出导致数据库锁未释放。

**解决方案**：

```python
# 方案 1：多进程场景改用服务模式
import chromadb

chroma_client = chromadb.HttpClient(host="localhost", port=8000)
vectorstore = Chroma(
    client=chroma_client,
    collection_name="my_collection",
    embedding_function=embeddings,
)

# 方案 2：确认无进程占用后，删除残留锁文件（路径按实际目录定位）
# 方案 3：每个进程使用独立的数据库目录
```

### E.2.3 FAISS 序列化 / 反序列化错误

**报错原文**：

```
ValueError: Unable to load FAISS index. Maybe the file is corrupt
```

**成因**：FAISS 索引文件损坏，或加载时未显式确认反序列化风险。

**解决方案**：

```python
from langchain_community.vectorstores import FAISS

# 保存索引
vectorstore.save_local("faiss_index")

# 加载索引：allow_dangerous_deserialization 是安全机制，仅在索引来源可信时开启
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True,
)
```

---

## E.3 LangGraph 工作流与状态错误

### E.3.1 状态键未定义

**报错原文**：

```
KeyError: 'messages' is not in the state schema
```

**成因**：节点函数返回了状态模式中未定义的键。

**解决方案**：

```python
from typing import TypedDict, Annotated, Sequence
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

# 返回的所有键必须在状态模式中声明
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    context: str
    retrieved_docs: list[str]

def my_node(state: AgentState) -> dict:
    return {
        "messages": state["messages"],     # 已定义
        "context": "some context",          # 已定义
        "retrieved_docs": ["doc1", "doc2"], # 已定义
        # "extra_key": "value"              # 未定义，会触发 KeyError
    }
```

### E.3.2 图结构不完整

**报错原文**：

```
ValueError: Graph must have at least one node
```

**成因**：图构建完成后没有添加任何节点；或边引用了不存在的节点名（注意大小写）。

**解决方案**：

```python
from langgraph.graph import StateGraph, START, END

builder = StateGraph(AgentState)

# 1. 添加节点
builder.add_node("model", model_node)
builder.add_node("tools", tools_node)

# 2. 设置入口
builder.add_edge(START, "model")

# 3. 添加边与条件边
builder.add_conditional_edges(
    "model",
    should_continue,
    {"continue": "tools", "end": END},
)
builder.add_edge("tools", "model")

# 4. 编译
graph = builder.compile()
```

### E.3.3 Checkpointer 配置错误

**报错原文**：

```
ValueError: Cannot resume from a non-existent checkpoint
```

**成因**：尝试恢复一个不存在的检查点；或图编译时未传入 checkpointer，运行后没有任何状态落盘。

**解决方案**：

```python
from langgraph.checkpoint.memory import InMemorySaver

# 编译时传入 checkpointer
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# 运行图（自动保存检查点）
result = graph.invoke(
    {"messages": [("human", "你好")]},
    config={"configurable": {"thread_id": "thread-1"}},
)

# 恢复执行时保持 thread_id 一致
result = graph.invoke(
    None,
    config={"configurable": {"thread_id": "thread-1"}},
)
```

### E.3.4 thread_id 缺失或不一致

**报错原文**：

```
ValueError: checkpointer requires thread_id in config
```

**成因**：配置了 checkpointer，但调用时的 `config` 中没有携带 `thread_id`；或同一段会话两次调用使用了不同的 `thread_id`，导致历史无法接续。

**解决方案**：

```python
# 同一段会话必须使用同一个 thread_id
config = {"configurable": {"thread_id": "user-123-session-1"}}

result = graph.invoke(
    {"messages": [{"role": "user", "content": "我的订单到哪了？"}]},
    config=config,
)

# 后续多轮对话复用同一个 config，不要重新生成 thread_id
```

---

## E.4 提示词与输出解析错误

### E.4.1 输出格式解析失败

**报错原文**：

```
OutputParserException: Failed to parse model output. Expected JSON object, got string
```

**成因**：模型输出不符合预期格式；或输出解析器与模型输出不匹配。

**解决方案**：

```python
# 方案 1：使用重试输出解析器
from langchain_classic.output_parsers import RetryOutputParser  # Legacy：pip install langchain-classic

# 方案 2：OutputFixingParser 已移入 langchain_classic，仅作历史对照
# 需先 pip install langchain-classic，再从 langchain_classic.output_parsers 导入

# 方案 3（推荐）：使用 with_structured_output，由模型侧约束输出结构
structured_llm = llm.with_structured_output(SchemaModel)
```

### E.4.2 提示词过长

**报错原文**：

```
ValueError: Prompt template has too many tokens
```

**成因**：提示词模板拼装出的提示词超过模型上下文窗口。

**解决方案**：

```python
# 方案 1：上下文压缩检索器；LLMChainExtractor 已移入 langchain_classic
# 需先 pip install langchain-classic，再从
# langchain_classic.retrievers.document_compressors 导入

# 方案 2：限制检索数量
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 方案 3：改用上下文窗口更长的型号（以官方文档为准）
```

### E.4.3 response_format / structured_response 取值错误

**报错原文**：

```
KeyError: 'structured_response'
```

**成因**：使用 `response_format=` 做结构化输出时，结构化结果通过返回字典的 `structured_response` 键取出；直接访问消息列表、或按旧版本字典键取值会触发该错误。策略参数（`ToolStrategy` / `ProviderStrategy`）用错类型也会报错。

**解决方案**：

```python
from langchain.agents import create_agent

agent = create_agent(
    model=os.getenv("OPENAI_MODEL"),
    tools=[],
    response_format=Recipe,  # 传入 Pydantic 模型
)

result = agent.invoke({"messages": [{"role": "user", "content": "提取一份菜谱"}]})

# 结构化结果从 structured_response 取出
recipe = result["structured_response"]
```

---

## E.5 依赖、导入与版本兼容错误

### E.5.1 ModuleNotFoundError：缺少集成包

**报错原文**：

```
ModuleNotFoundError: No module named 'langchain_openai'
```

**成因**：缺少对应的集成包；或包已安装但版本不被当前核心包接受。

**解决方案**：

```bash
# 按附录 C 的统一依赖清单安装，不要单独钉死旧版本
pip install -r requirements.txt
```

```python
# 仅在独立包确实缺失时单独安装对应 Partner Package
# pip install langchain-openai
```

### E.5.2 ModuleNotFoundError：`langchain.memory` 等旧模块已移除

**报错原文**：

```
ModuleNotFoundError: No module named 'langchain.memory'
```

**成因**：LangChain 1.x 已把旧的 Memory 类（`ConversationBufferMemory`、`ConversationSummaryMemory` 等）移出核心包，`from langchain.memory import ...` 无法再导入。主线记忆方案是 checkpointer + `thread_id`（短期记忆）与 `Store`（跨会话长期记忆）。

**解决方案**：

```python
# 主线做法：短期记忆交给 checkpointer + thread_id
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=os.getenv("OPENAI_MODEL"),
    tools=[],
    checkpointer=InMemorySaver(),
)

# 跨会话的长期记忆使用 Store，而不是旧 Memory 类
```

```bash
# 确需对照旧版代码时，再单独安装历史过渡包
pip install langchain-classic
# 旧类从 langchain_classic.memory 导入，官方标注为过渡方案
```

### E.5.3 旧版预构建智能体函数弃用警告

**报错原文**：

```
DeprecationWarning: <旧版 langgraph.prebuilt 预构建智能体函数> is deprecated and will be removed in a future release.
```

**成因**：LangGraph v1 已弃用 `langgraph.prebuilt` 包内的旧版预构建智能体函数，智能体入口统一为 `langchain.agents.create_agent`。旧函数在过渡期内可能仍可运行，但不再推荐用于新项目。

**解决方案**：

```python
from langchain.agents import create_agent

agent = create_agent(
    model=os.getenv("OPENAI_MODEL"),
    tools=[query_order],
    system_prompt="你是电商客服助手，回答简洁准确。",
)
```

参数迁移对照：`prompt=` / `state_modifier=` 改为 `system_prompt=`；`pre_model_hook=` / `post_model_hook=` 改为中间件（middleware）的 `before_model` / `after_model` 钩子。

### E.5.4 `langchain-openai` 与 `langchain-core` 版本不兼容

**报错原文**：

```
ImportError: cannot import name 'xxx' from 'langchain_core'
# 或安装解析时提示 langchain-openai 要求 langchain-core >= 1.8.x
```

**成因**：集成包与核心包各自独立演进，混装低版本会破坏包间约束；例如把 `langchain-openai` 锁到旧线版本，会与当前 `langchain-core` 不兼容。

**解决方案**：

```bash
# 按附录 C 的区间约束对齐依赖，不要钉死旧小版本
pip install -r requirements.txt

# 检查包间是否存在冲突
pip check
```

> 包间约束的权威清单见附录 C；升级时先看核心包与集成包的下限要求，再决定安装版本区间。

### E.5.5 Pydantic 版本冲突

**报错原文**：

```
pydantic.errors.PydanticImportError: `BaseSettings` has been moved to `pydantic-settings`
```

**成因**：Pydantic v2 将部分模块独立出去；或 LangChain 与 Pydantic 版本组合不兼容。

**解决方案**：

```bash
# 方案 1：按统一依赖清单重建环境
pip install -r requirements.txt

# 方案 2：如代码使用 BaseSettings，单独安装 pydantic-settings
pip install pydantic-settings
```

```python
# 替换导入：from pydantic import BaseSettings
from pydantic_settings import BaseSettings
```

---

## E.6 排错决策路径

收到报错后，先按类别定位排查方向：API 与密钥类先核对凭证、限额与上下文长度；向量库类先核对嵌入模型一致性与库连接；图编排类先核对状态 schema、节点边、checkpointer 与 `thread_id`；解析类优先改用结构化输出；导入与版本类按附录 C 对齐依赖区间。整体路径如图 E-1 所示。

```mermaid
flowchart TD
    A["收到报错信息"] --> B{"报错类别"}
    B -->|"401/403/429/400"| C["API 与密钥问题"]
    B -->|"维度/锁/加载失败"| D["向量库问题"]
    B -->|"KeyError/编译/检查点"| E["LangGraph 状态与编排"]
    B -->|"解析失败/格式错误"| F["提示词与输出解析"]
    B -->|"导入失败/版本警告"| G["依赖与版本兼容"]
    C --> C1["核对密钥、限额与上下文长度"]
    D --> D1["核对嵌入模型与库连接"]
    E --> E1["核对状态 schema 与 thread_id"]
    F --> F1["改用结构化输出，压缩上下文"]
    G --> G1["按附录 C 对齐依赖区间"]
```

<p align="center"><b>图 E-1 排错决策树：报错类型与排查方向</b></p>

---

## E.7 推荐学习资源

### E.7.1 官方排错资源

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain 错误与调试 | https://python.langchain.com/docs/how_to/debugging/ | 官方调试指南 |
| LangGraph 故障排除 | https://langchain-ai.github.io/langgraph/troubleshooting/ | LangGraph 排错文档 |
| OpenAI 错误码指南 | https://platform.openai.com/docs/guides/error-codes | OpenAI 错误码说明 |
| LangChain GitHub Issues | https://github.com/langchain-ai/langchain/issues | 搜索已知问题 |

### E.7.2 社区调试资源

| 资源 | 链接 | 说明 |
|------|------|------|
| Stack Overflow LangChain | https://stackoverflow.com/questions/tagged/langchain | 社区问答 |
| LangChain Discord | https://discord.com/invite/langchain | 官方 Discord 社区 |
| LangChain GitHub Discussions | https://github.com/langchain-ai/langchain/discussions | 讨论区 |

### E.7.3 调试工具

| 资源 | 链接 | 说明 |
|------|------|------|
| LangSmith 追踪 | https://smith.langchain.com/ | 官方可观测性平台 |
| Python pdb 调试器 | https://docs.python.org/3/library/pdb.html | 断点调试 |
| Rich 调试输出 | https://rich.readthedocs.io/ | 格式化控制台输出，便于查看数据结构 |

---

> **排查步骤建议**：第一步，仔细阅读错误信息全文，定位报错所在的文件和行号；第二步，按本附录的类别对照表查找已知解决方案；第三步，开启 LangChain 调试模式，查看完整调用链信息；第四步，确认依赖版本兼容性（见附录 C）；最后，在官方 GitHub Issues 或 Discord 社区搜索是否已有解决方案。

---

*本附录示例基于 Python 3.13+ 与 LangChain 1.x / LangGraph 1.x；报错文案随版本演进可能略有差异，以官方文档与异常栈为准。*
