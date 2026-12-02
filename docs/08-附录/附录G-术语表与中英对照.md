# 附录G 术语表与中英对照

> 本附录统一全书使用的核心术语，提供中英文对照与简要定义。术语首次在正文中出现时，采用"中文（英文，缩写）"的写法，后续章节直接使用中文简称；缩写含义与第 4 章术语表保持一致。

## G.1 框架与抽象

| 中文名称 | 英文名称（缩写） | 定义 |
|---------|---------|------|
| 可运行接口 | Runnable Interface | 所有 LangChain 组件的统一调用协议，定义 `invoke` / `stream` / `batch` 等方法 |
| 链式表达式语言 | LCEL（LangChain Expression Language） | 基于 Runnable 的声明式链组合语法，使用管道操作符 `|` 串联组件 |
| 聊天模型 | Chat Model | 封装大模型服务的统一接口，接收消息列表，返回 AI 消息 |
| 提示词模板 | Prompt Template | 可参数化的提示词对象，支持变量替换和多角色消息组织 |
| 输出解析器 | Output Parser | 将模型的自然语言输出转化为结构化数据的组件 |
| 消息 | Message | 对话中的最小数据单元，分为 System / Human / AI / Tool 等类型 |
| 标准内容块 | content_blocks | 消息内容的标准结构化片段，兼容文本、图片、工具调用等多模态片段 |
| 工具 | Tool | 模型可调用的外部函数，具有名称、描述和参数 Schema |
| 智能体 | Agent | v1 中由模型、工具与中间件组成的执行骨架，统一入口 `create_agent`，遵循感知-决策-行动循环 |
| Agent 入口 | `create_agent` | `langchain.agents.create_agent`，v1 唯一的 Agent 工厂函数 |
| 中间件 | Middleware | 挂在 Agent 执行链上的钩子组件，通过 `before_model` / `after_model` / `wrap_model_call` 承载摘要、脱敏、人工审批等横切逻辑 |
| 记忆 | Memory | 旧版记忆概念；v1 主线为 checkpointer 短期记忆加 Store 长期记忆，Legacy Memory 归入 langchain-classic |
| 回调 | Callback | 组件执行过程中触发的事件通知机制 |
| 合作伙伴包 | Partner Package | 针对特定服务商的独立集成包，由框架团队与服务商联合维护 |
| 模型上下文协议 | MCP（Model Context Protocol） | 标准化的工具与数据接入协议，用于扩展 Agent 可调用的外部能力 |

## G.2 检索增强生成（RAG）

| 中文名称 | 英文名称（缩写） | 定义 |
|---------|---------|------|
| 检索器 | Retriever | 在向量存储或知识库中检索相关文档的统一接口 |
| 文档 | Document | 从数据源加载的原始文档对象，包含正文与元数据 |
| 文本块 | Chunk | 长文档切分后得到的片段，是检索与生成的基本单位 |
| 嵌入 | Embedding | 将文本转化为高维向量的表示结果 |
| 向量存储 | Vector Store | 存储和检索高维嵌入向量的数据库 |
| 切分策略 | Chunking Strategy | 文档切分的规则与参数，如按字符、句子、语义边界切分 |
| 元数据 | Metadata | 附加在文档或文本块上的结构化信息，如来源、时间、标签 |
| 嵌入空间 | Embedding Space | 所有嵌入向量所处的高维空间，语义相近的文本在空间中距离更近 |
| 相似度 | Similarity | 衡量两个嵌入向量相近程度的指标，常用余弦相似度 |
| 检索 | Retrieval | 根据问题从知识库中定位相关文本块的环节 |
| 生成 | Generation | 模型基于检索到的上下文与问题产出回答的环节 |

## G.3 LangGraph 工作流编排

| 中文名称 | 英文名称（缩写） | 定义 |
|---------|---------|------|
| 状态 | State | 图中所有节点共享的数据结构，定义工作流需要传递和管理的全部信息 |
| 节点 | Node | 图中的计算单元，接收当前状态并返回状态更新 |
| 边 | Edge | 节点之间的控制流转移关系 |
| 条件边 | Conditional Edge | 根据当前状态动态决定下一个节点的边 |
| 状态更新策略 | Reducer | 定义多个节点同时更新同一字段时的合并策略（追加、覆盖等） |
| 检查点 | Checkpoint | 图执行过程中的状态快照，用于持久化和恢复 |
| 检查点后端 | Checkpointer | 保存检查点的持久化后端（内存 / SQLite / PostgreSQL 等），配合 `thread_id` 恢复同一段会话 |
| 会话线程 | `thread_id` | 标识一段会话的键，checkpointer 按它存取短期记忆 |
| 长期记忆 | Store | 跨会话保存用户画像、历史事实等持久信息的存储，供不同会话检索复用 |
| 子图 | Subgraph | 嵌套在父图中的独立图，拥有自己的状态空间 |
| 命令对象 | Command | 细粒度状态更新与路由指令，可在节点返回时同时修改状态并指定下一步 |
| 注释 | Annotation | 状态字段的标注，用于绑定 Reducer 与元信息 |
| 中断 | Interrupt | 人机交互或暂停恢复机制：执行到指定位置时暂停并等待外部决策，配合 checkpointer 恢复运行 |
| Pregel 超步模型 | Pregel | LangGraph 底层采用的图计算模型，按超步（superstep）同步推进节点执行 |
| 深度智能体 | Deep Agents | 面向复杂任务的 Agent 形态，强调任务分解、多步规划与跨工具协作 |

## G.4 大模型与工程实践

| 中文名称 | 英文名称（缩写） | 定义 |
|---------|---------|------|
| 工具调用 | Tool Call | 模型在回复中请求调用某个工具及其参数的行为 |
| 函数调用 | Function Calling | 模型按函数签名输出结构化调用请求的能力 |
| 少样本示例 | Few-shot Examples | 在提示词中给出的输入-输出示例，用于引导模型行为 |
| 上下文窗口 | Context Window | 模型单次可处理的最大 Token 数量，含输入与输出 |
| 编排 | Orchestration | 对多个组件、步骤与数据流的调度组织 |
| 可观测性 | Observability | 通过追踪、日志、指标了解系统内部运行状态的能力 |
| 模板 | Template | 可复用的提示词或工作流骨架，通过参数填充得到具体实例 |
| 流式输出 | Streaming | 以生成器方式逐步返回模型输出的调用模式 |
| 批量处理 | Batch | 一次提交多个输入并行处理并返回多个输出 |
| 异步 | Async | 基于 asyncio 的非阻塞调用方式，包含 `ainvoke` / `astream` / `abatch` |
| 配置 | Configuration | 运行时参数与会话标识，如 `thread_id`、回调处理器、环境变量 |
| 部署 | Deployment | 将应用封装为可对外提供服务的运行形态，如 REST API、服务化端点 |
| 评估 | Evaluation | 用数据集与指标衡量应用质量、稳定性与成本的过程 |
| 人机协同 | Human-in-the-Loop | 在自动化流程中引入人工审批、确认或修正的设计模式 |

## G.5 术语使用规则

1. **首次出现**：新章节首次引入术语时，写"中文（英文，缩写）"；同一章后续直接使用中文简称。
2. **缩写优先**：行业通用缩写（LCEL、RAG、MCP、FSM）在不引起歧义时直接使用。
3. **新旧区分**：Legacy Chain、Legacy Memory 等旧版概念在本书中标注"历史方案，归入 langchain-classic"，不与 v1 主线术语混用。
4. **一致性**：同一概念在全书使用同一译名，不在不同章节更换中文说法。
