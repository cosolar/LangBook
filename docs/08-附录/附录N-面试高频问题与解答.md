# 附录N 面试高频问题与解答

> 本附录整理大模型应用开发岗位面试中出现频率较高的问题，涵盖基础理论、LangChain/LangGraph、RAG、智能体、v1 主线实践、工程部署与系统设计。每题给出参考答案与关键知识点。答案口径对齐 LangChain 1.x / LangGraph 1.x，Python 版本为 3.13+，包间约束见附录 C。

面试考点可归为六个方向，彼此关联：基础理论是底盘，框架与图编排是主线，RAG 与 v1 工程实践是高频追问，系统设计综合考察落地能力，如图 N-1 所示。

```mermaid
flowchart TD
    A["LLM 应用面试"] --> B["基础理论"]
    A --> C["LangChain 框架"]
    A --> D["LangGraph 与智能体"]
    A --> E["RAG 与检索"]
    A --> F["v1 主线与工程"]
    A --> G["系统设计"]
    B --> B1["Transformer/Token/注意力"]
    C --> C1["Runnable/LCEL/中间件"]
    D --> D1["状态图/ReAct/多智能体"]
    E --> E1["切分/嵌入/检索/评估"]
    F --> F1["记忆/结构化输出/网关/成本"]
    G --> G1["知识库/客服/评估体系"]
```

<p align="center"><b>图 N-1 面试考点分布知识地图</b></p>

---

## N.1 基础理论

### N.1.1 Q1：什么是大语言模型（LLM）？它是如何工作的？

**参考答案**：大语言模型（LLM）是基于 Transformer 架构的深度学习模型，在大规模文本数据上预训练，学习语言的统计规律和知识表示。其核心是"下一个词预测"任务——给定上文，预测最可能的下一个词，并以自回归方式逐段生成文本。

**关键知识点**：Transformer 架构（自注意力、多头注意力）；预训练 + 微调范式；自回归生成；上下文窗口限制。

### N.1.2 Q2：什么是注意力机制？为什么它对 LLM 很重要？

**参考答案**：注意力机制（Attention Mechanism）允许模型在处理每个词时，关注输入序列中其他位置的信息并分配不同权重。自注意力（Self-Attention）让每个词都能"看到"序列中的所有其他词，这是 Transformer 处理长距离依赖的关键。

### N.1.3 Q3：解释 Token 的概念。如何计算？

**参考答案**：Token 是模型处理和生成的最小文本单位，可以是一个词、子词或字符。Token 数量通常使用模型对应的 Tokenizer 计算（如 OpenAI 模型对应 tiktoken）。不同 Tokenizer 的分词结果不同，Token 数量也不同；中文通常每个字约对应 1.5–2 个 Token。

### N.1.4 Q4：什么是 RAG？它解决了什么问题？

**参考答案**：RAG（Retrieval-Augmented Generation，检索增强生成）是一种"先检索、后生成"的架构。它缓解 LLM 的三类问题：知识截止（无法获取最新信息）、幻觉（编造不存在的信息）、私有数据不可访问（企业数据不在训练集中）。RAG 的核心价值是把知识检索与语言生成解耦，使知识可以独立更新、精确溯源。

---

## N.2 LangChain 框架

### N.2.1 Q5：LangChain 的核心设计思想是什么？

**参考答案**：核心是组合式设计（Compositional Design）：模块化——把 LLM 应用拆成职责单一的组件；统一接口——所有组件实现 Runnable 接口；可替换性——切换模型或向量库无需改动业务逻辑；可组合性——通过 LCEL 的 `|` 操作符或 `.pipe()` 自由组合模块。

### N.2.2 Q6：什么是 Runnable 接口？它有哪些核心方法？

**参考答案**：Runnable 是 LangChain 中所有可调用组件的统一协议。核心方法包括：`invoke` 同步调用、`ainvoke` 异步调用、`stream` 流式输出、`astream` 异步流式、`batch` 批量调用、`abatch` 异步批量。任何实现 Runnable 接口的组件都可以通过 LCEL 自由组合。

### N.2.3 Q7：LCEL 是什么？它相对于传统 Chains 有哪些优势？

**参考答案**：LCEL（LangChain Expression Language）是声明式链构建语法。优势包括：简洁直观，用 `|` 串联组件；内部做了流式传播与并行执行优化；支持 `RunnableParallel`、`RunnablePassthrough` 等组合模式；原生支持流式与异步，无需额外代码。

### N.2.4 Q8：LangChain 1.x 相比 0.x 有哪些重大变化？

**参考答案**：

- **包结构重构**：第三方集成迁入独立 Partner Package（如 `langchain-openai`），`langchain-community` 仅保留长尾集成。
- **Pydantic v2 独占**：不再兼容 Pydantic v1。
- **智能体入口统一**：主线为 `langchain.agents.create_agent`，配合中间件（middleware）扩展；旧 `AgentExecutor` 与旧版预构建智能体函数属于过渡或弃用路线。
- **记忆主线调整**：短期记忆使用 checkpointer + `thread_id`，长期记忆使用 `Store`；旧 Memory 类移入 `langchain_classic`。
- **安全与性能**：序列化需要显式确认；Runnable 调用链路做了性能优化。

---

## N.3 LangGraph 与智能体

### N.3.1 Q9：LangGraph 和 LangChain Chains 的区别是什么？各自适用于什么场景？

**参考答案**：LangChain Chains 是线性或简单分支的执行管道，适用于确定性、固定执行顺序的任务（如文档处理管道）。LangGraph 是基于状态图的工作流引擎，支持循环（智能体的观察-思考-行动循环）、条件路由、人机交互（中断与恢复）、子图嵌套等复杂模式，适用于需要动态决策和状态管理的场景。LangGraph 可以看作 LangChain 的编排扩展，线性链也能用 LangGraph 实现。

### N.3.2 Q10：Agent 的 ReAct 模式是什么？它是如何工作的？

**参考答案**：ReAct（Reasoning + Acting）是把推理与行动结合的智能体模式。流程为：接收用户输入后模型推理（Think），决定调用什么工具（Act），根据工具返回结果继续推理（Observe），直到得出最终答案；该过程循环进行。Python 主线实现入口是 `langchain.agents.create_agent`；旧版 `langgraph.prebuilt` 预构建智能体函数已被弃用，新项目不应再使用。

### N.3.3 Q11：什么是 Human-in-the-Loop？在 LangGraph 中如何实现？

**参考答案**：Human-in-the-Loop（人机协同）是在自动化工作流中插入人工审批或干预节点。LangGraph 通过 `interrupt` 机制实现：在节点执行前后中断图执行，等待外部（通常是人工）确认或修改状态后继续；v1 也可通过 `HumanInTheLoopMiddleware` 对敏感工具调用做审批拦截。典型场景包括内容审核、交易审批、高风险操作确认。

### N.3.4 Q12：Multi-Agent 系统有哪几种常见协作模式？

**参考答案**：常见模式包括：层级式（Manager-Agent，管理节点调度多个子智能体）；顺序传递式（Pipeline，智能体 A 的输出传给 B）；辩论式（多个智能体就同一问题辩论）；共享工作空间式（通过公共状态或消息队列共享信息）。选型取决于任务复杂度与智能体之间的依赖关系。

---

## N.4 RAG 与检索

### N.4.1 Q13：描述一个高质量 RAG 系统需要考虑哪些关键环节？

**参考答案**：文档预处理（格式转换、元数据提取、质量过滤）；文本切分策略（切分大小、重叠窗口、语义边界）；嵌入模型选择（按语种与领域选型）；向量库选型（规模、检索速度、混合搜索支持）；检索策略（查询重写、多查询、HyDE、重排序）；提示词设计（限定基于上下文回答）；评估与监控（忠实度、相关性、检索精度持续追踪）。

### N.4.2 Q14：什么是查询重写（Query Rewriting）？为什么需要它？

**参考答案**：查询重写是把用户原始问题改写为更适合检索的形式。用户查询往往模糊、简短或包含指代（如"它的价格是多少"），与文档表述差异大，直接检索效果不佳。常见方法：用 LLM 把原始问题改写为多个检索查询；在多轮对话中结合历史消除指代；把问题扩展为包含更多关键信息的完整查询。

### N.4.3 Q15：如何处理 RAG 中的"检索不到"问题？

**参考答案**：优化索引策略（语义切分、更好的嵌入模型）；改进检索策略（多查询扩展、查询重写、向量 + 关键词混合检索）；设置退路策略（放宽检索条件重试）；明确兜底回答，告知用户"未找到相关信息"，而不是让模型凭空生成。

---

## N.5 v1 主线与工程实践

### N.5.1 Q16：中间件（middleware）解决什么问题？

**参考答案**：中间件是 v1 的核心扩展机制，把过去散落在提示词拼接、前后置钩子中的横切逻辑（人工审批、PII 脱敏、历史摘要、日志监控）收拢为可复用组件。常用钩子包括 `before_model`（模型调用前处理消息）、`after_model`（模型返回后处理输出）、`wrap_model_call`（包裹整次模型调用）。相比在业务代码里手写前后置逻辑，中间件可跨智能体复用、便于测试。

### N.5.2 Q17：为什么旧版预构建智能体函数被弃用？v1 智能体入口是什么？

**参考答案**：v1 把智能体骨架统一到 `langchain.agents.create_agent`，以"模型 + 工具 + 中间件"的可配置方式组装执行骨架。迁移要点：`prompt=` / `state_modifier=` 改为 `system_prompt=`；`pre_model_hook=` / `post_model_hook=` 改为中间件的 `before_model` / `after_model` 钩子。旧函数在过渡期内可能仍可运行，但新项目应直接使用 `create_agent`。

### N.5.3 Q18：短期记忆和长期记忆各怎么实现？

**参考答案**：短期记忆由 checkpointer + `thread_id` 实现：编译图或创建智能体时传入 `InMemorySaver` 等检查点后端，调用时在 `config` 中携带 `configurable.thread_id`，同一 `thread_id` 即为同一段会话，历史按检查点保存。长期记忆使用 `Store`，跨 `thread` 保存键值或向量形式的用户信息，不随单段会话结束而消失。旧版 `ConversationBufferMemory` 等类已移入 `langchain_classic`，仅作历史对照。

### N.5.4 Q19：结构化输出怎么取结果？

**参考答案**：调用时用 `response_format=` 传入 Pydantic 模型；结构化结果从返回字典的 `structured_response` 键取出，例如 `result["structured_response"]`。不要直接从消息列表里拼装结构化字段。需要在工具侧约束输出时，可参考 `ToolStrategy` / `ProviderStrategy`。

### N.5.5 Q20：`langchain_classic` 的历史定位是什么？

**参考答案**：`langchain_classic` 承载已移出核心包的历史组件，包括 Legacy Chain、旧 Memory 类、旧 Retriever 与旧 Output Parser 等。它只在迁移或对照旧版代码时单独安装（`pip install langchain-classic`），不作为新主线依赖；新项目应使用 checkpointer、Store、LCEL 与 `create_agent` 等 v1 能力。

### N.5.6 Q21：运行时上下文（context）怎么传递？

**参考答案**：通过 `context_schema=Context` 定义上下文结构，调用时用 `agent.invoke(..., context=Context(...))` 传入；工具与中间件内部通过 `runtime.context` 读取。相比早期把用户编号塞进 `config["configurable"]` 的做法，上下文结构有类型约束，可读性与可维护性更好。

### N.5.7 Q22：什么是模型网关（Model Gateway）？它解决了什么问题？

**参考答案**：模型网关是统一管理多模型调用的中间层。解决的问题包括：多模型切换（统一接口对接不同厂商）；负载均衡与限流；成本管理与路由（按任务复杂度选择模型）；故障转移（主模型失败时降级到备用模型）；密钥集中管理。

### N.5.8 Q23：如何控制 LLM 应用的 Token 成本？

**参考答案**：按任务复杂度选择模型（简单任务用小模型，复杂任务用大模型）；对重复查询做响应缓存；限制历史对话长度，用摘要压缩历史；精简提示词，去除冗余指令和示例；按任务类型做模型路由；合并小请求为批量处理；设置每日 Token 消耗上限与告警阈值。

---

## N.6 系统设计题

### N.6.1 Q24：设计一个企业知识库问答系统，你会如何设计整体架构？

**参考答案**：

**架构分层**：

1. 数据层：文档加载器（PDF/Word/网页）→ 文本切分器 → 向量库 + 全文索引。
2. 检索层：查询重写 → 混合检索 → 重排序 → 上下文压缩。
3. 推理层：多轮对话管理 → 模型调用 → 答案生成。
4. 应用层：API 网关 → 认证授权 → 流式输出 → 前端展示。

**关键设计决策**：选择混合搜索（向量 + BM25）提升召回率；实现对话式 RAG 支持多轮交互；添加来源引用与忠实度检查；缓存高频问题提升响应速度；设计后台监控检索质量与用户反馈。

### N.6.2 Q25：如何评估一个 RAG 系统的好坏？你会关注哪些指标？

**参考答案**：

**检索质量指标**：Recall@K（前 K 个结果包含相关文档的比例）；MRR（第一个相关结果的排名倒数）；NDCG（考虑排序质量）。

**生成质量指标**：Faithfulness 忠实度（回答是否基于检索文档）；Answer Relevance 答案相关性；Context Precision 上下文精确度（检索结果中相关文档的比例）。

**系统性能指标**：端到端延迟（P50/P95/P99）；检索延迟；首 Token 生成延迟；吞吐量（QPS）。

### N.6.3 Q26：设计一个多智能体协作系统，用于客户服务场景。

**参考答案**：

**智能体角色设计**：路由智能体（分析意图，分配专业智能体）；订单查询智能体（查询订单状态、物流，调用订单系统 API）；售后处理智能体（退换货、退款，需要人工审批节点）；知识库智能体（产品使用问题，走 RAG 管道）；投诉升级智能体（复杂投诉转接人工客服）。

**协作流程**：用户消息 → 路由智能体分类 → 分配专业智能体 → 调用工具处理 → 敏感操作进入人机协同审批 → 各智能体共享对话上下文。

**技术选型**：用 LangGraph 的 `StateGraph` 编排工作流；用子图封装每个智能体的内部逻辑；用 LangSmith 追踪多智能体完整调用链。

---

## N.7 推荐学习资源

### N.7.1 面试准备资源

| 资源 | 链接 | 说明 |
|------|------|------|
| AI 大模型面试指南 | https://github.com/luhengshiwo/LLMForEverybody | LLM 面试知识汇总 |
| 大模型八股文 | https://github.com/ai-Interview/AI-Interview | AI 面试高频问题 |
| 系统设计面试 | https://github.com/checkcheckzz/system-design-interview | 系统设计面试参考 |
| LangChain 面试题（掘金） | https://juejin.cn/search?query=LangChain%20面试 | 中文面试题 |
| HuggingFace NLP 面试 | https://huggingface.co/learn/nlp-course | NLP 基础知识复习 |
| LeetCode | https://leetcode.com/ | 算法与数据结构练习 |

### N.7.2 技术深度准备

| 资源 | 链接 | 说明 |
|------|------|------|
| 李宏毅机器学习 | https://speech.ee.ntu.edu.tw/~hylee/ml/ | ML 基础复习，学期页面以官网为准 |
| 3Blue1Brown 神经网络 | https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi | 可视化深度学习原理 |
| Andrej Karpathy 教程 | https://karpathy.ai/zero-to-hero.html | 从零构建神经网络 |

### N.7.3 模拟面试

| 资源 | 链接 | 说明 |
|------|------|------|
| Pramp | https://www.pramp.com/ | 免费模拟面试平台 |
| Google Interview Warmup | https://interviewwarmup.withgoogle.com/ | Google 面试热身 |
| interviewing.io | https://interviewing.io/ | 匿名模拟面试 |

---

> **面试建议**：关键在于理解原理，而不是背诵答案。理解每个问题的核心知识点后，结合自己的项目经验组织回答；面试官更看重思考过程和技术深度，而非标准答案的精确复述。同时应关注框架当前版本的 API 状态，避免把已弃用写法当作最佳实践回答。

---

*本附录答案口径对齐 LangChain 1.x / LangGraph 1.x 与 Python 3.13+；包间版本约束见附录 C。*
