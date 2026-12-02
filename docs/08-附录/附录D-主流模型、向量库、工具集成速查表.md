# 附录D 主流模型、向量库、工具集成速查表

> 本附录为读者提供 LangChain/LangGraph 生态中主流模型提供商、向量数据库、工具集成的一站式速查表，包含集成包名、配置方式、支持特性与选型判断。
>
> 口径说明：代码中的模型名统一从环境变量读取（见前言 0.5 节），下表"当前模型系列"仅作为事实陈述，不写具体单价与发布日期；上下文窗口以各厂商官方文档为准，当前主流型号处于 **40 万 Token 量级**，部分旗舰长上下文型号达到 **百万 Token 量级**。包间版本约束见附录 C。

---

## D.1 大模型提供商集成

### D.1.1 海外模型

| 提供商 | 集成包 | Chat Model 类名 | 当前模型系列（事实陈述） | 支持特性 | 选型判断 |
|--------|--------|------------------|--------------------------|----------|----------|
| OpenAI | `langchain-openai` | `ChatOpenAI` | GPT-5 系列、o 系列推理模型 | 流式、工具调用、结构化输出、多模态 | 通用问答与工具调用首选，生态集成最完整 |
| Anthropic | `langchain-anthropic` | `ChatAnthropic` | Claude Sonnet 4.x、Claude Opus 4.x | 流式、工具调用、长上下文 | 长文本推理与代码任务表现突出，按任务复杂度选型 |
| Google | `langchain-google-genai` | `ChatGoogleGenerativeAI` | Gemini 2.5 系列 | 流式、工具调用、多模态、超长上下文 | 多模态与长上下文场景可优先评估 |
| Mistral AI | `langchain-mistralai` | `ChatMistralAI` | Mistral Large 系列 | 流式、工具调用 | 欧洲模型合规场景，可作备选 |
| Cohere | `langchain-cohere` | `ChatCohere` | Command 系列 | 流式、工具调用、RAG 优化 | 检索增强场景可评估其 RAG 专用型号 |
| AWS Bedrock | `langchain-aws` | `ChatBedrock` | 托管的 Claude、Llama、Titan 等型号 | 流式、工具调用 | 已在 AWS 体系内、需私有化合规时选用 |
| Azure OpenAI | `langchain-openai` | `AzureChatOpenAI` | 与 OpenAI 同源型号（按部署名接入） | 同 OpenAI，适配 Azure | 企业已采购 Azure 额度、需区域合规时选用 |

### D.1.2 国内模型

> **说明**：下表类名以 `langchain-community` 0.4.x 的实际导出为准（已逐一 import 核对），集成包一栏随社区包拆分可能变动；国产服务商普遍提供 OpenAI 兼容端点，接入时优先复用 `langchain-openai`，可避免专用包版本滞后。

| 提供商 | 集成包 | Chat Model 类名 | 当前模型系列（事实陈述） | 支持特性 | 选型判断 |
|--------|--------|------------------|--------------------------|----------|----------|
| 阿里云（通义千问） | `langchain-community`（内置） | `ChatTongyi` | Qwen3 系列 | 流式、工具调用、多模态 | 国内云体系内首选之一，文档与工具链完善 |
| 智谱 AI | `langchain-community`（内置） | `ChatZhipuAI` | GLM 系列 | 流式、工具调用 | 国内开源与商业双线，可按额度与效果选型 |
| DeepSeek | `langchain-deepseek`；亦可走 OpenAI 兼容接口 | `ChatDeepSeek`；兼容方式用 `chat_openai.ChatOpenAI` | DeepSeek-V3、DeepSeek-R1 系列 | 流式、推理、工具调用 | 高性价比推理场景，兼容接口便于切换 |
| 腾讯混元 | `langchain-community`（内置） | `ChatHunyuan` | 混元 Turbo 系列 | 流式、工具调用 | 腾讯云生态内集成 |
| 百川智能 | `langchain-community` | `ChatBaichuan` | Baichuan 系列 | 流式、工具调用 | 中文场景备选 |
| MiniMax | `langchain-community` | `MiniMaxChat` | MiniMax 文本系列 | 流式、工具调用 | 长文本与对话场景备选 |
| 阶跃星辰 | `langchain-openai`（OpenAI 兼容接口） | `ChatOpenAI`（指向其兼容端点） | Step 系列 | 流式、工具调用 | 暂无专用集成类，通过兼容接口接入 |
| 零一万物 | `langchain-community` | `ChatYi` | Yi 系列 | 流式、工具调用 | 开源可本地部署路线备选 |
| 月之暗面（Moonshot） | `langchain-community` | `MoonshotChat` | Kimi 系列 | 流式、工具调用、长上下文 | 长文本阅读场景备选 |

### D.1.3 本地模型

| 解决方案 | 集成包 | Chat Model 类名 | 说明 | 选型判断 |
|----------|--------|------------------|------|----------|
| Ollama | `langchain-ollama` | `ChatOllama` | 本地模型管理器，支持 Llama、Qwen、DeepSeek 等开源型号 | 离线开发、隐私敏感场景首选 |
| HuggingFace | `langchain-huggingface` | `ChatHuggingFace` | 直接加载 Transformers 模型 | 研究与原型验证 |
| vLLM | 自定义集成 | — | 高性能推理引擎，适合规模化本地部署 | 生产级自托管推理 |
| llama.cpp | `langchain-llamacpp` | `ChatLlamaCpp` | 量化模型本地运行 | 资源受限的本地环境 |

---

## D.2 嵌入模型集成

| 提供商 | 集成包 | Embeddings 类名 | 代表型号 | 选型判断 |
|--------|--------|------------------|----------|----------|
| OpenAI | `langchain-openai` | `OpenAIEmbeddings` | text-embedding-3 系列 | 云端嵌入首选，效果稳定 |
| 阿里云 | `langchain-community` / 对应 Partner Package | `TongyiEmbeddings` | 通义嵌入系列 | 中文云端嵌入备选 |
| 智谱 AI | `langchain-community` | `ZhipuAIEmbeddings` | 智谱嵌入系列 | 中文云端嵌入备选 |
| Google | `langchain-google-genai` | `GoogleGenerativeAIEmbeddings` | Gemini 嵌入系列 | 多语言嵌入场景 |
| HuggingFace | `langchain-huggingface` | `HuggingFaceEmbeddings` | BGE、M3E 等开源中文模型 | 本地离线嵌入首选 |
| SentenceTransformers | `langchain-community` | `SentenceTransformerEmbeddings` | 开源句向量模型 | 本地原型与离线场景 |
| FastEmbed | `langchain-community` | `FastEmbedEmbeddings` | 轻量嵌入模型 | 对延迟与包体积敏感的场景 |
| Ollama | `langchain-ollama` | `OllamaEmbeddings` | 本地嵌入模型 | 与本地 LLM 同机部署 |

> 嵌入维度随型号变化，索引与检索必须使用同一个嵌入模型，维度不一致会直接报错，详见附录 E 的向量维度不匹配条目。

---

## D.3 向量数据库集成

| 向量库 | 集成类 | 存储方式 | 适用场景 | 选型判断 | 官网 |
|--------|--------|----------|----------|----------|------|
| Chroma | `Chroma` | 嵌入式 / 服务 | 本地开发、小规模 | 入门与原型最快上手，生产规模需另行评估 | https://www.trychroma.com/ |
| FAISS | `FAISS` | 嵌入式（内存） | 快速原型、单机 | 纯内存检索、无需独立服务时选用，不支持持久化集群 | https://github.com/facebookresearch/faiss |
| Milvus | `Milvus` | 分布式服务 | 生产级大规模 | 亿级向量、高并发检索的生产场景 | https://milvus.io/ |
| Qdrant | `QdrantVectorStore` | 独立服务 / 云 | 生产级 | 过滤检索能力强，部署与运维成本适中 | https://qdrant.tech/ |
| Pinecone | `PineconeVectorStore` | SaaS 云服务 | 云端托管 | 不愿自建向量库、接受 SaaS 时选用 | https://www.pinecone.io/ |
| Weaviate | `Weaviate` | 独立服务 / 云 | 生产级 | 需要混合检索与模块化模型支持时评估 | https://weaviate.io/ |
| Elasticsearch | `ElasticsearchStore` | 独立服务 / 云 | 全文 + 向量混合 | 已有 ES 集群、需关键词与向量统一检索 | https://www.elastic.co/ |
| pgvector | `PGVector` | PostgreSQL 扩展 | 与关系数据库共存 | 已有 PostgreSQL、希望减少存储组件时选用 | https://github.com/pgvector/pgvector |
| Redis | `RedisVectorStore` | 独立服务 / 云 | 缓存 + 向量 | 对低延迟缓存检索有要求时评估 | https://redis.io/ |

**集成代码示例**：

```python
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_milvus import Milvus

# embeddings 按 D.2 节选择对应嵌入模型初始化

# Chroma（本地开发常用）
vectorstore = Chroma(
    collection_name="my_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

# FAISS（本地快速原型）
vectorstore = FAISS.from_documents(documents, embeddings)

# Milvus（生产级分布式）
vectorstore = Milvus(
    embedding_function=embeddings,
    collection_name="my_collection",
    connection_args={"uri": "http://localhost:19530"},
)
```

---

## D.4 文档加载器集成

| 来源 | 加载器类 | 包 | 说明 |
|------|----------|-----|------|
| PDF | `PyPDFLoader` / `PDFMinerLoader` | pypdf / pdfminer | PDF 文档解析 |
| Word | `Docx2txtLoader` | python-docx | `.docx` 文件 |
| PowerPoint | `PPTXLoader` | python-pptx | `.pptx` 文件 |
| Excel | `OpenpyxlLoader` | openpyxl | `.xlsx` 文件 |
| CSV | `CSVLoader` | 内置 | CSV 表格 |
| Markdown | `UnstructuredMarkdownLoader` | unstructured | `.md` 文件 |
| HTML | `HTMLLoader` | beautifulsoup4 | 网页文件 |
| JSON | `JSONLoader` | 内置 | JSON 数据 |
| 网页 | `WebBaseLoader` | beautifulsoup4 + httpx | 在线网页抓取 |
| Notion | `NotionDirectoryLoader` | `langchain-community` | Notion 导出 |
| 百度网盘 | `BaiduNetdiskLoader` | `langchain-community` | 百度网盘文档 |
| 微信公众号 | 自定义加载 | 自定义 | 通过官方或第三方 API 采集 |

---

## D.5 工具集成

| 类别 | 工具 | 说明 | 使用场景 | 选型判断 |
|------|------|------|----------|----------|
| 搜索引擎 | `TavilySearchResults` | AI 搜索 API，为 Agent 优化 | Agent 实时搜索 | Agent 联网检索首选集成 |
| 搜索引擎 | `DuckDuckGoSearchResults` | 免费搜索 API | 原型验证 | 无密钥快速原型，生产稳定性有限 |
| 搜索引擎 | `GoogleSearchAPI` | Google 自定义搜索 | 生产级搜索 | 需覆盖英文与国际信息时选用 |
| 计算 | `CalculatorTool` | 数学计算 | 数值运算 | 涉及算式计算时标配 |
| 代码执行 | `PythonREPLTool` | Python 代码执行 | 代码生成验证 | 注意沙箱隔离，避免直接在生产开放 |
| 文件系统 | `ReadFileTool`、`WriteFileTool` | 文件读写 | 文件操作 | 本地 Agent 工作流，需限定目录范围 |
| Shell | `ShellTool` | Shell 命令执行 | 系统命令 | 高风险操作，必须配合审批与白名单 |
| 图像生成 | `DALLE3Tool` | 图像生成 | 图像生成 | 按需调用，注意生成内容合规 |
| 数据库 | `SQLDatabaseToolkit` | SQL 数据库操作 | 数据分析 | 只读账号优先，写操作需审批 |
| 网络请求 | `RequestsToolkit` | HTTP 请求 | API 调用 | 对接内部业务 API 时选用 |
| 向量库 | `VectorStoreToolkit` | 向量库检索 | RAG 工具化 | 把已有知识库暴露给 Agent 调用 |
| 信息提取 | `ExtractTool` | 结构化信息提取 | 信息抽取 | 配合 Pydantic 模型约束输出结构 |

---

## D.6 推荐学习资源

### D.6.1 模型提供商官方文档

| 资源 | 链接 | 说明 |
|------|------|------|
| OpenAI API 文档 | https://platform.openai.com/docs/ | OpenAI API 参考 |
| Anthropic API 文档 | https://docs.anthropic.com/ | Claude API 参考 |
| Google AI Studio | https://ai.google.dev/ | Gemini API 参考 |
| 阿里云百炼大模型平台 | https://help.aliyun.com/zh/model-studio/ | 通义千问 API 文档 |
| 智谱 AI 开放平台 | https://open.bigmodel.cn/ | GLM API 文档 |
| DeepSeek API | https://platform.deepseek.com/ | DeepSeek API 文档 |
| 腾讯混元 | https://cloud.tencent.com/product/hunyuan | 混元大模型文档 |
| Ollama | https://ollama.ai/library | 本地模型库 |

### D.6.2 向量数据库文档

| 资源 | 链接 | 说明 |
|------|------|------|
| Chroma 文档 | https://docs.trychroma.com/ | Chroma 完整文档 |
| Milvus 文档 | https://milvus.io/docs/ | Milvus 文档 |
| Qdrant 文档 | https://qdrant.tech/documentation/ | Qdrant 文档 |
| Pinecone 文档 | https://docs.pinecone.io/ | Pinecone 文档 |
| pgvector 文档 | https://github.com/pgvector/pgvector | pgvector GitHub |
| FAISS 文档 | https://faiss.ai/ | FAISS 官方文档 |

### D.6.3 LangChain 集成指南

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain 所有集成列表 | https://python.langchain.com/docs/integrations/providers/ | 完整集成列表 |
| LangChain Chat Models 集成 | https://python.langchain.com/docs/integrations/chat/ | 聊天模型集成 |
| LangChain Vector Stores 集成 | https://python.langchain.com/docs/integrations/vectorstores/ | 向量库集成 |
| LangChain Document Loaders | https://python.langchain.com/docs/integrations/document_loaders/ | 文档加载器集成 |
| LangChain Tools 集成 | https://python.langchain.com/docs/integrations/tools/ | 工具集成 |
| LangChain Embeddings 集成 | https://python.langchain.com/docs/integrations/text_embedding/ | 嵌入模型集成 |

### D.6.4 模型排行榜与对比

| 资源 | 链接 | 说明 |
|------|------|------|
| LMSYS Chatbot Arena | https://chat.lmsys.org/ | 模型综合能力排行榜 |
| Open LLM Leaderboard | https://huggingface.co/open-llm-leaderboard | HuggingFace 开源模型排行榜 |
| MTEB Leaderboard | https://huggingface.co/spaces/mteb/leaderboard | 嵌入模型排行榜 |
| SuperGLUE | https://super.gluebenchmark.com/ | 语言理解基准 |
| C-Eval（中文） | https://cevalbenchmark.com/ | 中文大模型测评基准 |
| CMMLU（中文） | https://github.com/haonan-li/CMMLU | 中文多任务语言理解 |

### D.6.5 社区资源

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain GitHub Discussions | https://github.com/langchain-ai/langchain/discussions | 官方讨论区 |
| HuggingFace 模型库 | https://huggingface.co/models | 所有开源模型 |
| OpenRouter 模型聚合 | https://openrouter.ai/ | 多模型 API 聚合 |
| 国产模型 API 导航 | https://github.com/songquanpeng/llm-api | 国产 LLM API 汇总 |

---

> **集成包选用原则**：优先使用官方 Partner Package（如 `langchain-openai`、`langchain-anthropic`），其次选择 `langchain-community` 社区包。Partner Package 由对应厂商维护，集成度和更新速度最佳。LangChain 1.x 逐步将第三方集成从 `langchain-community` 迁移到独立的 Partner Package，创建新项目时直接使用独立包；具体包间约束见附录 C。

---

*本附录示例基于 Python 3.13+ 与 LangChain 1.x / LangGraph 1.x；模型系列、集成包与接口以各厂商官方文档为准。*
