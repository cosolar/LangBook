# 附录J 完整开源项目源码地址与使用说明

> 本附录提供与本书相关的配套代码仓库、开源项目参考以及使用说明。配套代码按章组织，依赖与版本口径统一见附录 C。

---

## J.1 本书配套代码仓库

### J.1.1 主仓库

| 项目 | 说明 |
|------|------|
| **仓库地址** | 出版后随附，以出版社配套资源与本书说明为准 |
| **目录结构** | 每章对应一个独立目录，如 `ch05-model-io/`、`ch09-rag/` |
| **运行要求** | Python 3.13+，LangChain 1.x，LangGraph 1.x |
| **使用说明** | 每个章节目录包含独立的 `requirements.txt` 引用与 `README.md` |

### J.1.2 章节代码示例

| 章节 | 代码目录 | 主要内容 |
|------|----------|----------|
| 第 03 章 | `ch03-setup/` | 环境配置脚本、Hello World 示例 |
| 第 05 章 | `ch05-model-io/` | Model I/O 完整示例集 |
| 第 06 章 | `ch06-prompt-engineering/` | 提示词工程示例 |
| 第 07 章 | `ch07-document/` | 文档加载与处理示例 |
| 第 08 章 | `ch08-embeddings/` | 向量嵌入与检索示例 |
| 第 09 章 | `ch09-rag/` | RAG 管道完整实现 |
| 第 10 章 | `ch10-extraction/` | 结构化信息提取示例 |
| 第 11 章 | `ch11-memory/` | 记忆与状态管理示例（checkpointer、thread_id、Store） |
| 第 12 章 | `ch12-chains/` | 链式编排与 LCEL 示例 |
| 第 13 章 | `ch13-tools/` | 工具集成与开发示例 |
| 第 14 章 | `ch14-callbacks/` | Callbacks 与可观测性示例 |
| 第 15 章 | `ch15-rag-app/` | 完整 RAG 实战应用 |
| 第 16–19 章 | `ch16-19-agents/` | 智能体系列示例 |
| 第 20–26 章 | `ch20-26-langgraph/` | LangGraph 系列示例 |
| 第 27–33 章 | `ch27-33-advanced/` | 高阶技术示例 |
| 第 34 章 | `ch34-source-analysis/` | 源码解析示例 |
| 第 35 章 | `ch35-architecture/` | 架构设计模式示例 |
| 第 36 章 | `ch36-finetuning/` | 微调示例 |
| 第 37 章 | `ch37-data-engineering/` | 数据工程示例 |
| 第 38–40 章 | `ch38-40-deep/` | 深度定制、竞品对比与项目剖析示例 |
| 第 41–49 章 | `ch41-49-projects/` | 九个完整实战项目 |
| 第 50–55 章 | `ch50-55-deployment/` | 工程化部署示例 |

---

## J.2 开源项目参考

### J.2.1 LangChain 生态核心项目

| 项目 | 仓库地址 | 说明 |
|------|----------|------|
| LangChain | https://github.com/langchain-ai/langchain | 核心框架 |
| LangGraph | https://github.com/langchain-ai/langgraph | 工作流引擎 |
| LangServe | https://github.com/langchain-ai/langserve | 部署框架 |
| LangSmith SDK | https://github.com/langchain-ai/langsmith-sdk | LangSmith 客户端 |
| LangGraph Studio | https://github.com/langchain-ai/langgraph-studio | 可视化桌面应用 |
| LangChain CLI | https://github.com/langchain-ai/langchain-cli | 脚手架工具 |

### J.2.2 完整开源应用项目

**RAG 与应用平台**

| 项目 | 仓库地址 | 说明 |
|------|----------|------|
| Dify | https://github.com/langgenius/dify | 开源 LLM 应用开发平台，支持可视化编排、RAG、Agent |
| FastGPT | https://github.com/labring/FastGPT | 基于 LLM 的知识库问答系统，支持工作流编排 |
| RAGFlow | https://github.com/infiniflow/ragflow | 企业级 RAG 引擎，支持深度文档理解 |
| Quivr | https://github.com/QuivrHQ/quivr | 个人知识库助手，支持多格式文档 |
| Verba (Weaviate) | https://github.com/weaviate/Verba | Weaviate 出品的 RAG 聊天助手 |

**Agent 与多智能体**

| 项目 | 仓库地址 | 说明 |
|------|----------|------|
| CrewAI | https://github.com/crewAIInc/crewAI | 多智能体编排框架 |
| AutoGPT | https://github.com/Significant-Gravitas/AutoGPT | 自主 Agent 系统 |
| ChatDev | https://github.com/OpenBMB/ChatDev | 多智能体协作软件开发 |
| MetaGPT | https://github.com/geekan/MetaGPT | 多角色元编程框架 |
| Agno（原 Phidata） | https://github.com/agno-agi/agno | 多模态 Agent 框架 |
| SuperAgent | https://github.com/superagent-ai/superagent | 开源 Agent 构建平台 |
| OpenAI Swarm | https://github.com/openai/swarm | OpenAI 多智能体实验框架 |

**LLM 工具与平台**

| 项目 | 仓库地址 | 说明 |
|------|----------|------|
| Open WebUI | https://github.com/open-webui/open-webui | 自托管的 LLM Web 界面 |
| LangFlow | https://github.com/langflow-ai/langflow | 可视化工作流构建工具 |
| Flowise | https://github.com/FlowiseAI/Flowise | 低代码 LLM 应用构建器 |
| Anything LLM | https://github.com/Mintplex-Labs/anything-llm | 全功能 LLM 应用平台 |
| LobeChat | https://github.com/lobehub/lobe-chat | 现代化聊天界面框架 |
| N8n | https://github.com/n8n-io/n8n | 工作流自动化平台（支持 LLM） |

**模型网关与代理**

| 项目 | 仓库地址 | 说明 |
|------|----------|------|
| LiteLLM | https://github.com/BerriAI/litellm | 统一模型 API 调用 |
| One API | https://github.com/songquanpeng/one-api | 多模型 API 聚合管理 |
| LocalAI | https://github.com/mudler/LocalAI | 本地运行的开源模型 API |
| Portkey | https://github.com/Portkey-AI/gateway | AI 网关与可观测性 |
| Helix | https://github.com/helixml/helix | 企业级 AI 推理代理 |

---

## J.3 代码使用说明

### J.3.1 运行前置条件

```bash
# 1. 获取配套代码（仓库地址以本书说明为准）
# git clone <本书配套仓库地址>
# cd <仓库目录>

# 2. 创建虚拟环境（Python 3.13+）
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. 安装统一依赖（区间约束见附录 C 与 requirements.txt）
pip install -r requirements.txt

# 4. 配置环境变量
# 复制 .env.example 为 .env，填入你的 API Key

# 5. 运行示例
# cd chapters/第09章-RAG检索增强生成：从基础到高级
# python rag_basic.py
```

### J.3.2 环境变量说明

```bash
# .env 文件示例
OPENAI_API_KEY=sk-your-key-here
ANTHROPIC_API_KEY=sk-ant-your-key-here
TAVILY_API_KEY=tvly-your-key-here
LANGCHAIN_API_KEY=lsv2-your-key-here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=LangStudy
```

### J.3.3 常见问题

| 问题 | 解决方案 |
|------|----------|
| `ModuleNotFoundError` | 运行 `pip install -r requirements.txt` 确保依赖安装完整 |
| `API key not found` | 检查 `.env` 文件是否存在且密钥配置正确 |
| 依赖版本不匹配 | 按附录 C 的区间约束对齐，不要单独钉死旧小版本；运行 `pip check` 检查冲突 |
| 中文显示乱码 | 确保终端支持 UTF-8 编码 |
| Windows 换行符问题 | 按编辑器与 Git 的换行符规范统一配置 |

---

## J.4 推荐学习资源

### J.4.1 项目管理工具

| 资源 | 链接 | 说明 |
|------|------|------|
| Git 官方文档 | https://git-scm.com/doc | Git 版本控制入门 |
| GitHub 教程 | https://docs.github.com/zh/get-started | GitHub 使用指南 |
| Conventional Commits | https://www.conventionalcommits.org/ | 规范化提交信息格式 |

### J.4.2 开源项目搜索

| 资源 | 链接 | 说明 |
|------|------|------|
| GitHub Trending | https://github.com/trending?since=daily | 每日 GitHub 热门项目 |
| 开源中国 | https://www.oschina.net/ | 中文开源社区 |
| HelloGitHub | https://hellogithub.com/ | 面向初学者的 GitHub 项目推荐 |
| Papers with Code | https://paperswithcode.com/ | 论文 + 代码关联平台 |

### J.4.3 代码托管平台

| 平台 | 链接 | 说明 |
|------|------|------|
| GitHub | https://github.com/ | 全球最大代码托管平台 |
| Gitee | https://gitee.com/ | 国内代码托管平台 |
| GitLab | https://gitlab.com/ | 企业级代码托管 |
| AtomGit | https://atomgit.com/ | 国内代码托管平台 |

---

> **说明**：开源项目版本迭代较快，使用前请确认与本书 LangChain 1.x / LangGraph 1.x 口径的兼容性，并关注各项目的 Release Notes。

---

*本附录所列项目地址如有变更，请使用搜索引擎查找项目的最新地址；框架版本口径见附录 C。*
