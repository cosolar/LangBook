# 附录H 推荐学习资源、社区与官方文档指引

> 本附录系统整理学习 LangChain、LangGraph、大模型应用开发的最佳学习资源，涵盖官方文档、图书、在线课程、视频教程、社区论坛、博客和工具等类别。

---

## H.1 官方文档（第一手权威资料）

### H.1.1 核心框架文档

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain Python 文档 | https://python.langchain.com/ | LangChain 官方文档，教程、API 参考、集成指南 |
| LangGraph 文档 | https://langchain-ai.github.io/langgraph/ | LangGraph 架构、API、高阶教程 |
| LangChain API 参考 | https://api.python.langchain.com/ | 自动生成的完整 API 文档 |
| LangChain 官方 Cookbook | https://github.com/langchain-ai/langchain/tree/master/cookbook | 官方食谱，包含大量实用示例 |
| LangChain Hub（提示词中心） | https://smith.langchain.com/hub | 社区共享的提示词模板仓库 |
| LangSmith 文档 | https://docs.smith.langchain.com/ | 可观测性平台 LangSmith 文档 |
| LangServe 文档 | https://python.langchain.com/docs/langserve/ | 部署框架 LangServe 文档 |

### H.1.2 模型提供商文档

| 资源 | 链接 | 说明 |
|------|------|------|
| OpenAI API 参考 | https://platform.openai.com/docs/api-reference | OpenAI 所有 API 的详细文档 |
| Anthropic Claude 文档 | https://docs.anthropic.com/ | Claude API、提示词工程指南 |
| Google Gemini 文档 | https://ai.google.dev/gemini-api/docs | Gemini API 文档、多模态指南 |
| 阿里云百炼大模型平台 | https://help.aliyun.com/zh/model-studio/ | 通义千问API、模型广场 |
| 智谱AI 开放平台 | https://open.bigmodel.cn/dev/api | GLM 系列 API 文档 |
| DeepSeek 开发文档 | https://platform.deepseek.com/api-docs | DeepSeek API |

---

## H.2 图书与书籍

### H.2.1 中文图书

国内出版社近年陆续推出 LangChain、RAG、Agent 方向的实战图书。选型时优先核对其示例使用的框架版本与本书 1.x 口径是否一致：若书中示例仍以旧版 Chain、旧 Memory 类为主，只能作为概念对照参考，不宜直接照抄代码。

| 书名 | 说明 |
|------|------|
| 《LangChain 与 LangGraph：原理、架构与高阶实践》 | 你正在读的本书 |

### H.2.2 英文图书

| 书名 | 作者 | 说明 |
|------|------|------|
| LangChain in Action | Anthony Ng | Manning 出品，LangChain 实战指南 |
| LLM Engineer's Handbook | Paul Iusztin | 生产级 LLM 应用构建指南 |
| Designing Machine Learning Systems | Chip Huyen | ML 系统设计经典，含 LLM 部署 |
| Hands-On Large Language Models | Jay Alammar | 深入理解 LLM 的图解式教程 |
| Deep Learning（花书） | Goodfellow et al. | 深度学习经典教材（基础理论） |

---

## H.3 在线课程

### H.3.1 免费课程

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain 官方入门教程 | https://python.langchain.com/docs/tutorials/ | 官方提供的系列教程 |
| DeepLearning.AI LangChain 课程 | https://www.deeplearning.ai/short-courses/ | 吴恩达团队的多门LangChain短课 |
| HuggingFace NLP 课程 | https://huggingface.co/learn/nlp-course | 免费 NLP 课程 |
| Fast.ai 实战深度学习 | https://course.fast.ai/ | 实战派深度学习课程 |
| 李宏毅机器学习 | https://speech.ee.ntu.edu.tw/~hylee/ml/ | 台大中文机器学习课程，学期页面以官网最新为准 |
| 动手学深度学习（李沐） | https://d2l.ai/ | 在线互动版深度学习教材 |
| Microsoft AI 入门课程 | https://github.com/microsoft/ai-for-beginners | 微软出品的AI入门课程 |

### H.3.2 付费课程（高价值推荐）

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain for LLM Application Development | https://www.deeplearning.ai/short-courses/langchain-for-llm-application-development/ | DeepLearning.AI 入门课 |
| LangGraph 官方教程系列 | https://langchain-ai.github.io/langgraph/tutorials/ | LangGraph 官方免费教程 |
| 吴恩达 AI Agentic 系列 | https://www.deeplearning.ai/short-courses/ai-agents-in-langgraph/ | Agent 与 LangGraph 专题 |
| Full-Stack LLM Bootcamp | https://fullstackdeeplearning.com/llm-bootcamp/ | 全栈 LLM 应用开发训练营 |
| LLM 应用开发实战（极客时间） | https://time.geekbang.org/ | 搜索"LangChain 大模型应用开发" |
| 大模型应用开发实战（慕课网） | https://www.imooc.com/ | 搜索"LangChain"相关实战课程 |

---

## H.4 视频教程与频道

### H.4.1 中文频道

| 资源 | 链接 | 说明 |
|------|------|------|
| B站 LangChain 教程合集 | https://search.bilibili.com/all?keyword=LangChain | B站搜索，海量中文教程 |
| 同济子豪兄（B站） | https://space.bilibili.com/1900783 | 深入浅出的 AI 教程 |
| 自由哥（B站） | https://space.bilibili.com/34786449 | LangChain/LangGraph实战教程 |
| 老刘说NLP（B站/公众号） | - | NLP与RAG实战分析 |
| Andrej Karpathy 教程（中文字幕） | https://www.bilibili.com/video/BV1HP4y1g7xN | Karpathy《让我们构建一个GPT》|

### H.4.2 英文频道

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain 官方 YouTube | https://www.youtube.com/@LangChain | LangChain 官方频道，教程与更新 |
| Sam Witteveen | https://www.youtube.com/@samwitteveenai | 深度 LangChain/LangGraph 教程 |
| AI Anytime | https://www.youtube.com/@ai-anytime | 构建多智能体系统教程 |
| Greg Kamradt | https://www.youtube.com/@gregkamradt | AI 应用开发教程 |
| DataIndependent | https://www.youtube.com/@DataIndependent | LangChain/LangGraph 实战 |

---

## H.5 社区与论坛

### H.5.1 官方社区

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain Discord | https://discord.com/invite/langchain | 官方 Discord 社区（英文） |
| LangChain GitHub Discussions | https://github.com/langchain-ai/langchain/discussions | GitHub 讨论区 |
| LangChain 中文社区 | https://github.com/langchain-ai/langchain/discussions | 找中文话题标签 |
| LangChain Twitter/X | https://x.com/LangChainAI | 官方账号，关注版本更新 |

### H.5.2 中文社区

| 资源 | 链接 | 说明 |
|------|------|------|
| 知乎 LangChain 话题 | https://www.zhihu.com/topic/LangChain | 知乎技术讨论 |
| 掘金 AI 应用开发 | https://juejin.cn/tag/大模型 | 掘金技术社区 |
| CSDN LangChain 专栏 | https://www.csdn.net/ | 海量中文技术博客 |
| 飞书文档协作（社区） | - | 搜索"LangChain中文文档" |
| 微信技术公众号 | - | 关注"机器之心""量子位""AI前线" |

### H.5.3 国际社区

| 资源 | 链接 | 说明 |
|------|------|------|
| Stack Overflow (LangChain) | https://stackoverflow.com/questions/tagged/langchain | 技术问答 |
| Reddit r/LangChain | https://www.reddit.com/r/LangChain/ | Reddit 讨论版 |
| Reddit r/LocalLLaMA | https://www.reddit.com/r/LocalLLaMA/ | 本地模型社区 |
| HuggingFace 社区 | https://huggingface.co/ | 模型共享与讨论 |

---

## H.6 博客与技术文章

### H.6.1 官方博客

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain 博客 | https://blog.langchain.dev/ | 官方技术博客，新特性发布 |
| OpenAI 博客 | https://openai.com/blog/ | 模型更新与技术洞察 |
| Anthropic 博客 | https://www.anthropic.com/blog | Claude 更新与研究 |
| Google AI 博客 | https://ai.googleblog.com/ | 前沿AI研究 |

### H.6.2 技术博客

| 资源 | 链接 | 说明 |
|------|------|------|
| Lil'Log (Lilian Weng) | https://lilianweng.github.io/ | OpenAI 研究员的深度博客 |
| Jay Alammar 博客 | https://jalammar.github.io/ | 图解 Transformer、LLM |
| Simon Willison 博客 | https://simonwillison.net/ | LLM 应用实践 |
| Eugène Yan (eugeneyan.com) | https://eugeneyan.com/ | ML 工程实践 |
| 李沐的论文精读 | https://space.bilibili.com/1567748478 | 论文精读系列 |
| 赛尔实验室 | https://www.scikn.com/ | 中文 NLP 技术博客 |

---

## H.7 工具与平台

### H.7.1 开发工具

| 工具 | 链接 | 说明 |
|------|------|------|
| LangSmith | https://smith.langchain.com/ | 调试、测试、监控 LLM 应用 |
| LangGraph Studio | https://github.com/langchain-ai/langgraph-studio | LangGraph 可视化桌面应用 |
| LangFuse | https://langfuse.com/ | 开源 LLM 可观测性平台 |
| Phoenix (Arize) | https://phoenix.arize.com/ | 开源 AI 可观测性 |
| MLflow | https://mlflow.org/ | 开源 ML 生命周期管理 |
| Weights & Biases | https://wandb.ai/ | 实验追踪与管理 |
| Gradio | https://www.gradio.app/ | 快速构建 ML 演示界面 |
| Streamlit | https://streamlit.io/ | Python 数据应用框架 |
| Open WebUI | https://github.com/open-webui/open-webui | 开源自托管 LLM Web 界面 |

### H.7.2 平台服务

| 平台 | 链接 | 说明 |
|------|------|------|
| HuggingFace | https://huggingface.co/ | 模型托管、空间、数据集 |
| Replicate | https://replicate.com/ | 云端模型 API |
| Together AI | https://www.together.ai/ | 高性能开源模型 API |
| Fireworks AI | https://fireworks.ai/ | 快速模型推理 API |
| Groq | https://groq.com/ | 超低延迟推理 |
| OpenRouter | https://openrouter.ai/ | 多模型 API 聚合路由 |
| 百度智能云千帆 | https://cloud.baidu.com/product/wenxinworkshop | 国内模型 API |
| 阿里云百炼 | https://bailian.aliyun.com/ | 国内模型 API |
| 火山引擎方舟 | https://www.volcengine.com/product/yunyang | 国内模型平台 |

---

## H.8 开源项目参考

| 项目 | 链接 | 说明 |
|------|------|------|
| LangChain | https://github.com/langchain-ai/langchain | 核心框架 |
| LangGraph | https://github.com/langchain-ai/langgraph | 工作流引擎 |
| LangServe | https://github.com/langchain-ai/langserve | 部署框架 |
| LlamaIndex | https://github.com/run-llama/llama_index | 数据框架（对标LangChain） |
| AutoGPT | https://github.com/Significant-Gravitas/AutoGPT | 自主 Agent 先驱 |
| CrewAI | https://github.com/crewAIInc/crewAI | 多智能体编排框架 |
| ChatDev | https://github.com/OpenBMB/ChatDev | 多智能体软件开发 |
| Dify | https://github.com/langgenius/dify | 开源 LLM 应用开发平台 |
| FastGPT | https://github.com/labring/FastGPT | 基于 LLM 的知识库问答系统 |
| Quivr | https://github.com/QuivrHQ/quivr | 开源的 RAG 知识库 |
| RAGFlow | https://github.com/infiniflow/ragflow | 企业级 RAG 引擎 |

---

## H.9 邮件订阅与 RSS

| 资源 | 链接 | 说明 |
|------|------|------|
| The Rundown AI | https://www.therundown.ai/ | 每日 AI 新闻摘要 |
| The Batch (DeepLearning.AI) | https://www.deeplearning.ai/the-batch/ | 吴恩达团队 AI 周报 |
| LLM Weekly | https://llmweekly.com/ | LLM 领域周报 |
| Import AI (Jack Clark) | https://importai.substack.com/ | AI 行业深度分析 |
| ChinaAI Weekly | - | 中文 AI 周报，微信订阅 |
| 机器之心（微信公众号） | https://mp.weixin.qq.com/s?__biz=MzA3MzI4MjgzMw== | 每日 AI 资讯 |
| 量子位（微信公众号） | https://mp.weixin.qq.com/s?__biz=MzIzNjc1NzUzMw== | AI 行业快讯 |

---

> **温馨提示**：技术发展日新月异，建议读者优先阅读**官方文档**获取最权威的信息。社区资源可用于交流实战经验和解决具体问题，但需要注意信息时效性——过老的教程可能使用了已废弃的 API。建议以本书 LangChain 1.x / LangGraph 1.x 口径为基准，优先选择近一两年内更新、示例未使用已弃用 API 的资源。

---

*本附录所列链接如有变化，请以搜索引擎查找对应资源的最新地址；框架版本口径见附录 C。*
