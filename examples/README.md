# LangBook 示例代码

这套示例与正文逐章对应，每个文件都是**独立可运行**的完整程序：从"第一次调用模型"到"带检查点的 Agent 工作流"，再到"能起 HTTP 服务的 RAG"。

不写片段、不写省略号。你看到的每一段代码都能直接 `python 文件路径` 跑起来。

## 快速开始

```bash
# 1. 装依赖（Python 3.13+，最低 3.11）
pip install -r examples/requirements.txt

# 2. 配密钥：复制模板，填三行
cp examples/.env.example examples/.env
#   OPENAI_API_KEY=...
#   OPENAI_BASE_URL=...        # 用官方 OpenAI 就留空
#   OPENAI_MODEL=...

# 3. 跑第一个
python examples/01_basics/01_hello_chat.py
```

所有示例都通过 **OpenAI 兼容协议**调用模型，换厂商只改 `.env`，代码一行不动：OpenAI、DeepSeek、通义千问、Moonshot、本地 vLLM 都可以，模板里有各家的 `BASE_URL` 写法。

### 没有 API Key 也能跑

想先看检索链路，把它设成离线：

```bash
LANGBOOK_OFFLINE=1 python examples/02_core/02_rag_pipeline.py
```

离线时 embedding 换成 `common/embeddings.py` 里的本地哈希向量（字符 n-gram + 哈希 + 归一化）。它不是语义模型，只保证 RAG 的数据流完整走通；对话、Agent 这类必须调模型的示例仍然需要密钥。

## 目录结构

```
examples/
├─ common/                  # 公共模块：配置、模型工厂、离线向量、打印工具
├─ 01_basics/               # 第一次调用：消息、模板、结构化输出、流式
├─ 02_core/                 # 核心组件：文档、RAG、记忆、LCEL、工具、回调
├─ 03_agents/               # 智能体：ReAct、多智能体协作
├─ 04_langgraph/            # 状态图：节点边、条件路由、reducer、检查点、人工介入、map-reduce、Agent 循环
├─ 05_advanced/             # 高阶：评估、成本、护栏
├─ 06_projects/             # 端到端项目：RAG 助手、智能客服
├─ 07_engineering/          # 工程化：FastAPI 服务、Dockerfile
├─ data/                    # 示例语料（员工手册、产品 FAQ），RAG 直接用
├─ run_all.py               # 静态自检：不联网、不要密钥
├─ requirements.txt
└─ .env.example
```

## 章节对照

| 示例 | 对应章节 | 你会看到 |
|---|---|---|
| `01_basics/01_hello_chat.py` | 第 05 章 Model I/O | 消息角色、多轮上下文怎么拼 |
| `01_basics/02_prompt_template.py` | 第 06 章 提示词工程 | 模板变量、历史占位符、partial |
| `01_basics/03_structured_output.py` | 第 10 章 结构化提取 | Pydantic schema → 可校验对象 |
| `01_basics/04_streaming.py` | 第 05 章 流式 | 首字延迟、`batch` 并发 |
| `02_core/01_documents_splitter.py` | 第 07 章 Document 体系 | 切分参数对块数的影响 |
| `02_core/02_rag_pipeline.py` | 第 09、15 章 | 切分→向量→检索→带引用回答 |
| `02_core/03_memory.py` | 第 11 章 Memory | 历史裁剪与"模型突然健忘" |
| `02_core/04_lcel_composition.py` | 第 12 章 LCEL | 并行、注入、分支、后处理 |
| `02_core/05_tools.py` | 第 13、17 章 | tool_calls 协议全流程 |
| `02_core/06_callbacks.py` | 第 14、31 章 | 不改业务代码统计 token/耗时 |
| `03_agents/01_react_agent.py` | 第 16、17 章 | 模型自主选工具、多步执行 |
| `03_agents/02_multi_agent.py` | 第 18、44 章 | 主管分派 → 专家执行 → 汇总 |
| `04_langgraph/01_basic_graph.py` | 第 20、21 章 | StateGraph 最小闭环 |
| `04_langgraph/02_conditional_routing.py` | 第 22 章 | 条件边做意图分流 |
| `04_langgraph/03_state_reducers.py` | 第 21、22 章 | 并行扇出与 reducer 合并 |
| `04_langgraph/04_checkpointing.py` | 第 23 章 | 多轮记忆、快照、时间旅行 |
| `04_langgraph/05_human_in_the_loop.py` | 第 23 章 | interrupt 暂停、Command 恢复 |
| `04_langgraph/06_map_reduce.py` | 第 22、24 章 | Send 动态扇出 + 汇总 |
| `04_langgraph/07_agent_workflow.py` | 第 23、24 章 | 手搓 model→tools→model 循环 |
| `05_advanced/01_evaluation.py` | 第 19、29 章 | LLM 裁判打分与小样本回归 |
| `05_advanced/02_cost_tracking.py` | 第 31 章 | 上下文长度如何放大成本 |
| `05_advanced/03_guardrails.py` | 第 30 章 | 注入拦截、PII 脱敏、输出校验 |
| `06_projects/01_rag_service.py` | 第 15、41 章 | 可追溯来源的知识库问答 |
| `06_projects/02_customer_service_graph.py` | 第 42、47 章 | 意图分流 + 订单 + 审批 + 转人工 |
| `07_engineering/app.py` | 第 50、53 章 | 健康检查、对话、RAG、SSE 流式 |
| `07_engineering/Dockerfile` | 第 53 章 | 分层构建、单进程启动 |

## 公共模块

示例正文里不重复写超时、重试、密钥读取，这些都在 `common/`：

| 文件 | 作用 |
|---|---|
| `common/config.py` | 读 `.env` 与环境变量，缺密钥时给可执行提示，而不是抛 pydantic 报错 |
| `common/llm.py` | `get_chat_model()` 统一 60s 超时 + 2 次重试；`get_embeddings()` 自动在真实 embedding 与离线哈希向量间切换 |
| `common/embeddings.py` | 无网络的确定性向量，只为把流程跑通 |
| `common/utils.py` | 统一的打印、计时、截断，输出像实验记录而不是 repr 洪水 |

## 自检

不改代码、不联网、不消耗 token，就能确认这套示例没坏：

```bash
python examples/run_all.py          # 语法、__main__ 守卫、依赖声明、硬编码密钥
python examples/run_all.py --list   # 只列清单
```

检查四项：能否编译、脚本是否有 `__main__` 守卫（防止 `import` 时发起真实请求）、import 是否都在声明依赖内、有没有人把 `sk-...` 写进代码。

## 起一个服务

```bash
# 本地（--app-dir 让 `app:app` 能解析到 07_engineering/app.py）
uvicorn app:app --app-dir examples/07_engineering --reload --port 8000

# 容器
docker build -f examples/07_engineering/Dockerfile -t langbook-examples .
docker run --rm -p 8000:8000 --env-file examples/.env langbook-examples

curl -s localhost:8000/health
curl -s -X POST localhost:8000/rag -H 'Content-Type: application/json' \
  -d '{"question":"发票怎么开？","k":3}'
```

## 常见问题

**报 `未找到 OPENAI_API_KEY`**：没建 `examples/.env`，或建在了仓库根目录。示例只读 `examples/.env` 和真实环境变量。

**报 404 / `model not found`**：`OPENAI_MODEL` 是厂商那边的模型名，不是 `gpt-4o-mini` 这种默认值照抄。以厂商控制台为准。

**embedding 接口不支持**：不少兼容层只有 chat 没有 embeddings。设 `LANGBOOK_OFFLINE=1` 走本地向量，检索示例照样能跑。

**流式没反应**：部分厂商的兼容层不支持 `stream=True`，退回 `invoke` 即可，逻辑一致。

**超时**：默认 60s，长文档场景在 `common/llm.py` 里调；重试 2 次，别调到 5 次以上，会把限流放大成雪崩。

**跑一次要花多少钱**：单次问答通常在 0.001–0.01 元量级，取决于模型与上下文长度，用 `02_core/06_callbacks.py` 实测你自己的单价。

## 约定

- 每个脚本都有 `main()` 和 `__main__` 守卫，`import` 不产生副作用、不发请求
- 密钥只从环境变量读，代码里不出现明文；`.env` 已在 `.gitignore` 中
- 注释用中文，讲"为什么这么写"，不复述 API 文档
- 版本口径与全书一致：LangChain 1.5.2 / LangGraph 1.2.24 / Python 3.13+（最低 3.11）
- 示例只依赖 `requirements.txt` 里列出的包，不偷偷 import `langchain-classic`

示例与正文如有出入，以正文为准，并欢迎提 Issue —— 示例跑不通比文字写错更劝退人。
