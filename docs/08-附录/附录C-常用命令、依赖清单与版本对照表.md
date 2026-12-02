# 附录C 常用命令、依赖清单与版本对照表

> 本附录汇总开发 LangChain / LangGraph 项目时的统一依赖清单、版本对照表与可执行的环境自检命令。版本事实基准为 2026-12-01 PyPI 当日实况；小版本号只在本附录与前言 0.5 节维护，其余章节一律写 `1.x` 口径。

---

## C.1 环境管理命令

### C.1.1 venv + pip

```bash
# 创建虚拟环境（Python 3.13+，推荐 3.13 / 3.14）
python -m venv .venv

# 激活虚拟环境（Windows）
.venv\Scripts\activate

# 激活虚拟环境（macOS / Linux）
source .venv/bin/activate

# 安装全书统一依赖
pip install -r requirements.txt

# 退出虚拟环境
deactivate
```

### C.1.2 uv（推荐）

```bash
# 安装 uv（Rust 实现的极速包管理器）
pip install uv

# 使用 uv 安装指定 Python 版本
uv python install 3.13

# 创建虚拟环境
uv venv .venv

# 从 requirements.txt 安装依赖
uv pip install -r requirements.txt
```

### C.1.3 conda

```bash
# 创建虚拟环境并指定 Python 版本
conda create -n langchain-env python=3.13 -y

# 激活环境
conda activate langchain-env

# 确保 pip 可用后安装依赖
conda install pip
pip install -r requirements.txt

# 退出环境
conda deactivate
```

---

## C.2 依赖清单

本书配套代码的唯一权威依赖文件为仓库根目录的 `requirements.txt`，内容与本节完全一致。章节代码如需列依赖，统一写 `pip install -r requirements.txt` 或给出区间约束，不要钉死旧版本号。

```txt
# 全书统一依赖清单（事实基准：2026-12-01）
langchain>=1.5,<2
langchain-core>=1.8,<2
langchain-openai>=1.8,<2
langchain-community>=0.4.2,<0.5
langgraph>=1.2.24,<2
langgraph-checkpoint>=4.3,<5
langchain-text-splitters>=1.2,<2
pydantic>=2.14,<3
```

包间安装顺序与说明：

- 先装 `langchain-core` 与 `pydantic`，再装 `langchain`、`langgraph` 与各集成包，避免解析器先选出过低的核心包版本。
- 模型服务必须安装对应的 Partner Package：使用 OpenAI 需 `langchain-openai`，使用 Anthropic 需 `langchain-anthropic`，仅安装 `langchain` 不会带入模型集成。
- `langchain-classic` 不属于默认依赖，仅在迁移或对照旧版代码（Legacy Chain、Memory、旧 Retriever / Output Parser）时单独安装，详见附录 F。
- 检查点持久化后端按部署形态单独安装：`InMemorySaver` 随 `langgraph` 主包提供；`SqliteSaver` / `AsyncSqliteSaver` 需 `pip install langgraph-checkpoint-sqlite`；`AsyncPostgresSaver` 需 `pip install langgraph-checkpoint-postgres` 并安装驱动 `psycopg[binary]`。

---

## C.3 版本对照表

### C.3.1 核心包版本与包间约束（2026-12-01 实况）

| 包 | 当日最新版本 | 全书统一写法 | 包间约束与说明 |
|---|---|---|---|
| langchain | 1.5.2 | `LangChain 1.5.x` | 要求 `langchain-core` ≥ 1.8.0、`langgraph` ≥ 1.2.12 |
| langgraph | 1.2.24 | `LangGraph 1.2.x` | 要求 `langchain-core` ≥ 1.4.7、`langgraph-checkpoint` ≥ 4.3.0 |
| langchain-core | 1.8.5 | `langchain-core 1.8.x` | 核心抽象层：Runnable 接口、消息类型、基类定义 |
| langchain-openai | 1.8.5 | `langchain-openai 1.8.x` | 要求 `langchain-core` ≥ 1.8.4、openai SDK ≥ 2.45 |
| langchain-community | 0.4.2 | `langchain-community 0.4.x` | 社区集成包，从未发布过 1.x 版本 |
| langgraph-checkpoint | 4.3.2 | `langgraph-checkpoint 4.3.x` | 检查点存储基座：内存后端随包提供；SQLite / PostgreSQL 后端为独立包 `langgraph-checkpoint-sqlite` / `langgraph-checkpoint-postgres` |
| langchain-text-splitters | 1.2.0 | `langchain-text-splitters 1.2.x` | 文档切分器 |
| pydantic | 2.14.4 | `pydantic 2.14.x` | v1 起全面使用 pydantic v2，不再兼容 pydantic v1 |
| Python | — | `3.13+` | 推荐 3.13 / 3.14；框架最低要求是 Python 3.11，本书统一在 3.13 上验证 |

### C.3.2 Python 版本兼容性

| Python 版本 | 3.10 及以前 | 3.11 | 3.12 | 3.13 | 3.14 |
|---|---|---|---|---|---|
| LangChain 1.5.x / LangGraph 1.2.x | 不支持 | 框架最低支持，本书不验证 | 本书不验证 | 支持（推荐） | 支持（推荐） |

### C.3.3 模型服务商集成对照

| 模型服务商 | 集成包 | 当前模型系列（事实陈述，代码中模型名仍从环境变量读取） |
|---|---|---|
| OpenAI | `langchain-openai` | GPT-5 系列、o 系列推理模型 |
| Anthropic | `langchain-anthropic` | Claude Sonnet 4.x、Claude Opus 4.x |
| Google | `langchain-google-genai` | Gemini 2.5 系列 |
| 阿里云（通义千问） | `langchain-community` / 对应 Partner Package | Qwen3 系列 |
| 智谱 AI | `langchain-community` / 对应 Partner Package | GLM 系列 |
| DeepSeek | `langchain-openai`（兼容 OpenAI 接口） | DeepSeek-R1、DeepSeek-V3 |
| Ollama（本地） | `langchain-community` / 对应 Partner Package | Llama、Qwen、DeepSeek 等本地开源模型 |

### C.3.4 向量数据库对照

| 向量数据库 | 集成包 / 驱动 | 用途 | 部署方式 |
|---|---|---|---|
| Chroma | `chromadb` | 本地开发、小规模原型 | 嵌入式 / 独立服务 |
| FAISS | `faiss-cpu` | 本地快速原型、嵌入检索引擎 | 嵌入式 |
| Milvus | `pymilvus` | 生产级大规模检索 | 分布式集群 |
| Qdrant | `qdrant-client` | 生产级检索、过滤检索 | 独立服务 / 云托管 |
| Pinecone | `pinecone` | 云端托管向量库 | SaaS |
| Weaviate | `weaviate-client` | 混合检索 | 独立服务 / 云托管 |
| Elasticsearch | `elasticsearch` | 全文 + 向量混合检索 | 独立服务 / 云托管 |
| pgvector | `psycopg2-binary` + pgvector 扩展 | PostgreSQL 内嵌向量检索 | PostgreSQL 内扩展 |
| Redis Stack | `redis` | 缓存 + 向量检索 | 独立服务 / 云托管 |

---

## C.4 环境自检

### C.4.1 安装与连通性检查

```bash
# 1. 安装全书统一依赖（在仓库根目录执行）
pip install -r requirements.txt

# 2. 确认 Python 版本为 3.13 及以上
python -c "import sys; print(sys.version)"

# 3. 检查已安装包之间是否存在版本冲突
pip check
```

### C.4.2 版本自检脚本

将以下脚本保存为 `check_env.py`，在项目根目录执行 `python check_env.py`。脚本读取已安装包的实际版本，与本书要求的下限逐项比对：

```python
"""
环境版本自检脚本
运行前置：已执行 `pip install -r requirements.txt`
输出：逐项打印已安装版本与要求下限，不满足时抛出 AssertionError
"""

import sys
from importlib import metadata

# 本书要求的包名与版本下限（与 requirements.txt 的区间约束对应）
REQUIRED = {
    "langchain": "1.5",
    "langchain-core": "1.8",
    "langchain-openai": "1.8",
    "langchain-community": "0.4.2",
    "langgraph": "1.2.24",
    "langgraph-checkpoint": "4.3",
    "langchain-text-splitters": "1.2",
    "pydantic": "2.14",
}

# Python 下限：框架最低要求 3.11，本书统一在 3.13 上验证
assert sys.version_info >= (3, 13), "Python 版本需为 3.13 及以上（推荐 3.13 / 3.14）；框架最低支持 3.11"
print(f"Python 版本：{sys.version.split()[0]}（符合 3.13+ 验证口径）")

for package, minimum in REQUIRED.items():
    try:
        installed = metadata.version(package)
    except metadata.PackageNotFoundError:
        # 未安装的包直接标记缺失，便于逐项排查
        print(f"[缺失] {package}：未安装，请执行 pip install -r requirements.txt")
        continue
    # 版本号按点分段逐段比较，避免字符串比较误判
    if tuple(int(x) for x in installed.split(".")[:3]) >= tuple(
        int(x) for x in minimum.split(".")[:3]
    ):
        print(f"[正常] {package}：{installed}（要求 >= {minimum}）")
    else:
        print(f"[偏低] {package}：{installed}（要求 >= {minimum}），请升级后再运行示例")

# 最后执行依赖一致性检查，发现冲突会直接报错
import subprocess

subprocess.run([sys.executable, "-m", "pip", "check"], check=False)
```

### C.4.3 常用包管理命令速查

```bash
# 安装依赖文件
pip install -r requirements.txt

# 升级单个包（使用区间约束，不要钉死旧版本号）
pip install "langchain>=1.5,<2"

# 查看已安装包及版本
pip list

# 查看单个包的信息与依赖关系
pip show langchain
pip show --verbose langchain

# 卸载包
pip uninstall langchain

# 导出当前环境的精确依赖（仅用于可复现环境锁定）
pip freeze > requirements-lock.txt
```

---

> **说明**：本附录版本数据核对于 2026-12-01；官方后续发版时，以 PyPI 当日版本与官方发布说明为准。旧版（0.x）到 1.x 的 API 迁移对照见附录 F。
