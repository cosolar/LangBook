# 第8章 向量嵌入与检索：Embedding与VectorStore

> **章节概述**：向量嵌入（Embedding）与向量存储（VectorStore）是RAG系统的核心基础设施——如果说第7章的Document体系解决了"数据怎么进来"的问题，本章解决的就是"数据怎么找到"的问题。本章不满足于罗列API，而是从**向量空间的几何直觉**出发，深入讲解嵌入模型的原理与选型、向量数据库的内部机制与工程选型、检索策略的设计哲学与适用边界，以及混合检索与重排序的生产级实践。
>
> **前置知识**：第7章 数据与文档处理（掌握Document结构和文本切分）
>
> **学习目标**：
> - 理解向量嵌入的几何直觉与数学基础，掌握嵌入模型选型方法论
> - 熟练使用OpenAI、国产、本地三类嵌入模型
> - 深入理解向量数据库的内部机制，掌握FAISS、Chroma、Milvus的工程选型
> - 理解并实现多种检索策略：相似度、MMR、阈值、多路召回、父文档检索
> - 实现生产级混合检索（关键词+语义）与重排序管道

```mermaid
flowchart LR
    A["文本输入：用户查询或文档内容"] --> B["向量嵌入：转换为高维向量"]
    B --> C["向量存储：向量库 ANN 近似检索"]
    C --> D["检索策略：相似度 MMR 混合检索"]
    D --> E["结果返回：相关文档片段 元数据溯源"]
```

<p align="center"><b>图 08-1 向量检索全景链路</b></p>

---

## 8.1 向量嵌入基础

```mermaid
flowchart TB
    A["输入文本：自然语言语义信息"] --> B["嵌入模型：映射到高维向量空间"]
    B --> C["真实维度 1536 或 3072"]
    B --> D["三维示意：动物性 家养性 体型"]
    D --> E1["猫 0.8 0.9 0.3 动物家养小"]
    D --> E2["狗 0.8 0.8 0.5 动物家养中"]
    D --> E3["狼 0.9 0.1 0.5 动物野生中"]
    D --> E4["汽车 0.1 0.0 0.8 非动物非家养大"]
    E1 --> F["语义相似的文本在空间中距离更近"]
    E2 --> F
```

<p align="center"><b>图 08-2 向量嵌入的几何直觉</b></p>

### 8.1.1 从语义到向量：嵌入的几何直觉

向量嵌入（Vector Embedding）是将文本、图像等非结构化数据转换为高维数值向量的过程。但这个定义过于抽象——让我们建立几何直觉。

想象一个三维空间，X轴代表"动物性"，Y轴代表"家养性"，Z轴代表"体型大小"：

```
猫:  (0.8, 0.9, 0.3)    ← 动物、家养、小
狗:  (0.8, 0.8, 0.5)    ← 动物、家养、中
狼:  (0.9, 0.1, 0.5)    ← 动物、野生、中
汽车: (0.1, 0.0, 0.8)   ← 非动物、非家养、大
```

在这个空间中，"猫"和"狗"距离很近（都是家养动物），而"猫"和"汽车"距离很远。这就是嵌入的核心思想：**让语义相似的文本在向量空间中距离更近**。

真实的嵌入模型使用的是1536维甚至3072维的空间，每个维度代表一种抽象的语义特征，人类无法直接解读，但几何关系仍然成立。

```python
# 嵌入的直观理解
# "猫" → [0.2, -0.5, 0.8, ...]  (1536维向量)
# "狗" → [0.3, -0.4, 0.7, ...]  (与"猫"距离较近，因为都是动物)
# "汽车" → [-0.8, 0.1, -0.3, ...]  (与"猫"距离较远，因为语义不同)
```

**嵌入的核心价值**：将语义比较问题转化为向量距离计算问题，使计算机能够"理解"文本的语义相似度。

### 8.1.2 距离度量的数学基础

向量之间的"距离"有多种计算方式，不同的距离度量适用于不同的场景：

**余弦相似度（Cosine Similarity）**——最常用：

```
cos(A, B) = (A · B) / (|A| × |B|)

值域：[-1, 1]
  1  → 方向完全相同（最相似）
  0  → 正交（无关）
 -1  → 方向完全相反（最不相似）
```

余弦相似度只关注向量的方向，忽略向量的长度。这意味着"机器学习"和"机器学习技术"的嵌入向量虽然长度可能不同，但方向相近，余弦相似度会很高。

**欧氏距离（Euclidean Distance / L2）**：

```
d(A, B) = √(Σ(Ai - Bi)²)

值域：[0, +∞)
  0  → 完全相同
  越大 → 越不相似
```

**内积（Inner Product / Dot Product）**：

```
IP(A, B) = A · B = Σ(Ai × Bi)

当向量归一化后（|A|=|B|=1），内积 = 余弦相似度
```

**距离度量的选择指南**：

| 度量方式 | 特点 | 适用场景 |
|----------|------|----------|
| 余弦相似度 | 忽略向量长度，只看方向 | 文本语义相似度（推荐） |
| 欧氏距离 | 同时考虑方向和长度 | 需要考虑向量绝对大小 |
| 内积 | 计算最快 | 向量已归一化的场景 |

**重要提示**：大多数嵌入模型输出的向量已经归一化（长度为1），此时余弦相似度和内积等价。FAISS默认使用L2距离，Chroma默认使用余弦相似度，使用时需注意。

### 8.1.3 嵌入模型的核心指标

| 指标 | 说明 | 重要性 |
|------|------|--------|
| 维度 | 输出向量的维度 | 影响存储和计算成本 |
| 最大输入长度 | 单次嵌入的最大Token数 | 影响可处理的文本长度 |
| 多语言支持 | 是否支持中文等非英语 | 中文场景必须 |
| 性能（延迟） | 单次嵌入的响应时间 | 影响用户体验 |
| MTEB排名 | 嵌入模型基准测试排名 | 评估模型质量 |
| 成本 | 每千Token的价格 | 影响运营成本 |

### 8.1.4 嵌入模型的使用方式

LangChain的嵌入模型提供三个核心方法：

```python
import os
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL"))

# 1. embed_query：嵌入单条查询文本
query_vector = embeddings.embed_query("什么是机器学习？")
print(f"查询向量维度: {len(query_vector)}")  # 1536

# 2. embed_documents：嵌入多条文档文本
doc_vectors = embeddings.embed_documents([
    "机器学习是人工智能的一个分支。",
    "深度学习是机器学习的子集。",
    "今天天气很好。",
])
print(f"文档向量数: {len(doc_vectors)}")

# 3. 异步嵌入
import asyncio
async def async_embed():
    result = await embeddings.aembed_query("什么是深度学习？")
    print(f"异步嵌入维度: {len(result)}")

asyncio.run(async_embed())
```

**embed_query vs embed_documents的设计哲学**：

为什么区分query和document？某些嵌入模型（如BGE系列）在训练时对查询和文档使用了不同的前缀指令：

```
查询: "Represent this sentence for searching relevant passages: 什么是机器学习？"
文档: "Represent this document: 机器学习是人工智能的一个分支..."
```

这种设计让模型在嵌入查询时关注"检索意图"，在嵌入文档时关注"语义内容"，从而提升检索精度。如果你使用的模型不需要区分（如OpenAI的模型），两者输出相同。

---

## 8.2 嵌入模型详解

```mermaid
flowchart TB
    subgraph CLOUD["云端 API 模型"]
        C1["OpenAIEmbeddings 轻量档 1536 维"]
        C2["OpenAIEmbeddings 高质量档 3072 维"]
        C3["开箱即用 效果稳定 需联网付费"]
    end
    subgraph CN["国产 API 模型"]
        N1["DashScopeEmbeddings text-embedding-v3"]
        N2["ZhipuAIEmbeddings embedding-3"]
        N3["中文效果好 合规 需联网"]
    end
    subgraph LOCAL["本地部署模型"]
        L1["HuggingFaceEmbeddings bge-large-zh-v1.5"]
        L2["BAAI bge-m3 多语言"]
        L3["OllamaEmbeddings nomic-embed-text"]
        L4["隐私安全 无网络依赖 需部署"]
    end
```

<p align="center"><b>图 08-3 嵌入模型三类选型对比</b></p>

### 8.2.1 OpenAI嵌入模型

OpenAI提供两种嵌入模型，是英文和通用场景的首选。

```python
import os
from langchain_openai import OpenAIEmbeddings

# 轻量档嵌入模型：性价比之选
small_embeddings = OpenAIEmbeddings(
    model=os.getenv("OPENAI_EMBEDDING_MODEL"),
    dimensions=1536,
)

# 高质量档嵌入模型：效果优先
large_embeddings = OpenAIEmbeddings(
    model=os.getenv("OPENAI_EMBEDDING_MODEL"),
    dimensions=3072,
)

# 降维使用（减少存储成本，轻微降低质量）
compressed_embeddings = OpenAIEmbeddings(
    model=os.getenv("OPENAI_EMBEDDING_MODEL"),
    dimensions=512,
)
```

**降维的原理与权衡**：

OpenAI的嵌入模型支持通过`dimensions`参数降低输出维度。这并非简单的截断，而是通过**Matryoshka Representation Learning**技术训练的——模型在学习时就考虑了不同维度的子集，因此低维向量仍然保留了大部分语义信息。

```
1536维 → 精度最高，存储成本最大
 512维 → 精度轻微下降，存储成本降低66%
 256维 → 精度明显下降，存储成本降低83%
```

**选择建议**：大多数场景采用模型默认维度即可；当文档量极大（百万级以上）且存储成本敏感时，可考虑降维使用。

**OpenAI嵌入模型对比**：

| 模型档位 | 维度 | 最大输入 | 性能定位 | 成本定位 |
|------|------|----------|------------|------|
| 轻量档 API 嵌入模型 | 1536(可调) | 8191 Token | 中等 | 低 |
| 高质量档 API 嵌入模型 | 3072(可调) | 8191 Token | 高 | 中 |

### 8.2.2 国产嵌入模型

**通义千问嵌入**

```python
import os
from langchain_community.embeddings import DashScopeEmbeddings

embeddings = DashScopeEmbeddings(
    model="text-embedding-v3",
    dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY"),
)

query_vector = embeddings.embed_query("什么是大语言模型？")
print(f"向量维度: {len(query_vector)}")
```

**智谱AI嵌入**

```python
import os
from langchain_community.embeddings import ZhipuAIEmbeddings

embeddings = ZhipuAIEmbeddings(
    model="embedding-3",
    api_key=os.environ.get("ZHIPUAI_API_KEY"),
)

query_vector = embeddings.embed_query("什么是向量数据库？")
```

### 8.2.3 本地嵌入模型：HuggingFace与Ollama

**HuggingFace本地嵌入**

```bash
pip install sentence-transformers
```

```python
from langchain_huggingface import HuggingFaceEmbeddings

# 使用BGE中文嵌入模型（推荐中文场景）
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-zh-v1.5",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True},
)

query_vector = embeddings.embed_query("什么是深度学习？")
print(f"向量维度: {len(query_vector)}")
```

**常用开源嵌入模型**：

| 模型 | 维度 | 语言 | MTEB排名 | 说明 |
|------|------|------|----------|------|
| BAAI/bge-large-zh-v1.5 | 1024 | 中文 | 高 | 中文场景首选 |
| BAAI/bge-m3 | 1024 | 多语言 | 高 | 多语言通用 |
| sentence-transformers/all-MiniLM-L6-v2 | 384 | 英文 | 中 | 轻量快速 |
| BAAI/bge-small-zh-v1.5 | 512 | 中文 | 中 | 轻量中文模型 |

**Ollama嵌入**

```python
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434",
)

query_vector = embeddings.embed_query("什么是LangChain？")
```

### 8.2.4 嵌入模型选型决策树

```
你的数据是什么语言？
  ├── 中文 → BAAI/bge-large-zh-v1.5（本地免费）或 通义千问嵌入（API）
  ├── 英文 → 当前一代 API 嵌入模型 或 all-MiniLM-L6-v2（本地）
  └── 多语言 → BAAI/bge-m3（本地）或 当前一代 API 嵌入模型

是否有隐私/离线要求？
  ├── 是 → HuggingFace本地模型
  └── 否 → API模型（更方便）

数据量级？
  ├── <10万 → 任意模型
  ├── 10-100万 → 考虑降维或更高效的模型
  └── >100万 → 必须考虑存储和检索效率，降维+高效索引
```

---

## 8.3 向量数据库详解

```mermaid
flowchart TB
    Q{"数据量级与基础设施"} -->|"小于 10 万 开发阶段"| A["FAISS：极快轻量 不支持持久化"]
    Q -->|"10-100 万 中小规模"| B["Chroma：简单易用 支持持久化 性能一般"]
    Q -->|"大于 100 万 生产环境"| C["Milvus 与 Qdrant：高性能可扩展 部署复杂"]
    Q -->|"已有 PostgreSQL"| D["PGVector：复用 PG 性能有限"]
```

<p align="center"><b>图 08-4 向量数据库规模选型决策</b></p>

向量数据库（Vector Store）是专门存储和检索向量嵌入的数据库，支持高效的近似最近邻（ANN）搜索。

### 8.3.1 为什么需要专用向量数据库

传统数据库（如MySQL、PostgreSQL）也能存储向量，但检索效率极差——它们需要逐一计算查询向量与每个存储向量的距离，时间复杂度为O(n)。

向量数据库通过**近似最近邻（ANN）**算法，将检索复杂度降低到O(log n)甚至O(1)，代价是可能遗漏极少数真正最近邻（但实践证明这对检索质量的影响微乎其微）。不同索引类型在召回率、延迟与内存之间的取舍如图 08-5 所示。

```mermaid
flowchart TB
    A["索引选型"] --> B["暴力精确搜索"]
    A --> C["HNSW 图索引"]
    A --> D["IVF 倒排聚类"]
    B --> B1["召回率最高 / 延迟高"]
    C --> C1["召回率高 / 延迟低 / 内存占用大"]
    D --> D1["召回率中等 / 内存可控"]
```

<p align="center"><b>图 08-5 索引类型与召回率、延迟的取舍</b></p>
<p align="center">暴力搜索召回完整但随数据量线性变慢；HNSW 以内存换取低延迟与高召回；IVF 用聚类倒排在内存与速度之间折中，选型需结合数据规模与延迟预算。</p>

```
精确搜索（Brute Force）：逐一比较 → O(n) → 100万文档需100万次计算
ANN搜索（HNSW/IVF等）：索引加速 → O(log n) → 100万文档只需约20次计算

精度损失：< 5%（在top-10结果中，通常8-10个是正确的）
```

**ANN索引的核心算法**：

| 算法 | 原理 | 特点 | 代表实现 |
|------|------|------|----------|
| HNSW | 多层跳表图，从上层粗搜到下层精搜 | 查询快、内存占用大 | FAISS(HNSW)、Qdrant |
| IVF | 将向量空间划分为多个聚类，只搜索最近的几个聚类 | 可控精度、支持大规模 | FAISS(IVF)、Milvus |
| PQ | 将向量压缩为短编码，用编码近似计算距离 | 内存极省、精度有损 | FAISS(PQ)、Milvus |

### 8.3.2 向量数据库选型对比

| 数据库 | 类型 | 优点 | 缺点 | 适用场景 |
|--------|------|------|------|----------|
| FAISS | 内存库 | 极快、轻量 | 不支持持久化、分布式 | 开发测试、小规模数据 |
| Chroma | 嵌入式 | 简单易用、支持持久化 | 性能一般 | 原型开发、中小规模 |
| Milvus | 分布式 | 高性能、可扩展 | 部署复杂 | 大规模生产环境 |
| Qdrant | 分布式 | 高性能、过滤能力强 | 需要部署 | 生产环境 |
| Pinecone | 云服务 | 免运维 | 付费、数据在海外 | 快速上线 |
| Weaviate | 分布式 | 混合搜索内置 | 部署复杂 | 需要混合搜索的场景 |
| PGVector | PG扩展 | 复用PostgreSQL | 性能有限 | 已有PG基础设施 |

**选型决策矩阵**：

```
你的数据量级？
  ├── <10万，开发阶段 → FAISS（最快上手）
  ├── 10-100万，中小规模 → Chroma（简单持久化）
  ├── >100万，生产环境 → Milvus/Qdrant（分布式高性能）
  └── 已有PostgreSQL → PGVector（零额外部署）
```

### 8.3.3 FAISS：轻量级向量检索

```bash
pip install faiss-cpu
# GPU版本：pip install faiss-gpu
```

```python
import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL"))

docs = [
    Document(page_content="Python是一种解释型编程语言，由Guido van Rossum创建。", metadata={"source": "python_intro"}),
    Document(page_content="Java是一种编译型编程语言，由James Gosling创建。", metadata={"source": "java_intro"}),
    Document(page_content="Rust是一种系统级编程语言，注重安全和性能。", metadata={"source": "rust_intro"}),
    Document(page_content="机器学习是人工智能的一个分支，通过数据训练模型。", metadata={"source": "ml_intro"}),
]

# 从文档创建FAISS索引
vectorstore = FAISS.from_documents(docs, embeddings)

# 保存索引到磁盘
vectorstore.save_local("./faiss_index")

# 从磁盘加载索引
loaded_vs = FAISS.load_local(
    "./faiss_index",
    embeddings,
    allow_dangerous_deserialization=True,
)

# 相似度检索
results = vectorstore.similarity_search("什么是编程语言？", k=2)
for doc in results:
    print(f"内容: {doc.page_content}")
    print(f"来源: {doc.metadata['source']}")

# 带分数的相似度检索
results_with_scores = vectorstore.similarity_search_with_score("编程语言", k=2)
for doc, score in results_with_scores:
    print(f"分数: {score:.4f} | 内容: {doc.page_content[:50]}")
```

**FAISS的增删操作**：

```python
# 添加新文档
new_docs = [
    Document(page_content="Go是一种编译型语言，由Google开发。", metadata={"source": "go_intro"}),
]
vectorstore.add_documents(new_docs)

# 删除文档（通过ID）
ids = vectorstore.add_documents(new_docs)
vectorstore.delete(ids)
```

**FAISS的内部机制**：

FAISS默认使用Flat索引（暴力搜索），当数据量增大时，可以手动切换到IVF或HNSW索引：

```python
# FAISS索引类型选择
# 小数据（<10万）：IndexFlatL2（暴力搜索，精确但慢）
# 中数据（10-100万）：IndexIVFFlat（聚类+搜索，近似但快）
# 大数据（>100万）：IndexIVFPQ（聚类+压缩，更快但精度有损）
```

### 8.3.4 Chroma：嵌入式向量数据库

```bash
pip install chromadb
```

```python
import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL"))

vectorstore = Chroma(
    collection_name="my_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

docs = [
    Document(page_content="LangChain是一个LLM应用开发框架。", metadata={"category": "框架"}),
    Document(page_content="LangGraph是LangChain的扩展，用于构建多Agent应用。", metadata={"category": "框架"}),
    Document(page_content="RAG是检索增强生成的缩写。", metadata={"category": "技术"}),
]

vectorstore.add_documents(docs)

# 相似度检索
results = vectorstore.similarity_search("LLM开发框架", k=2)
for doc in results:
    print(doc.page_content)

# 带元数据过滤的检索
results = vectorstore.similarity_search(
    "框架",
    k=2,
    filter={"category": "框架"},
)
```

**Chroma的元数据过滤语法**：

```python
# 等于
filter={"category": "框架"}

# 范围
filter={"year": {"$gte": 2023, "$lte": 2025}}

# 包含
filter={"tags": {"$in": ["AI", "ML"]}}
```

### 8.3.5 Milvus：分布式向量数据库

```bash
pip install pymilvus
```

```python
import os
from langchain_milvus import Milvus
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL"))

# 连接Milvus（需要先启动Milvus服务）
# docker run -d --name milvus -p 19530:19530 milvusdb/milvus:latest

vectorstore = Milvus(
    embedding_function=embeddings,
    connection_args={"host": "localhost", "port": "19530"},
    collection_name="langchain_demo",
)

docs = [
    Document(page_content="向量数据库用于存储和检索高维向量。", metadata={"topic": "数据库"}),
    Document(page_content="嵌入模型将文本转换为数值向量。", metadata={"topic": "模型"}),
]

vectorstore.add_documents(docs)

results = vectorstore.similarity_search("向量存储", k=2)
for doc in results:
    print(doc.page_content)
```

### 8.3.6 Qdrant：高性能向量数据库

```bash
pip install qdrant-client
```

```python
import os
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL"))

client = QdrantClient(":memory:")

client.create_collection(
    collection_name="demo",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
)

vectorstore = QdrantVectorStore(
    client=client,
    collection_name="demo",
    embedding=embeddings,
)

docs = [
    Document(page_content="Qdrant是一个高性能向量数据库。", metadata={"type": "database"}),
]
vectorstore.add_documents(docs)

results = vectorstore.similarity_search("向量数据库", k=1)
print(results[0].page_content)
```

### 8.3.7 向量库的统一接口：切换只需一行代码

LangChain的向量库遵循统一接口，切换底层实现只需更改初始化代码：

```python
from langchain_core.vectorstores import VectorStoreRetriever

# 无论是FAISS、Chroma还是Milvus，检索接口完全一致
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},
)

results = retriever.invoke("什么是向量数据库？")
for doc in results:
    print(doc.page_content)
```

**统一接口的设计哲学**：

这与第7章Document模型的设计哲学一脉相承——上层业务逻辑（检索策略、RAG链）不依赖具体的向量库实现，而是依赖抽象接口。当你需要从FAISS迁移到Milvus时，只需修改初始化代码，业务逻辑无需任何改动。

---

## 8.4 检索策略详解

![五种检索策略特点对比](../assets/figures/fig-08-6.webp)

<p align="center"><b>图 08-6 五种检索策略特点对比</b></p>

检索策略是RAG系统质量的**决定性因素**。同样的向量库，不同的检索策略，效果可能天差地别。

### 8.4.1 相似度检索（Similarity）：最基础但不够

最基础的检索策略，返回与查询向量最相似的k个文档。

```python
# 方式1：直接调用向量库方法
results = vectorstore.similarity_search(
    query="什么是机器学习？",
    k=4,
)

# 方式2：通过Retriever接口
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},
)
results = retriever.invoke("什么是机器学习？")

# 带分数的检索
results_with_scores = vectorstore.similarity_search_with_score(
    query="什么是机器学习？",
    k=4,
)
for doc, score in results_with_scores:
    print(f"相似度: {score:.4f} | {doc.page_content[:50]}")
```

**相似度检索的局限性**：

当数据库中有大量内容高度相似的文档时，相似度检索会返回多个"几乎一样"的结果，浪费了宝贵的上下文窗口。

```
查询："什么是机器学习？"

相似度检索结果：
  1. "机器学习是AI的分支" (0.95)
  2. "机器学习是人工智能的分支" (0.94)  ← 与1几乎重复
  3. "机器学习通过数据训练模型" (0.93)   ← 与1几乎重复
  4. "深度学习使用神经网络" (0.70)       ← 有价值的新信息

问题：前3个结果高度重复，浪费了3/4的上下文窗口
```

### 8.4.2 MMR检索：最大边际相关性

MMR（Maximal Marginal Relevance）在保证相关性的同时，尽量返回多样化的结果，避免多个高度相似的文档占据检索结果。

**MMR的数学原理**：

```
MMR(d) = λ × Sim(d, q) - (1-λ) × max[Sim(d, d') for d' in 已选结果]

λ = 1 → 退化为纯相似度检索
λ = 0 → 退化为纯多样性检索
λ = 0.5 → 均衡
```

MMR的直觉是：在选择下一个文档时，既要考虑它与查询的相关性，也要考虑它与已选结果的差异性。这就像选择篮球队员——不能只选得分最高的，还要考虑位置搭配。

```python
# MMR检索
results = vectorstore.max_marginal_relevance_search(
    query="什么是机器学习？",
    k=4,
    fetch_k=20,
    lambda_mult=0.5,
)

for doc in results:
    print(doc.page_content[:80])

# 通过Retriever接口使用MMR
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 20,
        "lambda_mult": 0.5,
    },
)
```

**lambda_mult参数调优**：

| 值 | 效果 | 适用场景 |
|----|------|----------|
| 0.0 | 最大多样性 | 探索性查询、需要多角度信息 |
| 0.5 | 均衡 | 通用场景 |
| 1.0 | 最大相关性（等同相似度检索） | 精确查询 |

**fetch_k参数的理解**：

MMR需要先检索一批候选文档（fetch_k），然后从中选择最均衡的k个。fetch_k越大，MMR的多样性选择空间越大，但计算成本也越高。一般建议fetch_k = k × 5~10。

### 8.4.3 相似度阈值检索

设置相似度阈值，只返回超过阈值的文档，避免返回不相关的结果。

```python
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "score_threshold": 0.7,
        "k": 10,
    },
)

results = retriever.invoke("什么是量子计算？")
print(f"检索到{len(results)}个相关文档")
```

**注意**：不同向量库的分数含义不同。FAISS返回L2距离（越小越相似），Chroma返回余弦相似度（越大越相似）。使用前需确认分数的含义和范围。

### 8.4.4 父文档检索（Parent Document Retriever）

父文档检索解决了一个核心矛盾：**检索需要小片段（精度高），生成需要大上下文（信息全）**。

```
工作流程：
1. 将文档切分为大片段（父文档）和小片段（子文档）
2. 对小片段进行嵌入和索引
3. 检索时匹配小片段
4. 返回小片段对应的父文档（包含完整上下文）
```

```python
import os
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langgraph.store.memory import InMemoryStore
from langchain_core.documents import Document

child_splitter = RecursiveCharacterTextSplitter(chunk_size=200)
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1000)

vectorstore = FAISS.from_documents([], OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL")))
docstore = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

docs = [
    Document(page_content="（一篇很长的文档内容...）", metadata={"source": "doc1"}),
]
retriever.add_documents(docs)

results = retriever.invoke("查询内容")
for doc in results:
    print(f"内容长度: {len(doc.page_content)}")
```

**父文档检索的内部机制**：

```
┌──────────────────────────────────────────────┐
│  原始文档                                      │
│  "Python是一种解释型语言。它由Guido创建。        │
│   Python支持多种编程范式。它有丰富的标准库。      │
│   Python广泛应用于Web开发、数据科学和AI领域。"    │
└──────────────┬───────────────────────────────┘
               │
    ┌──────────┴──────────┐
    │  父文档切分器(1000)   │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │  父文档（存入docstore）│
    │  完整的1000字符片段    │
    └──────────┬──────────┘
               │
    ┌──────────┴──────────┐
    │  子文档切分器(200)    │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │  子文档1: "Python是..." │ → 嵌入 → 向量库
    │  子文档2: "它由Guido..." │ → 嵌入 → 向量库
    │  子文档3: "Python支持..." │ → 嵌入 → 向量库
    └─────────────────────┘

检索时：匹配子文档 → 查找父文档ID → 返回父文档
```

### 8.4.5 多向量检索（MultiVector Retriever）

多向量检索为同一文档生成多个向量表示（如摘要向量、标题向量），提升检索的召回率。

```python
import os
from langchain_classic.retrievers import MultiVectorRetriever
from langchain_community.vectorstores import FAISS
from langgraph.store.memory import InMemoryStore
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import uuid

vectorstore = FAISS.from_documents([], OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL")))
docstore = InMemoryStore()

retriever = MultiVectorRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    id_key="doc_id",
)

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

summary_prompt = ChatPromptTemplate.from_template(
    "请用一句话总结以下文档的核心内容：\n\n{content}"
)
summary_chain = summary_prompt | chat | StrOutputParser()

docs = [
    Document(page_content="（文档1的完整内容...）"),
    Document(page_content="（文档2的完整内容...）"),
]

summary_docs = []
for doc in docs:
    doc_id = str(uuid.uuid4())
    summary = summary_chain.invoke({"content": doc.page_content})

    summary_doc = Document(
        page_content=summary,
        metadata={"doc_id": doc_id},
    )
    summary_docs.append(summary_doc)

    doc.metadata["doc_id"] = doc_id
    docstore.mset([(doc_id, doc)])

retriever.vectorstore.add_documents(summary_docs)

results = retriever.invoke("查询内容")
```

**多向量检索的适用场景**：

| 场景 | 向量来源 | 优势 |
|------|----------|------|
| 长文档 | 文档摘要 | 摘要更精炼，嵌入更准确 |
| 表格数据 | 表格的文字描述 | 文字描述比原始表格更容易匹配 |
| 代码文件 | 代码注释/文档字符串 | 注释比代码本身更容易语义匹配 |

### 8.4.6 检索策略选型决策矩阵

| 策略 | 多样性 | 精度 | 上下文完整性 | 适用场景 |
|------|--------|------|-------------|----------|
| 相似度检索 | 低 | 高 | 取决于chunk_size | 精确查询 |
| MMR | 高 | 中 | 取决于chunk_size | 探索性查询 |
| 阈值检索 | 中 | 可控 | 取决于chunk_size | 需要质量保证 |
| 父文档检索 | 中 | 高 | 高 | 需要完整上下文 |
| 多向量检索 | 中 | 高 | 高 | 长文档、表格、代码 |

---

## 8.5 混合检索与重排序

```mermaid
flowchart LR
    Q["用户查询"] --> B["BM25 关键词召回：专有名词精确匹配"]
    Q --> S["向量语义召回：语义相似匹配"]
    B --> R["RRF 融合排序：两路结果去重合并"]
    S --> R
    R --> X["Cross-Encoder 重排序：精排提升质量"]
    X --> F["返回结果：相关片段 元数据过滤溯源"]
```

<p align="center"><b>图 08-7 混合检索与重排序架构</b></p>

### 8.5.1 为什么需要混合检索

纯语义检索有一个致命弱点：**对专有名词、产品型号、错误代码等精确匹配场景表现差**。

```
查询："Python 3.13的新特性"

语义检索可能返回：
  1. "Python最新版本的功能更新" (语义相关，但不精确)
  2. "更早版本 Python 的新特性" (语义相关，但版本错误)

关键词检索会返回：
  1. "Python 3.13的新特性包括..." (精确匹配"Python 3.13")
```

混合检索结合关键词检索（精确匹配）和语义检索（语义理解）的优势，是生产环境RAG系统的推荐方案。

### 8.5.2 BM25 + 语义检索的混合检索

混合检索把关键词通道与语义通道并联，两路结果在融合层合并，路径如图 08-8 所示。

```mermaid
flowchart LR
    Q["用户查询"] --> B["BM25 关键词召回"]
    Q --> S["向量语义召回"]
    B --> R["结果合并与加权融合"]
    S --> R
    R --> F["候选文档集"]
```

<p align="center"><b>图 08-8 混合检索的融合路径</b></p>
<p align="center">同一查询分别走关键词通道与语义通道，两路候选合并后按权重融合，兼顾专有名词精确匹配与语义相似召回。</p>

```python
import os
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

docs = [
    Document(page_content="Python是一种解释型编程语言。"),
    Document(page_content="Java是一种编译型编程语言。"),
    Document(page_content="机器学习是人工智能的分支。"),
    Document(page_content="深度学习使用神经网络。"),
    Document(page_content="Python的pandas库用于数据处理。"),
]

# 关键词检索器（BM25）
bm25_retriever = BM25Retriever.from_documents(docs, k=3)

# 语义检索器
vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL")))
semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 混合检索器
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, semantic_retriever],
    weights=[0.4, 0.6],
)

results = ensemble_retriever.invoke("Python编程语言")
for doc in results:
    print(doc.page_content)
```

**BM25的工作原理**：

BM25是经典的关键词检索算法，基于TF-IDF的改进：

```
BM25(d, q) = Σ IDF(qi) × (f(qi, d) × (k1 + 1)) / (f(qi, d) + k1 × (1 - b + b × |d|/avgdl))

其中：
  f(qi, d) = 查询词qi在文档d中的词频
  IDF(qi) = 逆文档频率，衡量词的稀有程度
  |d| = 文档长度
  avgdl = 平均文档长度
  k1, b = 调参参数
```

BM25的优势是对精确匹配（专有名词、错误代码）非常有效，劣势是无法理解语义（"AI"和"人工智能"对BM25来说是完全不同的词）。

**权重调优指南**：

| 场景 | 关键词权重 | 语义权重 | 原因 |
|------|-----------|---------|------|
| 技术文档（多专有名词） | 0.5 | 0.5 | 精确匹配和语义理解同等重要 |
| 通用问答 | 0.3 | 0.7 | 语义理解更重要 |
| 错误码/型号搜索 | 0.7 | 0.3 | 精确匹配更重要 |
| 中文场景 | 0.3 | 0.7 | 中文分词效果有限，语义更重要 |

### 8.5.3 重排序（Reranking）：检索质量的最后一公里

重排序是对初步检索结果进行二次排序，使用更精确的模型（通常是Cross-Encoder）重新计算查询与文档的相关性。

**为什么需要重排序：Bi-Encoder vs Cross-Encoder**

```
Bi-Encoder（嵌入模型，用于初步检索）：
  查询 → 编码器 → 向量Q
  文档 → 编码器 → 向量D
  相似度 = cos(Q, D)

  优点：可以预计算文档向量，检索速度快
  缺点：查询和文档分别编码，无法捕捉细粒度的交互

Cross-Encoder（重排序模型，用于精确排序）：
  [查询, 文档] → 编码器 → 相关性分数

  优点：查询和文档联合编码，能捕捉细粒度交互
  缺点：无法预计算，每对(query, doc)都需要完整推理，速度慢
```

```
检索流程：
  1. Bi-Encoder快速检索top-20候选（毫秒级）
  2. Cross-Encoder对20个候选精确重排序（百毫秒级）
  3. 返回重排序后的top-4结果

  总延迟：几百毫秒，但精度显著提升
```

**Cohere Reranker**

```python
import os
from langchain_cohere import CohereRerank
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.vectorstores import FAISS

base_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

reranker = CohereRerank(
    model="rerank-v3.5",
    cohere_api_key=os.environ.get("COHERE_API_KEY"),
    top_n=4,
)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=base_retriever,
)

results = compression_retriever.invoke("什么是机器学习？")
for doc in results:
    print(doc.page_content[:80])
```

**HuggingFace本地Reranker**

```python
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

cross_encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-large")

compressor = CrossEncoderReranker(
    model=cross_encoder,
    top_n=4,
)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever,
)
```

**推荐的Reranker模型**：

| 模型 | 语言 | 说明 |
|------|------|------|
| BAAI/bge-reranker-large | 多语言 | 中文场景首选 |
| BAAI/bge-reranker-v2-m3 | 多语言 | 最新版本 |
| Cohere rerank-v3.5 | 多语言 | API服务，效果最好 |

### 8.5.4 完整的检索管道：从初步检索到最终结果

从文档入库到最终上下文的完整链路如图 08-9 所示。

```mermaid
flowchart LR
    A["文档切分"] --> B["嵌入向量化"]
    B --> C["索引入库"]
    C --> D["相似度召回"]
    D --> E["混合检索融合"]
    E --> F["重排精排"]
    F --> G["最终上下文"]
```

<p align="center"><b>图 08-9 向量化与检索链路</b></p>
<p align="center">文档先切分为片段并嵌入为向量，建立索引后经相似度召回、混合融合与重排，最终得到送入生成环节的上下文；链路各环节可独立替换与调优。</p>

```python
import os
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL"))

# 步骤1：构建混合检索器（粗召回）
bm25_retriever = BM25Retriever.from_documents(docs, k=10)
vectorstore = FAISS.from_documents(docs, embeddings)
semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, semantic_retriever],
    weights=[0.4, 0.6],
)

# 步骤2：构建重排序器（精排序）
cross_encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-large")
compressor = CrossEncoderReranker(model=cross_encoder, top_n=4)

# 步骤3：组合为完整检索管道
pipeline_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=ensemble_retriever,
)

# 使用
results = pipeline_retriever.invoke("什么是机器学习？")
for doc in results:
    print(doc.page_content[:80])
```

**检索管道的性能分析**：

```
步骤1：混合检索（BM25 + 语义）
  ├── BM25检索10条：~1ms
  ├── 语义检索10条：~10ms
  └── 融合去重：~1ms
  总计：~12ms，返回约15-20条候选

步骤2：重排序
  ├── Cross-Encoder推理15-20次：~200ms
  └── 排序取top-4：~1ms
  总计：~201ms

整体延迟：~213ms
精度提升：相比纯语义检索，MRR通常提升15-30%
```

### 8.5.5 检索质量评估

```python
from langchain_core.documents import Document

def evaluate_retrieval(
    retriever,
    test_queries: list[dict],
) -> dict:
    """评估检索质量

    test_queries格式: [{"query": "查询文本", "relevant_ids": ["doc1", "doc2"]}]
    """
    total_recall = 0
    total_precision = 0
    total_mrr = 0
    total_queries = len(test_queries)

    for test in test_queries:
        query = test["query"]
        relevant_ids = set(test["relevant_ids"])

        results = retriever.invoke(query)
        retrieved_ids = [doc.metadata.get("source", "") for doc in results]
        retrieved_set = set(retrieved_ids)

        if relevant_ids:
            recall = len(relevant_ids & retrieved_set) / len(relevant_ids)
        else:
            recall = 0

        if retrieved_set:
            precision = len(relevant_ids & retrieved_set) / len(retrieved_set)
        else:
            precision = 0

        mrr = 0
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_ids:
                mrr = 1 / (i + 1)
                break

        total_recall += recall
        total_precision += precision
        total_mrr += mrr

    avg_recall = total_recall / total_queries if total_queries > 0 else 0
    avg_precision = total_precision / total_queries if total_queries > 0 else 0
    avg_mrr = total_mrr / total_queries if total_queries > 0 else 0
    f1 = (2 * avg_precision * avg_recall / (avg_precision + avg_recall)
          if (avg_precision + avg_recall) > 0 else 0)

    return {
        "avg_recall": round(avg_recall, 4),
        "avg_precision": round(avg_precision, 4),
        "avg_mrr": round(avg_mrr, 4),
        "f1": round(f1, 4),
        "total_queries": total_queries,
    }
```

**评估指标解读**：

| 指标 | 含义 | 优化方向 |
|------|------|----------|
| Recall（召回率） | 相关文档被检索到的比例 | 增大k值、使用混合检索 |
| Precision（精确率） | 检索结果中相关文档的比例 | 使用重排序、调整阈值 |
| MRR（平均倒数排名） | 第一个相关文档的排名倒数 | 使用重排序、优化检索策略 |
| F1 | 精确率和召回率的调和平均 | 综合优化 |

---

## 8.6 本章小结与避坑指南

![本章要点与检索体系回顾](../assets/figures/fig-08-10.webp)

<p align="center"><b>图 08-10 本章要点与检索体系回顾</b></p>

### 核心知识点回顾

| 知识域 | 核心要点 |
|--------|----------|
| 嵌入原理 | 将语义比较转化为向量距离计算；余弦相似度最常用 |
| 嵌入模型 | OpenAI适合快速原型；BGE系列适合中文；本地部署适合隐私要求 |
| 向量数据库 | FAISS适合开发测试；Chroma适合中小规模；Milvus/Qdrant适合生产环境 |
| 检索策略 | 相似度是基础；MMR增加多样性；父文档检索平衡精度与上下文 |
| 混合检索 | 关键词+语义是生产推荐方案；BM25+语义检索+重排序是最佳实践 |
| 重排序 | Cross-Encoder比Bi-Encoder更精确但更慢；用于对初步结果精排 |

### 常见误区与避坑指南
| 误区 | 正确做法 |
|------|----------|
| 所有场景都用OpenAI嵌入 | 中文场景优先使用BGE系列模型 |
| 只用语义检索 | 生产环境推荐关键词+语义混合检索 |
| 检索结果不重排序 | 使用Reranker对初步结果重排序，显著提升质量 |
| chunk_size和检索k值不调优 | 根据数据特点调整切分大小和检索数量 |
| 忽略向量库的分数含义 | 不同向量库分数含义不同，使用前确认 |
| FAISS用于生产环境 | 生产环境使用Milvus/Qdrant等支持持久化的方案 |
| 嵌入模型和生成模型不匹配 | 嵌入模型选择与任务语言匹配的模型 |
| 不评估检索质量 | 建立评估数据集，定期评估召回率和精确率 |
| 检索结果过多或过少 | k值一般4-10，配合重排序使用 |
| 不使用元数据过滤 | 利用元数据实现精确过滤，减少无关结果 |
