# 第9章 RAG实战：检索增强生成

> **章节概述**：RAG（Retrieval-Augmented Generation，检索增强生成）是大模型应用最成熟、最广泛使用的架构模式。本章不满足于"索引→检索→生成"的简单流程描述，而是深入RAG的每个环节，揭示"为什么这样设计"以及"什么场景下该用什么策略"。从Naive RAG到Advanced RAG再到Modular RAG，从基础管道到查询重写、多查询、自查询、上下文压缩等高级技术，从单轮问答到多轮对话式RAG，从构建到评估到持续优化——本章将帮助你建立RAG系统的完整认知体系。
>
> **前置知识**：第7章 数据与文档处理、第8章 向量嵌入与检索
>
> **学习目标**：
> - 理解RAG的原理与价值，掌握Naive RAG的基本流程
> - 能够从零构建完整的RAG管道：加载→切分→嵌入→检索→生成
> - 掌握高级RAG技术：查询重写、多查询、自查询、上下文压缩
> - 实现对话式RAG，支持多轮对话中的上下文理解
> - 掌握RAG系统的评估方法与优化策略

```mermaid
flowchart LR
    subgraph S1["原理与架构"]
        A1["先检索后生成"] --> A2["解决知识截止 幻觉 私有数据"]
    end
    subgraph S2["基础 RAG 管道"]
        B1["索引 检索 生成"] --> B2["加载 嵌入 检索 生成"]
    end
    subgraph S3["高级 RAG 技术"]
        C1["查询重写 多查询"] --> C2["自查询 上下文压缩"]
    end
    subgraph S4["对话式 RAG"]
        D1["多轮上下文理解"] --> D2["历史感知查询重写 历史管理"]
    end
    subgraph S5["系统评估"]
        E1["RAGAS 分阶段评估"] --> E2["忠实度 相关性 上下文精确率"]
    end
    S1 --> S2 --> S3 --> S4 --> S5
```

<p align="center"><b>图 9-1 RAG 系统全景：五模块知识体系</b></p>

---

## 9.1 RAG原理与架构

```mermaid
flowchart TB
    subgraph IDX["索引阶段（离线）"]
        D1["文档加载：网页 数据库等"] --> D2["文本切分：RecursiveCharacterTextSplitter"]
        D2 --> D3["向量嵌入：OpenAI BGE 本地模型"]
        D3 --> D4["存入向量库：FAISS Chroma Milvus"]
    end
    subgraph RET["检索阶段（在线）"]
        Q1["用户查询：自然语言问题"] --> Q2["查询嵌入：转换为向量"]
        Q2 --> Q3["向量检索：相似度 MMR 阈值"]
        Q3 --> Q4["相关文档：Top-K 结果"]
    end
    subgraph GEN["生成阶段（在线）"]
        G1["Prompt 构建：文档加查询"] --> G2["LLM 生成：ChatOpenAI"]
        G2 --> G3["输出回答：带来源追踪"]
    end
    IDX --> RET --> GEN
```

<p align="center"><b>图 9-2 RAG 三阶段流程总览</b></p>

### 9.1.1 为什么需要RAG

大语言模型存在三大固有局限：

| 局限 | 说明 | 具体表现 | RAG如何解决 |
|------|------|----------|-------------|
| 知识截止 | 训练数据有截止日期 | 问"2024年诺贝尔物理学奖得主是谁？"可能答错 | 检索实时数据源 |
| 幻觉问题 | 模型可能编造不存在的信息 | 编造不存在的论文引用、法律条文 | 基于检索到的事实生成回答 |
| 私有数据 | 模型无法访问企业内部数据 | 无法回答"公司最新的报销政策是什么？" | 检索私有知识库 |

RAG通过"先检索、后生成"的方式，让模型基于真实数据回答问题，显著提升回答的准确性和可信度。

**RAG vs 微调 vs 长上下文**：

| 方案 | 原理 | 优势 | 劣势 | 适用场景 |
|------|------|------|------|----------|
| RAG | 检索外部知识 + 生成 | 实时性强、可溯源、成本低 | 检索质量依赖索引 | 知识密集型问答 |
| 微调 | 在特定数据上训练模型 | 模型内化知识、推理更快 | 成本高、知识不实时 | 风格/格式适配 |
| 长上下文 | 扩大模型上下文窗口 | 简单直接 | 成本高、有上限 | 短文档场景 |

**核心洞察**：RAG的本质不是"给LLM补充知识"，而是"将知识检索与语言生成解耦"。这种解耦带来的好处是：知识可以独立更新（无需重新训练模型），可以精确溯源（每条回答都有来源），可以权限控制（不同用户检索不同知识库）。

![RAG 与微调、长上下文对比](../assets/figures/fig-9-3.webp)

<p align="center"><b>图 9-3 RAG 与微调、长上下文对比</b></p>

### 9.1.2 RAG的基本流程

RAG的基本流程分为三个阶段：

**索引阶段（离线）**：文档加载 → 文本切分 → 向量嵌入 → 存入向量库

**检索阶段（在线）**：用户查询 → 查询嵌入 → 向量检索 → 获取相关文档

**生成阶段（在线）**：相关文档 + 用户查询 → LLM生成回答

```
┌─────────────────────────────────────────────────────────┐
│                    索引阶段（离线）                       │
│  文档 ──→ 加载 ──→ 切分 ──→ 嵌入 ──→ 向量库            │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│                    检索阶段（在线）                       │
│  查询 ──→ 嵌入 ──→ 向量检索 ──→ 相关文档               │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│                    生成阶段（在线）                       │
│  相关文档 + 查询 ──→ LLM ──→ 回答                      │
└─────────────────────────────────────────────────────────┘
```

```mermaid
flowchart TB
    subgraph IDX["索引阶段（离线）"]
        D1["文档加载"] --> D2["文本切分"]
        D2 --> D3["向量嵌入"]
        D3 --> D4["向量库"]
    end
    subgraph RET["检索阶段（在线）"]
        Q1["用户查询"] --> Q2["查询嵌入"]
        Q2 --> Q3["相似度检索"]
        Q3 --> Q4["相关文档"]
    end
    subgraph GEN["生成阶段（在线）"]
        G1["上下文拼接"] --> G2["LLM 生成"]
        G2 --> G3["最终回答"]
    end
    IDX --> RET --> GEN
```

<p align="center"><b>图 9-4 RAG 三阶段分层架构</b></p>

```mermaid
flowchart TB
    subgraph IDX["索引阶段（离线）"]
        D1["文档加载：PyMuPDFLoader 等加载器"] --> D2["文本切分：RecursiveCharacterTextSplitter"]
        D2 --> D3["向量嵌入：OpenAIEmbeddings BGE"]
        D3 --> D4["存入向量库：FAISS Milvus Chroma"]
    end
    subgraph RET["检索阶段（在线）"]
        Q1["用户查询：自然语言输入"] --> Q2["查询嵌入：同模型嵌入"]
        Q2 --> Q3["向量检索：MMR 相似度检索"]
        Q3 --> Q4["相关文档：Top-K 结果"]
    end
    subgraph GEN["生成阶段（在线）"]
        G1["拼接上下文：文档加查询"] --> G2["LLM 生成：ChatOpenAI 等模型"]
        G2 --> G3["回答输出：带来源追踪"]
    end
    IDX --> RET --> GEN
```

<p align="center"><b>图 9-5 RAG 流水线的具体组件与选型</b></p>

**每个阶段的失败模式**：

| 阶段 | 失败模式 | 表现 | 影响 |
|------|----------|------|------|
| 索引 | 切分不当 | 关键信息被切到不同片段 | 检索不到完整信息 |
| 索引 | 嵌入模型不匹配 | 中文用英文嵌入模型 | 语义相似度计算不准 |
| 检索 | 查询表述不清 | 用户查询过于模糊 | 检索不到相关文档 |
| 检索 | 检索策略不当 | 只用相似度检索 | 结果重复或遗漏 |
| 生成 | 上下文过长 | 检索结果超出模型窗口 | 信息被截断 |
| 生成 | 提示词不当 | 缺少约束指令 | 模型编造信息 |

### 9.1.3 Naive RAG vs Advanced RAG vs Modular RAG

| 维度 | Naive RAG | Advanced RAG | Modular RAG |
|------|-----------|--------------|-------------|
| 检索 | 单次语义检索 | 查询重写、多路召回、重排序 | 可插拔的检索模块 |
| 生成 | 直接拼接上下文 | 上下文压缩、引用追踪 | 灵活的生成管道 |
| 评估 | 无 | 离线评估 | 持续评估与优化 |
| 适用 | 简单原型 | 生产环境 | 企业级系统 |

```mermaid
flowchart TB
    A["Naive RAG：直接检索后拼接"] --> B["Advanced RAG：查询重写与多路召回"]
    B --> C["Modular RAG：可插拔组件与持续评估"]
    B1["索引：切分优化到父文档检索"] -.-> B
    B2["检索：MMR 到混合检索重排序"] -.-> B
    B3["查询：重写到多查询自查询"] -.-> B
```

<p align="center"><b>图 9-6 RAG 技术演进路线</b></p>

```mermaid
flowchart TB
    A["Naive RAG：单次语义检索 简单拼接上下文"] --> B["Advanced RAG：查询重写与多路召回 持续评估"]
    B --> C["Modular RAG：可插拔组件"]
    B --> O1["索引优化：切分调整 父文档 多向量"]
    B --> O2["检索优化：相似度到 MMR 混合到重排序"]
    B --> O3["生成优化：拼接到压缩 引用追踪到结构化"]
```

<p align="center"><b>图 9-7 RAG 三代演进与三类优化方向</b></p>

---

## 9.2 构建基础RAG管道

```mermaid
flowchart LR
    subgraph BUILD["索引构建（离线步骤）"]
        P1["PyMuPDFLoader 加载文档"] --> P2["RecursiveCharacterTextSplitter 切分"]
        P2 --> P3["OpenAIEmbeddings 嵌入"]
        P3 --> P4["FAISS.from_documents 存库"]
    end
    subgraph ASK["问答管道（在线步骤）"]
        Q1["FAISS.load_local 加载索引"] --> Q2["as_retriever：mmr k=4 fetch_k=10"]
        Q2 --> Q3["retriever 检索并 format_docs"]
        Q3 --> Q4["ChatPromptTemplate 拼接上下文"]
        Q4 --> Q5["ChatOpenAI 加 StrOutputParser"]
    end
    BUILD --> ASK
```

<p align="center"><b>图 9-8 基础 RAG 最小可运行管道</b></p>

### 9.2.1 完整的索引构建流程

```python
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# 第1步：文档加载
loader = PyMuPDFLoader("knowledge_base.pdf")
raw_docs = loader.load()
print(f"加载文档页数: {len(raw_docs)}")

# 第2步：文本切分
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    chunk_size=500,
    chunk_overlap=50,
)

chunks = text_splitter.split_documents(raw_docs)
print(f"切分后片段数: {len(chunks)}")

# 第3步：向量嵌入与存储
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)

vectorstore.save_local("./rag_index")
print("索引构建完成！")
```

**索引构建的关键决策**：

| 决策点 | 选项 | 影响 | 建议 |
|--------|------|------|------|
| chunk_size | 200-2000 | 太小：上下文不完整；太大：检索不精确 | 中文500-800，英文800-1500 |
| chunk_overlap | chunk_size的10-20% | 太小：信息断裂；太大：冗余 | 50-100 |
| 嵌入模型 | OpenAI/BGE/本地 | 影响检索质量 | 中文选BGE，英文选OpenAI |
| 向量库 | FAISS/Chroma/Milvus | 影响扩展性 | 开发用FAISS，生产用Milvus |

### 9.2.2 检索与生成管道

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# 模型名从环境变量 OPENAI_MODEL 读取，配置方式见 0.5 节
vectorstore = FAISS.load_local(
    "./rag_index",
    embeddings,
    allow_dangerous_deserialization=True,
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 10},
)

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个知识问答助手。请根据以下检索到的上下文信息回答用户的问题。

规则：
1. 只基于上下文信息回答，不要编造信息
2. 如果上下文中没有相关信息，请明确说明"根据现有资料，我无法回答这个问题"
3. 引用上下文中的具体内容来支持你的回答
4. 回答要简洁、准确、有条理

上下文信息：
{context}"""),
    ("human", "{question}"),
])

def format_docs(docs):
    """将检索到的文档格式化为文本"""
    return "\n\n---\n\n".join(
        f"[来源: {doc.metadata.get('source', 'unknown')}, 第{doc.metadata.get('page', '?')}页]\n{doc.page_content}"
        for doc in docs
    )

# 构建RAG管道（LCEL方式）
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | rag_prompt
    | chat
    | StrOutputParser()
)

answer = rag_chain.invoke("什么是LangChain？")
print(answer)
```

**RAG提示词的设计原则**：

提示词是RAG系统质量的隐性决定因素。一个好的RAG提示词需要：

1. **约束生成范围**：明确要求"只基于上下文回答"，防止幻觉
2. **处理无答案场景**：明确要求"上下文无相关信息时说明无法回答"
3. **引导引用**：要求引用上下文中的具体内容，增强可验证性
4. **格式约束**：要求回答简洁、有条理，避免冗长

### 9.2.3 带来源追踪的RAG

在生产环境中，回答需要标注信息来源，便于用户验证。

```python
rag_chain_with_sources = RunnableParallel(
    answer=(
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | rag_prompt
        | chat
        | StrOutputParser()
    ),
    source_docs=retriever,
)

result = rag_chain_with_sources.invoke("什么是LangChain？")

print("回答:")
print(result["answer"])
print("\n来源文档:")
for doc in result["source_docs"]:
    print(f"  - {doc.metadata.get('source', 'unknown')}, 第{doc.metadata.get('page', '?')}页")
```

**来源追踪的工程意义**：

```
用户提问 → RAG回答 → 用户质疑"这个回答准确吗？"

没有来源追踪：无法验证，用户只能选择信任或不信任
有来源追踪：用户可以追溯到原文档，验证回答的准确性

这在法律、医疗、金融等高风险场景中是必需功能
```

### 9.2.4 流式输出的RAG

在生产环境中，用户等待完整回答的体验很差，流式输出可以显著改善体验：

```python
# 流式输出
for chunk in rag_chain.stream("什么是LangChain？"):
    print(chunk, end="", flush=True)
print()

# 异步流式输出
import asyncio

async def async_rag():
    async for chunk in rag_chain.astream("什么是LangChain？"):
        print(chunk, end="", flush=True)
    print()

asyncio.run(async_rag())
```

---

## 9.3 高级RAG技术

![高级 RAG 技术对比](../assets/figures/fig-9-9.webp)

<p align="center"><b>图 9-9 高级 RAG 技术对比</b></p>

### 9.3.1 查询重写（Query Rewriting）

用户的原始查询可能表述不清或缺乏关键词，查询重写通过LLM优化查询，提升检索效果。

**查询重写的三种模式**：

| 模式 | 原理 | 适用场景 |
|------|------|----------|
| 扩展式 | 补充同义词和相关术语 | 查询过于简短 |
| 聚焦式 | 提取核心意图，去除冗余 | 查询过于模糊 |
| 分解式 | 将复杂查询拆分为多个子查询 | 多意图查询 |

```mermaid
flowchart TB
    Q0["原始查询：用户输入可能表述不清"]
    Q0 --> E["扩展式：补充同义词和相关术语"]
    Q0 --> F["聚焦式：提取核心意图去除冗余"]
    Q0 --> D["分解式：复杂查询拆分为子查询"]
    E --> E1["适用：查询过于简短"]
    F --> F1["适用：查询过于模糊"]
    D --> D1["适用：多意图查询"]
    E1 --> O["改写后查询：进入检索"]
    F1 --> O
    D1 --> O
```

<p align="center"><b>图 9-10 查询重写三种模式</b></p>

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

rewrite_prompt = ChatPromptTemplate.from_template(
    """你是一个查询优化专家。请将用户的原始查询改写为更适合语义检索的查询。

要求：
1. 保留原始查询的核心意图
2. 补充关键术语和同义词
3. 使查询更加具体和明确
4. 输出改写后的查询，不要解释

原始查询: {query}

改写后的查询:"""
)

rewrite_chain = rewrite_prompt | chat | StrOutputParser()

original_query = "那个框架怎么用？"
rewritten_query = rewrite_chain.invoke({"query": original_query})
print(f"原始查询: {original_query}")
print(f"改写查询: {rewritten_query}")

answer = rag_chain.invoke(rewritten_query)
```

**查询重写的成本分析**：

```
额外开销：1次LLM调用（~200ms，~100 Token）
收益：检索质量提升20-40%（模糊查询场景）

建议：不是所有查询都需要重写
  - 明确的查询（如"Python 新特性"）→ 直接检索
  - 模糊的查询（如"那个框架怎么用"）→ 先重写再检索

可以添加一个简单的判断逻辑：
  if len(query) < 10 or query contains 代词:
      query = rewrite(query)
```

### 9.3.2 多查询检索（Multi-Query）

多查询检索从不同角度生成多个查询变体，分别检索后合并结果，提升召回率。历史版本中的 `MultiQueryRetriever` 已随检索器整体移入 `langchain-classic`（需 `pip install langchain-classic`）；v1 项目更推荐两种替代写法：一是在应用层用提示词生成查询变体并分别检索（如下文示例），二是用 `create_agent` 挂载检索工具，由智能体在多轮调用中自主补充查询角度。

**为什么需要多查询**：

```
用户查询："如何提高模型性能？"

单一查询可能检索到：
  - 模型训练优化相关的文档

多查询可以检索到：
  变体1："如何优化模型训练效果？" → 训练优化文档
  变体2："模型推理加速方法？"     → 推理优化文档
  变体3："提升模型准确率的技巧？" → 评估优化文档

合并后覆盖了"性能"的不同维度
```

```mermaid
flowchart TB
    A["原始查询：如何提高模型性能？"] --> B["LLM 生成 3 个查询变体"]
    B --> V1["变体一：训练优化"]
    B --> V2["变体二：推理加速"]
    B --> V3["变体三：评估优化"]
    V1 --> R["分别检索后汇总"]
    V2 --> R
    V3 --> R
    R --> F["RRF 融合：1/(k+rank) 求和 k=60"]
    F --> O["去重后的合并检索结果"]
```

<p align="center"><b>图 9-11 多查询变体与 RRF 融合计算</b></p>

```mermaid
flowchart TB
    Q["原始查询"] --> P["生成多个查询变体"]
    P --> V1["变体一检索"]
    P --> V2["变体二检索"]
    P --> V3["变体三检索"]
    V1 --> F["去重与 RRF 融合"]
    V2 --> F
    V3 --> F
    F --> R["合并后的相关文档"]
```

<p align="center"><b>图 9-12 多查询召回与融合流程</b></p>

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

multi_query_prompt = ChatPromptTemplate.from_template(
    """你是一个AI助手。请从不同角度生成3个与原始查询语义相同但表述不同的查询变体。
这些变体将用于从向量数据库中检索相关文档，以提供更全面的结果。

原始查询: {query}

请输出3个查询变体，每行一个："""
)

multi_query_chain = multi_query_prompt | chat | StrOutputParser()

def multi_query_retrieve(query: str, retriever, k: int = 4) -> list:
    """多查询检索"""
    variants_text = multi_query_chain.invoke({"query": query})
    variants = [query] + [v.strip() for v in variants_text.strip().split("\n") if v.strip()]

    print(f"查询变体: {variants}")

    all_docs = []
    seen = set()

    for variant in variants:
        docs = retriever.invoke(variant)
        for doc in docs:
            key = doc.page_content[:50]
            if key not in seen:
                seen.add(key)
                all_docs.append(doc)

    return all_docs[:k * 2]

docs = multi_query_retrieve("如何使用LangChain构建RAG应用？", retriever)
print(f"多查询检索到{len(docs)}个文档")
```

**多查询的融合策略**：

```python
# 注意：EnsembleRetriever 属于历史能力，已移入 langchain-classic，
# 需先执行 pip install langchain-classic；RRF 融合也可在应用层自行实现。
from langchain_classic.retrievers import EnsembleRetriever

# 方式1：简单去重融合（如上）
# 方式2：使用EnsembleRetriever自动加权融合
# 方式3：RRF（Reciprocal Rank Fusion）互惠排名融合

def rrf_fusion(query_results: list[list], k: int = 60) -> list:
    """RRF互惠排名融合

    RRF(d) = Σ 1/(k + rank_i(d))

    每个检索器对文档d的排名贡献 1/(k + rank)
    k是平滑参数，通常取60
    """
    scores = {}
    for results in query_results:
        for rank, doc in enumerate(results):
            key = doc.page_content[:50]
            if key not in scores:
                scores[key] = {"doc": doc, "score": 0}
            scores[key]["score"] += 1 / (k + rank + 1)

    sorted_results = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    return [item["doc"] for item in sorted_results]
```

### 9.3.3 自查询检索（Self-Querying）

自查询检索让LLM自动从自然语言查询中提取语义查询和元数据过滤条件。

**自查询的设计哲学**：

```
用户查询："2024年发布的技术类文档"

传统检索：将整个查询作为语义查询 → 可能匹配到非技术类的2024年文档
自查询：自动拆分为：
  语义查询："文档"（或为空）
  元数据过滤：{category: "技术", year: 2024}

这样向量检索只在满足元数据条件的文档中进行，精度大幅提升
```

```python
import os

# 注意：SelfQueryRetriever 属于历史能力，已移入 langchain-classic，
# 需先执行 pip install langchain-classic；新项目可在应用层用 LLM 解析
# 元数据过滤条件，再交给向量库的 where 过滤完成等价逻辑。
from langchain_classic.chains.query_constructor.base import AttributeInfo
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma

metadata_field_info = [
    AttributeInfo(
        name="category",
        description="文档的类别，如：技术、产品、运营、人事",
        type="string",
    ),
    AttributeInfo(
        name="year",
        description="文档发布的年份",
        type="integer",
    ),
    AttributeInfo(
        name="author",
        description="文档的作者",
        type="string",
    ),
]

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

self_query_retriever = SelfQueryRetriever.from_llm(
    llm=llm,
    vectorstore=vectorstore,
    document_contents="公司内部知识库文档",
    metadata_field_info=metadata_field_info,
    enable_limit=True,
)

results = self_query_retriever.invoke("2024年发布的技术类文档有哪些？")
for doc in results:
    print(doc.page_content[:80])
```

**自查询的内部工作流**：

```
"2024年发布的技术类文档有哪些？"
         │
         ▼
    LLM解析查询
         │
         ├── 语义查询: "文档" (或空)
         └── 过滤条件: {"category": "技术", "year": {"$eq": 2024}}
         │
         ▼
    向量库执行过滤+检索
         │
         ▼
    返回满足条件的相关文档
```

```mermaid
flowchart TB
    A["自然语言查询：2024 年发布的技术类文档"] --> B["LLM 解析：识别语义部分与过滤条件"]
    B --> S["语义查询：文档或为空 用于相似度检索"]
    B --> M["元数据过滤：category 技术 year 2024"]
    S --> O["返回满足条件的相关文档"]
    M --> O
```

<p align="center"><b>图 9-13 自查询检索工作流</b></p>

### 9.3.4 上下文压缩（Contextual Compression）

当检索到的文档过长时，可以使用上下文压缩提取与查询最相关的部分。

**为什么需要上下文压缩**：

```
检索到的文档（500字）：
"Python是一种解释型编程语言，由Guido van Rossum于1991年创建。
Python的设计哲学强调代码的可读性和简洁性。Python支持多种编程
范式，包括面向对象、函数式和过程式编程。Python的标准库非常丰富，
涵盖了网络编程、文件处理、数据库接口等。Python广泛应用于Web开发、
数据科学、人工智能等领域。Flask和Django是两个流行的Python Web
框架。NumPy和Pandas是数据科学的核心库。"

查询："Python的Web框架有哪些？"

压缩后（50字）：
"Flask和Django是两个流行的Python Web框架。"

压缩的好处：
  - 减少Token消耗（从500→50）
  - 提高LLM的注意力（无关信息被去除）
  - 上下文窗口可容纳更多检索结果
```

```mermaid
flowchart LR
    subgraph BEFORE["压缩前：约 500 字"]
        B1["解释型语言 设计哲学 编程范式"]
        B2["标准库 应用领域 数据科学库"]
    end
    BEFORE -->|"LLM 提取相关部分"| AFTER
    subgraph AFTER["压缩后：约 50 字"]
        A1["Flask 和 Django 是流行的 Python Web 框架"]
    end
    AFTER --> V1["减少 Token 消耗"]
    AFTER --> V2["提高 LLM 注意力"]
    AFTER --> V3["容纳更多检索结果"]
```

<p align="center"><b>图 9-14 上下文压缩前后效果对比</b></p>

```python
import os

# 注意：ContextualCompressionRetriever 与 LLMChainExtractor 属于历史能力，
# 已移入 langchain-classic，需先执行 pip install langchain-classic。
# v1 推荐替代方案：在应用层按查询对片段做相关性打分与截断，或使用
# create_agent 挂载检索工具，由智能体按需取用上下文。
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever,
)

results = compression_retriever.invoke("什么是LangChain？")
for doc in results:
    print(f"压缩后内容: {doc.page_content[:100]}")
```

**压缩策略对比**：

| 策略 | 原理 | 成本 | 精度 | 适用场景 |
|------|------|------|------|----------|
| LLMChainExtractor | LLM提取相关部分 | 高（每次检索需LLM调用） | 高 | 精度优先 |
| EmbeddingsFilter | 嵌入相似度过滤 | 低（只需嵌入计算） | 中 | 成本优先 |
| Reranker压缩 | Cross-Encoder重排序 | 中 | 高 | 推荐 |

### 9.3.5 高级RAG技术的组合策略

不同的高级RAG技术可以组合使用，但组合并非越多越好：

```
推荐的组合策略：

场景1：通用问答
  查询重写 + 混合检索 + 重排序
  （简单有效，覆盖大多数场景）

场景2：知识库搜索
  自查询 + 父文档检索 + 重排序
  （元数据过滤 + 上下文完整性）

场景3：模糊探索
  多查询 + MMR + 上下文压缩
  （多角度召回 + 多样性 + 精简）

不推荐的组合：
  多查询 + 自查询（功能重叠）
  上下文压缩 + LLM压缩器 + 重排序（成本过高）
```

```mermaid
flowchart TB
    subgraph S1["场景一：通用问答"]
        T1["查询重写 混合检索 重排序"]
        T2["简单有效 覆盖大多数场景"]
    end
    subgraph S2["场景二：知识库搜索"]
        U1["自查询检索 父文档检索 重排序"]
        U2["元数据过滤 加上下文完整性"]
    end
    subgraph S3["场景三：模糊探索"]
        W1["多查询检索 MMR 多样性 上下文压缩"]
        W2["多角度召回 多样性 精简"]
    end
    subgraph S4["不推荐组合"]
        X1["多查询加自查询 功能重叠"]
        X2["压缩加重排序 成本过高"]
        X3["全部堆叠 无策略"]
    end
```

<p align="center"><b>图 9-15 高级 RAG 技术组合策略</b></p>

---

## 9.4 对话式RAG

```mermaid
flowchart TB
    A["多轮对话：什么是 RAG 到它有什么优势"] --> B["历史感知查询重写"]
    B --> C["当前查询加对话历史 改为独立查询"]
    C --> D["向量检索：使用重写后的独立查询"]
    D --> E["检索相关文档片段"]
    E --> F["带历史生成：ChatMessageHistory 管理"]
    F --> G["RunnableWithMessageHistory 自动管理会话"]
    G --> H["输出：理解代词与省略"]
```

<p align="center"><b>图 9-16 对话式 RAG 多轮流程</b></p>

### 9.4.1 多轮对话的挑战

在多轮对话中，用户的后续问题通常包含代词和省略信息，需要结合对话历史理解完整意图。

```
用户: LangChain是什么？
助手: LangChain是一个用于开发由大语言模型驱动的应用程序的框架。
用户: 它支持哪些模型？          ← "它"指代"LangChain"
助手: LangChain支持OpenAI、Anthropic等模型。
用户: 怎么安装？               ← 省略了主语"LangChain"
```

如果直接将"它支持哪些模型？"作为检索查询，检索效果会很差，因为缺乏具体关键词。

**对话式RAG的核心问题**：

```
普通RAG：query → retrieve → generate
对话式RAG：query + history → standalone_query → retrieve → generate

关键差异：需要将依赖上下文的查询转换为独立查询
```

### 9.4.2 历史感知的查询重写

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, HumanMessage

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system", """给定对话历史和最新的用户问题，将问题改写为一个独立的、不依赖对话历史即可理解的问题。

规则：
- 如果问题已经是独立的，直接原样返回
- 如果问题包含代词或省略，用对话历史中的信息补充完整
- 只输出改写后的问题，不要解释"""),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

contextualize_chain = contextualize_prompt | chat | StrOutputParser()

chat_history = [
    HumanMessage(content="LangChain是什么？"),
    AIMessage(content="LangChain是一个用于开发由大语言模型驱动的应用程序的框架。"),
]

standalone_query = contextualize_chain.invoke({
    "chat_history": chat_history,
    "question": "它支持哪些模型？",
})
print(f"原始问题: 它支持哪些模型？")
print(f"改写后: {standalone_query}")
```

**查询重写的示例**：

| 对话历史 | 用户问题 | 改写后 |
|----------|----------|--------|
| 讨论了LangChain | "它支持哪些模型？" | "LangChain支持哪些大语言模型？" |
| 讨论了RAG架构 | "怎么实现？" | "如何实现RAG架构？" |
| 讨论了Python | "和它比呢？" | "与Python相比如何？" |
| 无历史 | "什么是机器学习？" | "什么是机器学习？"（不变） |

### 9.4.3 完整的对话式RAG实现

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.chat_history import InMemoryChatMessageHistory

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.load_local("./rag_index", embeddings, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system", "将用户问题改写为独立问题，不依赖对话历史。只输出改写后的问题。"),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])
contextualize_chain = contextualize_prompt | chat | StrOutputParser()

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个知识问答助手。请根据检索到的上下文和对话历史回答用户的问题。

规则：
1. 优先基于上下文信息回答
2. 如果上下文没有相关信息，说明"根据现有资料无法回答"
3. 保持回答简洁、准确
4. 适当引用上下文中的具体内容

上下文信息：
{context}"""),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

session_store = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """获取或创建会话历史"""
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]

def conversational_rag(question: str, session_id: str = "default") -> str:
    """对话式RAG"""
    history = get_session_history(session_id)
    chat_history = history.messages

    # 第1步：历史感知的查询重写
    standalone_query = contextualize_chain.invoke({
        "chat_history": chat_history,
        "question": question,
    })

    # 第2步：基于重写查询检索
    docs = retriever.invoke(standalone_query)
    context = format_docs(docs)

    # 第3步：生成回答
    answer = (qa_prompt | chat | StrOutputParser()).invoke({
        "context": context,
        "chat_history": chat_history,
        "question": question,
    })

    # 第4步：更新对话历史
    history.add_user_message(question)
    history.add_ai_message(answer)

    return answer

# 多轮对话测试
print(conversational_rag("LangChain是什么？"))
print("---")
print(conversational_rag("它支持哪些模型？"))
print("---")
print(conversational_rag("怎么安装？"))
```

### 9.4.4 使用RunnableWithMessageHistory简化实现

LangChain提供了`RunnableWithMessageHistory`，自动管理对话历史：

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

base_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | qa_prompt
    | chat
    | StrOutputParser()
)

chain_with_history = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history",
)

answer = chain_with_history.invoke(
    {"question": "LangChain是什么？"},
    config={"configurable": {"session_id": "user-123"}},
)
```

**注意**：`RunnableWithMessageHistory`简化了历史管理，但没有集成查询重写。在生产环境中，建议手动实现查询重写+历史管理的完整流程。

> **版本提示**：`RunnableWithMessageHistory` 在 LangChain 1.x 中仍可用（位于 `langchain_core.runnables.history`），适合纯 LCEL 链的轻量场景。但框架主线已改为"检查点 + `thread_id`"：用 LangGraph 图或 `create_agent` 构建的应用，应把 `InMemorySaver` 等检查点后端传给图或智能体，并在 `config` 中携带 `configurable.thread_id`，由运行时统一保存状态（详见第 11 章与第 22 章）。RAG 场景切换到检查点方案后，检索仍需使用改写后的独立查询，历史只服务于理解与连贯表达。

---

## 9.5 RAG系统评估

```mermaid
flowchart TB
    C["RAG 系统评估"]
    C --> M1["Faithfulness 忠实度：声明均可由上下文推导 0-1 越高越好"]
    C --> M2["Answer Relevancy 答案相关性：反向生成问题比对相似度"]
    C --> M3["Context Precision 上下文精确率：相关文档数比总检索数"]
    C --> M4["Context Recall 上下文召回率：已检索相关信息比总相关信息"]
```

<p align="center"><b>图 9-17 RAGAS 四项评估指标</b></p>

### 9.5.1 RAG评估框架

RAG系统的评估需要分别评估检索和生成两个阶段：

| 评估维度 | 评估对象 | 关键指标 | 评估方法 |
|----------|----------|----------|----------|
| 检索质量 | 检索器 | 召回率、精确率、MRR、nDCG | 人工标注+自动计算 |
| 生成质量 | 生成器 | 忠实度、相关性、完整性 | LLM-as-Judge |
| 端到端质量 | 完整RAG | 正确性、有用性 | 人工评估+自动评估 |

**评估数据集的构建**：

```python
# 评估数据集示例
eval_dataset = [
    {
        "question": "LangChain的核心模块有哪些？",
        "ground_truth": "LangChain的核心模块包括Model I/O、Retrieval、Chains、Agents等。",
        "relevant_doc_ids": ["doc_001", "doc_005", "doc_012"],
    },
    {
        "question": "如何使用FAISS创建向量索引？",
        "ground_truth": "使用FAISS.from_documents()方法，传入文档列表和嵌入模型即可创建索引。",
        "relevant_doc_ids": ["doc_003", "doc_008"],
    },
]
```

### 9.5.2 RAGAS评估框架

RAGAS（Retrieval Augmented Generation Assessment）是专门为RAG系统设计的评估框架。

```bash
pip install ragas
```

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from datasets import Dataset

eval_data = {
    "question": [
        "什么是LangChain？",
        "RAG是什么？",
        "如何使用向量数据库？",
    ],
    "answer": [
        "LangChain是一个LLM应用开发框架。",
        "RAG是检索增强生成技术。",
        "使用向量数据库需要先创建索引。",
    ],
    "contexts": [
        ["LangChain是一个用于开发由大语言模型驱动的应用程序的框架。"],
        ["RAG（检索增强生成）通过检索外部知识来增强大模型的生成能力。"],
        ["向量数据库的使用步骤：1.创建集合 2.添加向量 3.检索。"],
    ],
    "ground_truth": [
        "LangChain是一个用于开发由大语言模型驱动的应用程序的框架。",
        "RAG是Retrieval-Augmented Generation的缩写，通过检索增强生成。",
        "使用向量数据库需要创建集合、添加文档向量、执行相似度检索。",
    ],
}

dataset = Dataset.from_dict(eval_data)

result = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
)

print(result)
```

**RAGAS核心指标详解**：

| 指标 | 评估内容 | 计算方式 | 取值范围 | 理想值 |
|------|----------|----------|----------|--------|
| Faithfulness | 回答是否忠实于检索到的上下文 | 将回答拆分为声明，验证每个声明是否可从上下文推导 | 0-1 | 接近1 |
| Answer Relevancy | 回答与问题的相关程度 | 从回答反向生成问题，计算与原问题的相似度 | 0-1 | 接近1 |
| Context Recall | 检索到的上下文是否包含回答所需信息 | 将标准答案拆分为声明，验证每个声明是否在上下文中 | 0-1 | 接近1 |
| Context Precision | 检索到的上下文中相关信息的比例 | 对每个上下文片段判断是否相关，计算精确率 | 0-1 | 接近1 |

**指标与优化方向的对应关系**：

```
Faithfulness低 → 回答出现幻觉 → 强化提示词约束、使用引用追踪
Answer Relevancy低 → 回答偏题 → 优化提示词、调整检索策略
Context Recall低 → 检索不到相关信息 → 查询重写、多查询、增大k值
Context Precision低 → 检索结果噪音多 → 重排序、上下文压缩、元数据过滤
```

### 9.5.3 自定义评估方法

```python
import os

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class RAGEvaluation(BaseModel):
    """RAG回答评估结果"""
    faithfulness: float = Field(description="忠实度评分0-1，回答是否基于上下文")
    relevance: float = Field(description="相关性评分0-1，回答是否与问题相关")
    completeness: float = Field(description="完整性评分0-1，回答是否完整")
    hallucination: bool = Field(description="是否存在幻觉（编造信息）")

def evaluate_rag_answer(question: str, answer: str, context: str) -> RAGEvaluation:
    """使用LLM评估RAG回答质量"""
    chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
    structured_chat = chat.with_structured_output(RAGEvaluation)

    eval_prompt = f"""请评估以下RAG系统的回答质量：

问题: {question}
上下文: {context}
回答: {answer}

请评估：
1. 忠实度：回答是否完全基于上下文信息
2. 相关性：回答是否与问题相关
3. 完整性：回答是否完整地回答了问题
4. 幻觉：回答是否包含上下文中不存在的信息"""

    return structured_chat.invoke(eval_prompt)

eval_result = evaluate_rag_answer(
    question="什么是LangChain？",
    answer="LangChain是一个用于开发由大语言模型驱动的应用程序的框架。",
    context="LangChain是一个用于开发由大语言模型驱动的应用程序的框架，提供了Model I/O、Chains、Agents等核心模块。",
)
print(f"忠实度: {eval_result.faithfulness}")
print(f"相关性: {eval_result.relevance}")
print(f"完整性: {eval_result.completeness}")
print(f"幻觉: {eval_result.hallucination}")
```

### 9.5.4 RAG优化策略总结

| 问题 | 优化策略 | 对应技术 |
|------|----------|----------|
| 检索不到相关文档 | 查询重写、多查询检索 | 9.3.1, 9.3.2 |
| 检索结果不精确 | 重排序、上下文压缩 | 8.5.3, 9.3.4 |
| 回答出现幻觉 | 强化提示词约束、引用追踪 | 9.2.2 |
| 多轮对话理解差 | 历史感知查询重写 | 9.4.2 |
| 切分质量差 | 调整切分策略、父文档检索 | 7.3, 8.4.4 |
| 嵌入模型不匹配 | 更换中文优化模型 | 8.2.2, 8.2.3 |
| 回答不完整 | 增加检索数量、多路召回 | 8.4.4 |
| 上下文窗口溢出 | 上下文压缩、减少k值 | 9.3.4 |

---

![一图看懂：RAG 三阶段与高级检索](../assets/knowledge/ch09-rag.png)

<p align="center"><b>图 9-19 RAG 三阶段与高级检索</b></p>

## 9.6 本章小结与避坑指南

![本章核心要点总结](../assets/figures/fig-9-18.webp)

<p align="center"><b>图 9-18 本章核心要点总结</b></p>

### 核心知识点回顾

| 知识域 | 核心要点 |
|--------|----------|
| RAG原理 | 知识检索与语言生成解耦；解决知识截止、幻觉、私有数据三大问题 |
| 基础RAG | 索引→检索→生成三阶段；提示词设计是隐性决定因素 |
| 高级RAG | 查询重写优化输入；多查询提升召回；自查询自动过滤；上下文压缩精简输出 |
| 对话式RAG | 历史感知查询重写是核心；将依赖上下文的查询转换为独立查询 |
| RAG评估 | RAGAS四指标：忠实度、相关性、上下文召回、上下文精确率 |

### 常见误区与避坑指南
| 误区 | 正确做法 |
|------|----------|
| 直接将用户查询用于检索 | 先进行查询重写，优化检索效果 |
| 只用语义检索 | 生产环境推荐混合检索+重排序 |
| 检索结果直接拼接给LLM | 过长时使用上下文压缩 |
| 不处理多轮对话的上下文 | 使用历史感知查询重写 |
| 不评估RAG系统质量 | 使用RAGAS或自定义方法定期评估 |
| 切分策略一成不变 | 根据评估结果持续优化切分参数 |
| 忽略回答的来源追踪 | 在回答中标注信息来源 |
| 索引构建后不再更新 | 定期增量更新知识库 |
| 所有查询使用相同检索策略 | 根据查询类型选择不同检索方案 |
| 不处理检索为空的情况 | 检索无结果时给出友好提示 |
| 高级技术全部堆叠 | 根据场景选择合适的组合策略 |
