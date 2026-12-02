# 第33章 LLM应用的国际化与多语言

> **章节概述**：在全球化产品中，LLM应用必须能够处理多种语言。然而，不同语言在Token效率、模型能力、嵌入质量、文化语境等方面存在显著差异。本章从多语言场景分析入手，系统讲解多语言RAG的嵌入模型选择、跨语言检索策略、多语言Agent的语言检测与路由，以及提示词管理、翻译质量评估、多语言测试等工程实践。读者将学会构建真正"全球化就绪"的多语言LLM应用。
>
> **前置知识**：第8章（嵌入与向量存储）、第9章（RAG检索增强生成）
>
> **学习目标**：
> 1. 理解多语言LLM的能力差异与选型策略
> 2. 掌握多语言嵌入模型的选择和跨语言检索
> 3. 学会构建语言检测与动态路由系统
> 4. 掌握多语言提示词管理和翻译质量评估方法
>
> **环境与口径**：本章示例基于 LangChain 1.x / LangGraph 1.x，运行环境为 Python 3.13+；代码中的模型名统一从环境变量 `OPENAI_MODEL` 读取（配置见 0.5 节），示例默认省略 `import os` 等导入细节。

---

## 33.1 多语言场景分析

### 33.1.1 全球化产品的语言需求

一个典型的全球化LLM应用需要处理的语言场景远不止"中文翻译成英文"这么简单：

**多语言场景分类**：

| 场景 | 输入语言 | 知识库语言 | 输出语言 | 典型产品 |
|------|---------|-----------|---------|---------|
| **单语言** | 中文 | 中文 | 中文 | 国内企业客服 |
| **翻译型** | 多种语言 | 英文 | 多种语言 | 跨境电商客服 |
| **跨语言检索** | 中文提问 | 英文知识库 | 中文回答 | 国际化知识库 |
| **多语言原生** | 多种语言 | 多种语言 | 用户输入的语言 | 全球化SaaS平台 |
| **混合型** | 中英混杂 | 中英混合 | 对应语言 | 跨国企业内部工具 |

**语言覆盖的优先级**：对于全球化产品，通常不可能同时支持所有语言。合理的覆盖策略是：

```
第一梯队（核心市场）：
  英文 - 全球化基础
  中文 - 规模较大的单一市场
  日文 - 高ARPU市场
  韩文 - 技术发达市场

第二梯队（区域性市场）：
  西班牙语 - 美洲市场
  法语 - 欧洲+非洲市场
  德语 - 欧洲核心市场
  阿拉伯语 - 中东市场

第三梯队（新兴市场）：
  葡萄牙语、俄语、印地语、
  泰语、越南语、印尼语等
```

三个梯队对应的资源投入与处理策略并不相同，如图 33-1 所示：核心市场语言走原生直答并配套完整提示词与术语表；区域语言按模型能力选择原生或翻译管道；低资源语言以翻译管道兜底，提供受限功能集并保留人工校对环节。

```mermaid
flowchart TB
    subgraph L1["第一梯队 核心市场"]
        A1["英文 / 中文 / 日文 / 韩文"]
        A2["原生直答，配套完整提示词与术语表"]
    end
    subgraph L2["第二梯队 区域市场"]
        B1["西语 / 法语 / 德语 / 阿拉伯语"]
        B2["原生或翻译管道，做部分本地化适配"]
    end
    subgraph L3["第三梯队 新兴市场"]
        C1["葡语 / 俄语 / 印地语 / 泰语等"]
        C2["翻译管道兜底，受限功能集加人工校对"]
    end
    L1 --> L2 --> L3
```

<p align="center"><b>图 33-1 语言资源分层与对应策略</b></p>

### 33.1.2 多语言LLM的能力差异

不同语言在不同LLM上的表现差异巨大。这种差异体现在三个方面：

**1. Token效率差异**：同样的文本在不同语言中消耗的Token数量存在明显差异。

```python
"""
第33章 代码示例：不同语言的Token效率对比
"""

import tiktoken

def compare_token_efficiency(texts: dict, encoding: str = "cl100k_base"):
    """
    对比不同语言的Token效率

    参数：
        texts: {语言: 文本} 字典
        encoding: Tokenizer编码方式
    """
    encoder = tiktoken.get_encoding(encoding)

    print(f"{'语言':<10} {'Token数':<10} {'字符数':<10} {'Tokens/字符':<12}")
    print("-" * 42)

    for lang, text in texts.items():
        tokens = len(encoder.encode(text))
        chars = len(text)
        ratio = tokens / chars if chars > 0 else 0
        print(f"{lang:<10} {tokens:<10} {chars:<10} {ratio:<12.3f}")

# 同样是"今天天气很好，我们一起去公园散步吧。"这个意思
texts = {
    "中文": "今天天气很好，我们一起去公园散步吧。",
    "英文": "The weather is nice today. Let's go for a walk in the park.",
    "日文": "今日は天気がいいですね。一緒に公園を散歩しましょう。",
    "韩文": "오늘 날씨가 좋네요. 같이 공원에 산책 갈까요?",
    "德文": "Das Wetter ist heute schön. Lass uns im Park spazieren gehen.",
    "阿拉伯文": "الطقس جميل اليوم. دعنا نذهب للنزهة في الحديقة.",
}

compare_token_efficiency(texts)
```

**2. 模型能力差异**：同一个模型在不同语言上的能力表现（如推理准确性、知识覆盖度）存在差距。

```
模型多语言能力光谱（示意）：

英文能力：    ████████████████████ 100%
中文能力：    ██████████████████   90%  （主流强模型对中文支持良好）
日文能力：    ███████████████      75%
阿拉伯文能力：████████████        60%
泰文能力：    ████████            40%
斯瓦希里文：  █████               25%
```

**3. 知识覆盖差异**：LLM的训练数据中，英文内容占比较高，其次是中文、欧洲语言。这意味着用英文提问时，模型"见过"的相关知识通常更多，回答质量相对较好。

### 33.1.3 翻译 vs 原生多语言

在处理多语言时有两个基本策略：

**策略A：翻译管道（Translate Pipeline）**

```
用户输入(中文) → 翻译成英文 → LLM处理(英文) → 翻译回中文 → 输出(中文)
```

**策略B：原生多语言（Native Multilingual）**

```
用户输入(中文) → LLM直接处理(中文) → 输出(中文)
```

**对比分析**：

| 对比维度 | 翻译管道 | 原生多语言 |
|----------|---------|-----------|
| **质量上限** | 受限于翻译质量 | 受限于模型对该语言的能力 |
| **延迟** | 高（额外两步翻译） | 低 |
| **成本** | 高（额外Token消耗） | 低 |
| **语言覆盖** | 几乎无限（只要有翻译模型） | 受限（只看模型支持的语言） |
| **文化理解** | 差（翻译丢失文化语境） | 好（模型在该语言训练数据中学到文化知识） |
| **维护复杂度** | 高（需要管理翻译服务） | 低 |

**选择原则**：

```
如果模型在目标语言上能力足够强（如主流强模型在中文、日文、法文上）
→ 使用原生多语言（策略B）

如果模型在目标语言上能力弱（如低资源语言）
→ 使用翻译管道（策略A），先翻译成英文处理

混合策略（推荐）：
1. 检测输入语言
2. 如果语言在"强能力列表"中，走原生路径
3. 否则走翻译管道
```

---

## 33.2 多语言RAG

多语言RAG比单语言RAG复杂得多，核心挑战在于"跨语言语义对齐"——中文的查询与英文的文档在向量空间中如何匹配。

### 33.2.1 多语言嵌入模型选择

嵌入模型是多语言RAG的基础。一个好的多语言嵌入模型应该能够将不同语言的语义映射到同一个向量空间。

**主流多语言嵌入模型对比**：

| 模型 | 维度 | 支持语言数 | 中文效果 | 平均性能 | 特点 |
|------|------|-----------|---------|---------|------|
| **text-embedding-3-small** | 512/1536 | 多语言 | 强 | 强 | OpenAI闭源，综合表现均衡 |
| **text-embedding-3-large** | 256/1024/3072 | 多语言 | 强 | 强 | 维度可调，灵活 |
| **bge-m3** | 1024 | 多语言 | 强 | 强 | BAAI开源，多语言表现突出 |
| **jina-embeddings-v3** | 1024 | 多语言 | 较强 | 较强 | 任务特定编码 |
| **multilingual-e5-large** | 1024 | 多语言 | 较强 | 较强 | 微软开源 |
| **m3e-base** | 768 | 仅中文 | 较强 | 中等 | 中文专用，轻量 |
| **GTE-Qwen2** | 1024/1792 | 多语言 | 强 | 较强 | 阿里开源，中文表现突出 |

**选择建议**：

```
高优先级场景：text-embedding-3-large（3072维）
中文为主+多语言：bge-m3 或 GTE-Qwen2
开源优先：bge-m3（综合性能较好的开源多语言模型）
成本敏感：text-embedding-3-small（性价比相对较好）
```

**多语言嵌入性能测试代码**：

```python
"""
第33章 代码示例：多语言嵌入模型性能对比
"""

from typing import List, Dict
import numpy as np

class MultilingualEmbeddingBenchmark:
    """
    多语言嵌入模型基准测试

    测试跨语言语义检索的准确性
    """

    def __init__(self, embedder):
        """
        参数：
            embedder: 实现了 embed_query(text) -> List[float] 的对象
        """
        self.embedder = embedder

    def cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        """余弦相似度"""
        a, b = np.array(v1), np.array(v2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def test_cross_lingual_retrieval(
        self,
        queries: Dict[str, str],      # {语言: 查询文本}
        documents: Dict[str, List[str]]  # {语言: [文档列表]}
    ) -> Dict:
        """
        测试跨语言检索准确性

        理想情况下，"苹果好吃"（中文查询）应该匹配 "Apple is delicious"（英文文档）
        """
        results = {}

        for query_lang, query in queries.items():
            query_emb = self.embedder.embed_query(query)

            for doc_lang, doc_list in documents.items():
                match_scores = []
                for doc in doc_list:
                    doc_emb = self.embedder.embed_query(doc)
                    score = self.cosine_similarity(query_emb, doc_emb)
                    match_scores.append(score)

                avg_score = np.mean(match_scores)
                key = f"{query_lang}→{doc_lang}"
                results[key] = round(float(avg_score), 4)

        return results

# 使用示例
def demo_benchmark():
    """
    注意：实际使用时需要初始化嵌入模型
    """
    from langchain_openai import OpenAIEmbeddings

    # 初始化嵌入模型
    embedder = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL"))

    benchmark = MultilingualEmbeddingBenchmark(embedder)

    # 测试数据：不同语言的语义相似查询
    queries = {
        "中文": "苹果是一种健康的水果",
        "英文": "Apple is a healthy fruit",
        "日文": "リンゴは健康的な果物です",
    }

    documents = {
        "中文": ["苹果富含维生素C", "每天吃一个苹果有益健康", "苹果有很多品种"],
        "英文": ["Apples are rich in vitamin C", "An apple a day keeps the doctor away"],
        "日文": ["リンゴにはビタミンCが豊富", "1日1個のリンゴは健康に良い"],
    }

    results = benchmark.test_cross_lingual_retrieval(queries, documents)

    print("跨语言检索相似度矩阵：")
    print(f"{'查询\\文档':<20}", end="")
    for lang in documents.keys():
        print(f"{lang:<20}", end="")
    print()
    print("-" * 80)

    for query_lang in queries.keys():
        print(f"{query_lang:<20}", end="")
        for doc_lang in documents.keys():
            score = results.get(f"{query_lang}→{doc_lang}", 0)
            bar = "█" * int(score * 20)
            print(f"{score:.3f} {bar:<16}", end="")
        print()

    # 理想情况：对角线（同语言）得分最高
    # 次理想：不同语言但语义相似的查询-文档对得分接近同语言

if __name__ == "__main__":
    demo_benchmark()
```

### 33.2.2 跨语言检索策略

跨语言检索有三种主流策略：

**策略1：翻译检索（Translate-Retrieve）**

```
中文查询 → 翻译为英文 → 用英文检索英文知识库 → 返回结果
优点：不依赖多语言嵌入模型
缺点：翻译质量直接影响检索效果，增加延迟
```

**策略2：多语言嵌入（Multilingual Embed）**

```
中文查询 → 多语言嵌入模型 → 在（中英文都索引的）向量库中检索 → 返回结果
优点：零翻译延迟，端到端统一
缺点：依赖多语言嵌入模型的质量
```

**策略3：混合检索（Hybrid）**

```
中文查询 → 同时执行：
  1. 翻译为英文 → 英文检索
  2. 多语言嵌入 → 跨语言检索
→ 融合两个检索结果
优点：召回率最高
缺点：成本与延迟通常较高
```

**三种策略的对比**：

| 维度 | 翻译检索 | 多语言嵌入 | 混合检索 |
|------|---------|-----------|---------|
| 检索延迟 | 高（+翻译时间） | 低 | 最高 |
| 检索成本 | 高（+翻译费用） | 低 | 最高 |
| 召回率 | 中（翻译损失） | 高（取决于模型） | 最高 |
| 实现复杂度 | 低 | 中 | 高 |
| 推荐场景 | 低资源语言 | 主流语言 | 高精度需求 |

### 33.2.3 多语言文档处理管道

一个完整的跨语言RAG管道需要处理多语言文档的索引和检索：

```python
"""
第33章 代码示例：多语言文档处理管道
"""

from typing import List, Dict, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

class MultilingualDocProcessor:
    """
    多语言文档处理器

    支持多语言文档的索引、检索和跨语言查询
    """

    def __init__(
        self,
        embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL"),
        chunk_size: int = 512,
        chunk_overlap: int = 50
    ):
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # 支持中文、英文、日文等多语言的切分
            separators=["\n\n", "\n", "。", ".", "！", "？", " ", ""]
        )
        self.vector_store: Optional[FAISS] = None
        self.doc_count = 0

    def add_documents(
        self,
        texts: List[str],
        language: str,
        metadata: Optional[Dict] = None
    ):
        """
        添加一种语言的文档到向量库

        参数：
            texts: 文档文本列表
            language: 语言代码（zh, en, ja, ko, ...）
            metadata: 额外的元数据
        """
        docs = []
        base_meta = {"language": language, **(metadata or {})}

        for text in texts:
            chunks = self.text_splitter.split_text(text)
            for chunk in chunks:
                doc = Document(
                    page_content=chunk,
                    metadata=base_meta
                )
                docs.append(doc)

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(docs, self.embeddings)
        else:
            self.vector_store.add_documents(docs)

        self.doc_count += len(texts)
        print(f"已添加 {len(texts)} 篇 {language} 文档（{len(docs)} 个分块）")

    def search(
        self,
        query: str,
        k: int = 5,
        language_filter: Optional[str] = None
    ) -> List[Document]:
        """
        跨语言检索

        参数：
            query: 查询文本（可以是任意语言）
            k: 返回结果数
            language_filter: 可选的语言过滤

        返回：
            List[Document]: 检索结果
        """
        if self.vector_store is None:
            raise ValueError("向量库为空，请先添加文档")

        if language_filter:
            # 带语言过滤的检索
            retriever = self.vector_store.as_retriever(
                search_kwargs={
                    "k": k * 2,
                    "filter": {"language": language_filter}
                }
            )
        else:
            retriever = self.vector_store.as_retriever(
                search_kwargs={"k": k}
            )

        results = retriever.invoke(query)

        return results[:k]

    def cross_lingual_search(
        self,
        query: str,
        query_language: str,
        k: int = 5
    ) -> Dict[str, List[Document]]:
        """
        跨语言查询（按语言分组返回结果）

        参数：
            query: 查询文本
            query_language: 查询语言
            k: 每种语言返回的结果数

        返回：
            dict: {语言: [文档列表]}
        """
        all_results = self.search(query, k=k * 3)

        # 按语言分组
        grouped = {}
        for doc in all_results:
            lang = doc.metadata.get("language", "unknown")
            if lang not in grouped:
                grouped[lang] = []
            if len(grouped[lang]) < k:
                grouped[lang].append(doc)

        return grouped

# 使用示例
def demo_multi_lang_rag():
    processor = MultilingualDocProcessor()

    # 添加中文文档
    processor.add_documents([
        "人工智能（AI）是计算机科学的一个分支，致力于创建能够模拟人类智能的系统。",
        "机器学习是AI的核心子领域，通过数据训练模型来做出预测或决策。",
        "深度学习使用多层神经网络，在图像识别和自然语言处理方面表现优异。",
    ], language="zh")

    # 添加英文文档
    processor.add_documents([
        "Artificial Intelligence (AI) is a branch of computer science that creates systems "
        "capable of simulating human intelligence.",
        "Machine learning is a core subfield of AI that trains models on data to make "
        "predictions or decisions.",
        "Deep learning uses multi-layer neural networks and excels in image recognition "
        "and natural language processing.",
    ], language="en")

    # 测试跨语言检索
    queries = [
        ("什么是深度学习？", "zh"),
        ("What is deep learning?", "en"),
        ("深層学習とは何ですか？", "ja"),  # 日文提问，看能否匹配到中英文文档
    ]

    print("跨语言RAG检索测试")
    print("=" * 60)

    for query, lang in queries:
        print(f"\n查询（{lang}）：{query}")
        results = processor.cross_lingual_search(query, lang, k=2)

        for result_lang, docs in results.items():
            print(f"\n匹配到 {result_lang} 文档：")
            for i, doc in enumerate(docs, 1):
                print(f"{i}. {doc.page_content[:100]}...")

if __name__ == "__main__":
    demo_multi_lang_rag()
```

---

## 33.3 多语言Agent

Agent系统在多语言场景下需要额外处理三个问题：语言检测与路由、多语言工具描述、文化适配。完整的多语言处理管线如图 33-2 所示：先检测输入语言，再按语言能力路由到原生直答或翻译管道，回答生成后经过术语一致性校验与多语言质量评估，最终返回用户。

```mermaid
flowchart TB
    Q["用户输入"] --> D["语言检测"]
    D --> R{"路由判断"}
    R -->|"强资源语言"| N["原生直答"]
    R -->|"能力不足语言"| T["翻译管道"]
    T --> E["翻译回目标语言"]
    N --> G["生成回答"]
    E --> G
    G --> K["术语一致性校验"]
    K --> A["多语言质量评估"]
    A --> O["返回用户"]
```

<p align="center"><b>图 33-2 多语言处理管线</b></p>

### 33.3.1 语言检测与路由

多语言Agent的首要任务是检测用户输入的语言，并根据语言切换到对应的处理流程：

```python
"""
第33章 代码示例：多语言Agent的语言检测与路由
"""

from typing import Dict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

class LanguageDetector:
    """
    语言检测器

    检测用户输入的语言，并提取相关信息
    """

    def __init__(self):
        self.detector = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)

        self.detect_prompt = ChatPromptTemplate.from_messages([
            ("system", "检测以下文本的语言。输出ISO 639-1语言代码和置信度。\n"
                       "格式：{language_code}|{confidence}\n"
                       "例如：zh|0.98, en|0.95, ja|0.92, ko|0.90"),
            ("human", "{text}")
        ])

        self.chain = self.detect_prompt | self.detector | StrOutputParser()

    async def detect(self, text: str) -> Dict:
        """
        检测文本的语言

        返回：
            dict: {"language": "zh", "code": "zh", "confidence": 0.98, "name": "中文"}
        """
        result = await self.chain.ainvoke({"text": text})

        try:
            code, confidence = result.strip().split("|")
            confidence = float(confidence)
        except (ValueError, AttributeError):
            code, confidence = "en", 0.5

        language_names = {
            "zh": "中文", "en": "英文", "ja": "日文", "ko": "韩文",
            "fr": "法文", "de": "德文", "es": "西班牙文", "ar": "阿拉伯文",
            "pt": "葡萄牙文", "ru": "俄文", "th": "泰文", "vi": "越南文",
        }

        return {
            "code": code,
            "name": language_names.get(code, code),
            "confidence": confidence
        }

class MultilingualAgent:
    """
    多语言Agent

    根据用户输入的语言自动切换处理流程
    """

    def __init__(self):
        self.detector = LanguageDetector()

        # 不同语言的系统提示词
        self.system_prompts = {
            "zh": "你是一个智能助手，请用中文回答用户的问题。",
            "en": "You are an intelligent assistant. Answer the user's questions in English.",
            "ja": "あなたはインテリジェントアシスタントです。ユーザーの質問に日本語で答えてください。",
            "ko": "당신은 지능형 어시스턴트입니다. 사용자의 질문에 한국어로 답변해주세요.",
        }

        self.default_prompt = "You are an intelligent assistant. Answer in the user's language."

    def get_system_prompt(self, lang_code: str) -> str:
        """获取对应语言的系统提示词"""
        return self.system_prompts.get(lang_code, self.default_prompt)

    async def process(self, user_input: str) -> Dict:
        """
        处理用户输入

        返回：
            dict: {"detected_language": ..., "response": ...}
        """
        # 1. 检测语言
        lang_info = await self.detector.detect(user_input)
        print(f"检测到语言：{lang_info['name']}（置信度：{lang_info['confidence']:.0%}）")

        # 2. 获取对应语言的系统提示词
        system_prompt = self.get_system_prompt(lang_info["code"])

        # 3. 用对应语言的提示词调用模型
        llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.3)
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", user_input)
        ])
        chain = prompt | llm | StrOutputParser()
        response = await chain.ainvoke({})

        return {
            "detected_language": lang_info,
            "response": response
        }

# 使用示例
async def demo_multilingual_agent():
    agent = MultilingualAgent()

    test_inputs = [
        "你好，请问今天天气怎么样？",
        "Hello, what's the weather like today?",
        "こんにちは、今日の天気はどうですか？",
        "안녕하세요, 오늘 날씨가 어떤가요?"
    ]

    for text in test_inputs:
        print(f"\n{'='*60}")
        result = await agent.process(text)
        print(f"回答：{result['response'][:200]}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(demo_multilingual_agent())
```

**语言误判的代价**：语言检测不是一个可忽略的前置步骤。一旦语种判错，后续的系统提示词、术语表、检索知识库与输出语种会整体错位——例如把泰语误判为老挝语，或把中英混杂句判为纯英文，回答的术语与语气都会偏离用户预期。邻近语言（泰语与老挝语、挪威语与丹麦语）、短文本、纯代码或符号输入、混合语是主要歧义来源。工程上应输出检测置信度并设置阈值：低于阈值时不强行路由，而是保留原文进入通用多语言提示词，或转人工复核；检测结果本身也要写入追踪日志，便于事后回放与修正。

**低资源语言策略**：对模型能力较弱的低资源语言，不建议直接原生生成。稳妥路径是先翻译为模型能力较强的中间语言处理，再译回目标语言；同时收缩功能范围（先覆盖问答与摘要，暂缓复杂推理与工具调用），关键输出保留人工校对。术语表与示例语料应优先向低资源语言倾斜，避免把高资源语言上的提示词经验直接照搬。

如图 33-3 所示，从语言检测到最终返回，每一层都应有明确的回退出口：置信度不足走通用兜底，模型能力不足走翻译管道，翻译质量不达标则降级为受限答复或转人工，而不是把低质量结果直接返回用户。

```mermaid
flowchart TD
    D["语言检测"] --> C{"置信度达标?"}
    C -->|"是"| R["按语种路由"]
    C -->|"否"| F1["保留原文，进入通用多语言提示词"]
    R --> M{"模型该语言能力达标?"}
    M -->|"是"| N["原生生成"]
    M -->|"否"| T["翻译为中间语言处理后译回"]
    T --> G{"翻译质量达标?"}
    G -->|"是"| O["返回用户"]
    G -->|"否"| F2["降级为受限答复或转人工"]
    F1 --> F2
    N --> O
```

<p align="center"><b>图 33-3 多语言回退降级路径</b></p>

### 33.3.2 多语言工具描述

在Agent系统中，工具的描述（Tool Description）需要翻译成用户的母语，否则模型无法理解工具的用途。例如，一个天气查询工具的英文描述是"Get weather for a city"，在中文Agent中需要改为"获取指定城市的天气信息"。

**多语言工具描述的管理策略**：

```python
"""
第33章 代码示例：多语言工具描述管理
"""

from typing import Dict, List, Optional
from langchain_core.tools import tool

class MultilingualToolRegistry:
    """
    多语言工具注册中心

    管理工具的多语言描述，根据语言自动切换描述文本
    """

    def __init__(self):
        # 工具描述库
        self._tools: Dict[str, Dict[str, str]] = {}

    def register(
        self,
        tool_name: str,
        descriptions: Dict[str, str]
    ):
        """
        注册一个工具的多语言描述

        参数：
            tool_name: 工具名称
            descriptions: {语言代码: 描述文本}
        """
        self._tools[tool_name] = descriptions

    def get_tool(self, tool_name: str, language: str = "en") -> str:
        """获取指定语言的工具描述"""
        descriptions = self._tools.get(tool_name, {})
        return descriptions.get(
            language,
            descriptions.get("en", f"[{tool_name}] 描述未翻译")
        )

    def get_all_tools(self, language: str = "en") -> List[str]:
        """获取当前语言的所有工具描述"""
        tools = []
        for name, descs in self._tools.items():
            desc = descs.get(language, descs.get("en", ""))
            tools.append(f"{name}: {desc}")
        return tools

# 注册多语言工具描述
registry = MultilingualToolRegistry()

registry.register("get_weather", {
    "zh": "获取指定城市的当前天气信息，包括温度、湿度、天气状况等",
    "en": "Get current weather information for a specified city, including temperature, humidity, conditions",
    "ja": "指定された都市の現在の天気情報を取得します。気温、湿度、天気状況を含みます",
    "ko": "지정된 도시의 현재 날씨 정보를 가져옵니다. 온도, 습도, 날씨 상태 포함",
})

registry.register("search_knowledge", {
    "zh": "在知识库中搜索与用户问题相关的信息",
    "en": "Search the knowledge base for information related to the user's question",
    "ja": "ナレッジベースからユーザーの質問に関連する情報を検索します",
})

registry.register("send_email", {
    "zh": "发送电子邮件到指定的收件人",
    "en": "Send an email to a specified recipient",
})

# 使用示例
def demo_tool_descriptions():
    for lang in ["zh", "en", "ja"]:
        print(f"\n {lang.upper()} 工具列表：")
        for tool in registry.get_all_tools(lang):
            print(f"- {tool}")

if __name__ == "__main__":
    demo_tool_descriptions()
```

### 33.3.3 文化适配与本地化

**文化适配（Cultural Adaptation）** 是多语言Agent中容易被忽视的环节。不同文化背景下，同样的话语可能有完全不同的含义。

**需要文化适配的场景**：

| 场景 | 中文文化 | 英文文化 | 日文文化 |
|------|---------|---------|---------|
| **称呼** | "王总""张经理" | "Mr. Wang""John" | "山田様""田中さん" |
| **时间表达** | "上周三" | "last Wednesday" | "先週の水曜日" |
| **礼貌程度** | 正式但不浮夸 | 友好但保持专业 | 高度礼貌、敬语体系 |
| **否定表达** | "可能不太方便" | "I'm afraid I can't" | "少々難しいかもしれません" |
| **数字格式** | 123,456.78 | 123,456.78 | 123,456.78（但金融用漢数字） |
| **日期格式** | 2026年1月15日 | January 15, 2026 | 2026年1月15日 |

除语言与语用习惯外，跨地区部署还需要处理**合规与口径差异**：不同法域对数据留存、用户告知、敏感内容边界有不同要求；计量单位、货币口径、法律与医疗表述的免责声明也不能直接翻译照搬。这些差异通常沉淀为按地区配置的提示词片段、术语表与内容过滤策略，而不是在输出阶段临时补救。

**文化适配的实现**：

```python
"""
第33章 代码示例：文化适配层
"""

from typing import Dict, Optional
from datetime import datetime

class CulturalAdapter:
    """
    文化适配器

    根据目标语言/地区调整输出的格式和语气
    """

    LOCALE_CONFIG = {
        "zh-CN": {
            "date_format": "%Y年%m月%d日",
            "time_format": "%H:%M",
            "number_format": {"decimal": ".", "group": ","},
            "politeness_level": "moderate",
            "greeting": "您好",
            "farewell": "祝您生活愉快",
        },
        "en-US": {
            "date_format": "%B %d, %Y",
            "time_format": "%I:%M %p",
            "number_format": {"decimal": ".", "group": ","},
            "politeness_level": "friendly",
            "greeting": "Hello",
            "farewell": "Have a great day",
        },
        "ja-JP": {
            "date_format": "%Y年%m月%d日",
            "time_format": "%H:%M",
            "number_format": {"decimal": ".", "group": ","},
            "politeness_level": "high",
            "greeting": "お世話になっております",
            "farewell": "今後ともよろしくお願いいたします",
        },
    }

    def __init__(self, locale: str = "zh-CN"):
        self.config = self.LOCALE_CONFIG.get(locale, self.LOCALE_CONFIG["en-US"])

    def format_date(self, dt: Optional[datetime] = None) -> str:
        """格式化日期"""
        if dt is None:
            dt = datetime.now()
        return dt.strftime(self.config["date_format"])

    def format_number(self, number: float) -> str:
        """格式化数字"""
        cfg = self.config["number_format"]
        # 简化实现，实际应使用 locale.format
        return f"{number:,.2f}".replace(",", cfg["group"])

    def get_greeting(self) -> str:
        """获取问候语"""
        return self.config["greeting"]

    def get_farewell(self) -> str:
        """获取告别语"""
        return self.config["farewell"]

    def adapt_tone(self, text: str) -> str:
        """调整语气（实际应用中需要更复杂的实现）"""
        level = self.config["politeness_level"]
        if level == "high":
            # 添加敬语表达
            text = text.replace("请", "お願いいたします")
            # 简化示例，实际需要真正的翻译和本地化
        return text

# 使用示例
def demo_cultural_adapter():
    for locale in ["zh-CN", "en-US", "ja-JP"]:
        adapter = CulturalAdapter(locale)
        print(f"\n{locale}:")
        print(f"{adapter.get_greeting()}！")
        print(f"今天日期：{adapter.format_date()}")
        print(f"价格：${adapter.format_number(1234.56)}")
        print(f"{adapter.get_farewell()}！")

if __name__ == "__main__":
    demo_cultural_adapter()
```

**文化之外的合规与口径差异**：本地化不只是翻译。不同地区对数据隐私、内容口径、推荐披露的要求并不相同：用户数据的采集与留存需符合当地法规；面向部分市场的回答需要标注 AI 生成，规避受监管领域的直接建议；币种、计量单位、法律引用必须按当地版本处理；敏感话题的处理口径应在提示词与路由层固化，而不是依赖模型临场判断。这些差异应沉淀为 locale 配置与合规规则，并在多语言测试清单中逐项覆盖。

---

## 33.4 工程实践

### 33.4.1 多语言提示词管理

多语言提示词管理是全球化LLM应用的基础设施。以下是推荐的工程化方案：

**提示词目录结构**：

```
prompts/
├── en/                      # 英文提示词
│   ├── system/              # 系统提示词
│   │   ├── assistant.prompt
│   │   └── translator.prompt
│   ├── task/                # 任务提示词
│   │   ├── summarize.prompt
│   │   └── qa.prompt
│   └── fewshot/             # Few-shot示例
│       └── examples.json
├── zh-CN/                   # 中文提示词
│   ├── system/
│   ├── task/
│   └── fewshot/
├── ja-JP/                   # 日文提示词
│   └── ...
└── template/                # 模板变量
    └── variables.json
```

**多语言提示词加载器**：

```python
"""
第33章 代码示例：多语言提示词管理
"""

import json
from pathlib import Path
from typing import Dict, Optional
from langchain_core.prompts import PromptTemplate

class MultilingualPromptManager:
    """
    多语言提示词管理器

    加载和管理不同语言的提示词模板
    """

    def __init__(self, base_dir: str = "prompts"):
        self.base_dir = Path(base_dir)
        self.cache: Dict[str, PromptTemplate] = {}

    def load_prompt(
        self,
        task: str,
        language: str = "en",
        variant: str = "default"
    ) -> PromptTemplate:
        """
        加载指定语言的任务提示词

        参数：
            task: 任务名称（如 "qa", "summarize"）
            language: 语言代码（en, zh-CN, ja-JP, ...）
            variant: 变体名称

        返回：
            PromptTemplate: 提示词模板
        """
        cache_key = f"{language}/{task}/{variant}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        # 尝试加载指定语言和变体的提示词
        path = self.base_dir / language / "task" / f"{task}.prompt"
        if not path.exists():
            # 回退到英文
            path = self.base_dir / "en" / "task" / f"{task}.prompt"

        template = PromptTemplate.from_file(str(path), encoding="utf-8")
        self.cache[cache_key] = template
        return template

    def load_system_prompt(
        self,
        language: str = "en",
        persona: str = "assistant"
    ) -> str:
        """加载系统提示词"""
        path = self.base_dir / language / "system" / f"{persona}.prompt"
        if not path.exists():
            path = self.base_dir / "en" / "system" / f"{persona}.prompt"

        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def list_available_languages(self) -> list:
        """列出可用的语言"""
        return sorted([
            d.name for d in self.base_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ])

# 使用示例
def demo_prompt_manager():
    # manager = MultilingualPromptManager("prompts")
    # system_prompt = manager.load_system_prompt("zh-CN", "assistant")
    # qa_prompt = manager.load_prompt("qa", "zh-CN", "detailed")
    # print(f"可用语言: {manager.list_available_languages()}")
    print("多语言提示词管理器已就绪")
    print("目录结构：prompts/{lang}/{task}/{variant}.prompt")

if __name__ == "__main__":
    demo_prompt_manager()
```

**跨语言术语一致性**：多语言应用中，同一概念在不同语言里必须使用统一译法，否则同一产品功能会在不同对话中出现多种叫法，检索与用户理解都会受损。工程上应维护一份术语表（语言对到标准译法的映射，含禁用译法与不译词），并在三个位置落地：提示词中注入对应语种的术语约束；检索侧把产品名、缩写作为不可拆分的检索项；输出侧做术语回查，发现偏差时替换或标注。产品名、专有缩写、行业代号通常保持原文不译，不应交给模型临场决定。

### 33.4.2 翻译质量评估

在多语言LLM应用中，翻译质量直接决定了最终的用户体验。以下是翻译质量的评估方法：

**自动评估指标**：

| 指标 | 类型 | 范围 | 含义 | 是否需要参考译文 |
|------|------|------|------|----------------|
| **BLEU** | n-gram匹配 | 0~100 | 与参考译文的n-gram重合度 | 是 |
| **COMET** | 神经评估 | 0~1 | 基于跨语言的语义相似度 | 是 |
| **chrF** | 字符n-gram | 0~100 | 对形态丰富语言更友好 | 是 |
| **TER** | 编辑距离 | 0~100 | 需要多少编辑才能变成参考译文 | 是 |
| **SEScore** | 无参考评估 | 0~1 | 不需要参考译文的源端评估 | 否 |

### 33.4.3 多语言应用的测试策略

多语言测试的复杂度是单语言测试的N倍（N=语言数量）。以下是推荐的测试策略：

**测试金字塔**：

```
             ╱ 人工评估 ╲           ← 每个语言每个版本抽检
           ╱   端到端测试   ╲         ← 每个语言的关键路径
         ╱    集成测试       ╲       ← 跨语言检索匹配测试
       ╱     单元测试          ╲     ← 语言检测、翻译模块
```

**多语言测试清单**：

```
· 语言检测
  - [ ] 正确检测所有支持的语言
  - [ ] 中英文混杂输入正确检测
  - [ ] 短文本（1~2个词）的语言检测
  - [ ] 空输入/纯符号输入的兜底处理

· 提示词覆盖
  - [ ] 所有任务都有对应语言的提示词
  - [ ] 缺失语言时的回退机制正常工作
  - [ ] 模板变量在不同语言中的正确替换

· 跨语言检索
  - [ ] 中文查询能检索到英文文档
  - [ ] 多语言嵌入模型的相似度得分在合理范围
  - [ ] 低资源语言的检索回退策略

· 文化适配
  - [ ] 日期格式正确
  - [ ] 数字格式正确
  - [ ] 称呼和礼貌程度符合当地习惯
  - [ ] 没有文化敏感的表述问题

· 性能
  - [ ] 翻译环节的延迟在可接受范围
  - [ ] 多语言RAG的检索延迟不显著高于单语言
  - [ ] 语言检测的开销在合理范围内
```

---

## 33.5 本章小结

国际化与多语言不是"给提示词加个翻译"那么简单，而是贯穿RAG、Agent、提示词管理、测试策略全链路的系统工程。本章从语言能力差异出发，深入讲解了多语言嵌入模型的选择、跨语言检索策略、多语言Agent的语言路由与工具描述，以及文化适配和工程化实践。

**核心要点回顾**：

| 主题 | 关键内容 |
|------|----------|
| **语言能力差异** | Token效率存在明显差异；模型能力从英文→中文→低资源语言递减 |
| **翻译vs原生** | 主流语言用原生多语言，低资源语言用翻译管道，混合策略最推荐 |
| **多语言嵌入** | bge-m3（开源表现较好）、text-embedding-3系列（闭源表现均衡） |
| **跨语言检索** | 翻译检索（简单但慢）、多语言嵌入（快但依赖模型）、混合（效果较全但成本较高） |
| **多语言Agent** | 语言检测→语言路由→多语言工具描述→文化适配 |
| **工程实践** | 提示词目录结构化、翻译质量评估（BLEU/COMET）、多维度测试 |

---

## 33.6 常见误区与避坑指南

| 误区 | 正确做法 |
|------|----------|
| 主流强模型对所有语言的能力都一样 | 主流强模型在不同语言上有显著的能力差异；英文相对较好，中文次之，日文/阿拉伯文再次之；不要假设多语言表现一致 |
| 有了text-embedding-3-large就不需要独立的多语言模型 | 虽然text-embedding-3系列多语言能力强，但中文场景下bge-m3或GTE-Qwen2的跨语言检索准确率更高 |
| 多语言=翻译+替换语言标签 | 多语言不仅仅是翻译，还需要文化适配（日期格式、数字格式、礼貌程度、敬语体系） |
| 语言检测用简单规则（如字符范围）就够了 | 简单规则对"纯中文""纯英文"有效，但对中英混杂、拼音、缩写等场景失效；建议用模型检测 |
| 翻译管道的质量不影响最终效果 | 翻译管道中"翻译损失"是多阶段误差的主要来源；如果翻译质量不过关，最终效果会比直接用弱模型还差 |
| 所有语言使用相同的chunk_size | 不同语言的Token效率不同，相同的chunk_size在中文中可能包含更多语义信息；建议按语言的Token效率调整chunk_size |
