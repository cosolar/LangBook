# 第7章 数据与文档处理：Document体系

> **章节概述**：Document体系是LangChain数据处理的基础设施，也是RAG应用的数据管道起点。数据质量决定上限，模型能力决定下限——再强大的模型，喂入垃圾数据也只能产出垃圾结果。本章不满足于罗列API，而是从**数据流设计**的视角，系统讲解Document数据模型的设计哲学、文档加载器的内部机制与选型策略、文本切分的理论基础与工程实践、文档处理管道的架构设计，以及生产级数据管道的构建方法。
>
> **前置知识**：第5章 Model I/O（理解LangChain基础用法）
>
> **学习目标**：
> - 理解Document数据模型的设计哲学，掌握元数据驱动的检索过滤
> - 熟练使用各类文档加载器，理解其内部机制与适用边界
> - 深入理解文本切分的理论基础，能根据场景设计最优切分方案
> - 掌握文档处理管道的架构设计，实现过滤、翻译、去重、增强等操作
> - 能够构建生产级的数据摄入管道

```mermaid
flowchart LR
    A1["数据源接入"] --> A2["统一 BaseLoader 接口适配各格式"]
    A2 --> B1["Document 统一模型"]
    B1 --> B2["page_content 加 metadata 统一抽象"]
    B2 --> C1["智能切分"]
    C1 --> C2["RecursiveCharacterTextSplitter 自然边界切分"]
    C2 --> D1["质量清洗"]
    D1 --> D2["去空白 去重 过滤短文档"]
    D2 --> E1["元数据增强"]
    E1 --> E2["LLM 提取关键词 分类 摘要"]
    E2 --> F1["向量存储"]
    F1 --> F2["向量化入库 支持语义与混合检索"]
```

<p align="center"><b>图 07-1 数据处理管道全景</b></p>

---

## 7.1 Document数据结构详解

```mermaid
flowchart TB
    subgraph L1["上层业务逻辑：只依赖 Document 接口"]
        U1["检索器"] --- U2["生成器"] --- U3["切分器"] --- U4["向量化"]
    end
    subgraph L2["Document 统一模型"]
        M1["page_content：文档文本内容"]
        M2["metadata：元数据字典"]
        M3["id：唯一标识符"]
    end
    subgraph L3["数据源适配层"]
        D1["PDF Loader"] --- D2["Web Loader"] --- D3["CSV Loader"] --- D4["Database Loader"] --- D5["API Loader"] --- D6["Code Loader"]
    end
    L1 --> L2 --> L3
```

<p align="center"><b>图 07-2 Document 统一数据模型</b></p>

### 7.1.1 为什么需要统一的Document模型

在构建LLM应用时，数据来源极其多样：PDF文档、网页、数据库记录、API响应、代码文件……如果每种数据源都使用不同的数据结构，上层代码将陷入"适配器地狱"。

Document模型的核心价值是**统一抽象**：无论数据来源如何，上层代码（检索器、生成器、切分器）只需要处理一种数据结构。

```
┌─────────────────────────────────────────────────────────────┐
│                    上层业务逻辑                               │
│         检索器 / 生成器 / 切分器 / 向量化                     │
│                 只依赖Document接口                            │
└───────────────────────┬─────────────────────────────────────┘
                        │ 统一接口
┌───────────────────────▼─────────────────────────────────────┐
│                  Document统一模型                              │
│         page_content: str    metadata: dict                  │
└──┬──────┬──────┬──────┬──────┬──────┬──────┬────────────────┘
   │      │      │      │      │      │      │
 PDF    Web   CSV   DB    API   Code  Custom
Loader  Loader Loader Loader Loader Loader Loader
```

这与软件工程中的**依赖倒置原则**（DIP）一脉相承：上层模块不依赖下层模块的具体实现，而是依赖于抽象（Document接口）。

### 7.1.2 Document类的page_content与metadata

Document是LangChain中表示单个文档片段的核心数据结构：

```python
from langchain_core.documents import Document

doc = Document(
    page_content="LangChain是一个用于开发由大语言模型驱动的应用程序的框架。",
    metadata={
        "source": "https://langchain.com",
        "author": "LangChain Team",
        "page": 1,
        "language": "zh",
    }
)

print(doc.page_content)
print(doc.metadata)
print(doc.id)
```

**page_content**：文档的文本内容，是后续嵌入和检索的基础。所有文档加载器的输出都是Document列表，每个Document的page_content包含一段文本。

**metadata**：文档的元数据，是一个字典，用于存储与文档内容相关的上下文信息。元数据在检索时可以用于过滤、排序和溯源。

**id**：文档的唯一标识符，可选字段。在去重和引用时有用。

### 7.1.3 元数据的设计哲学：从"附加信息"到"检索利器"

很多开发者将metadata视为"锦上添花"的附加信息，这是严重的误解。在成熟的RAG系统中，**元数据是检索质量的倍增器**。元数据在检索过滤链路中的位置如图 07-3 所示。

```mermaid
flowchart LR
    A["原始文档"] --> B["提取元数据：来源/时间/分类/页码"]
    B --> C["向量与元数据一并入库"]
    C --> D["检索时先按元数据过滤"]
    D --> E["在缩小范围内做向量相似度召回"]
```

<p align="center"><b>图 07-3 元数据在检索过滤中的作用</b></p>
<p align="center">元数据随文档一并入库，检索阶段先按来源、时间、分类等条件缩小候选范围，再在子集内做向量召回，从而提升精度并降低计算量。</p>

**元数据的三大核心价值**：

1. **过滤检索**：在向量检索前，先通过元数据缩小搜索范围，大幅提升精度和速度
2. **结果溯源**：告诉用户答案来自哪个文档的哪一页，增强可信度
3. **上下文增强**：为模型提供文档的来源、时间、分类等上下文，提升生成质量

**元数据字段设计规范**：

| 字段 | 类型 | 说明 | 示例 |
|------|------|------|------|
| source | str | 文档来源标识 | URL、文件路径 |
| page | int | 页码 | 1, 2, 3 |
| chunk_index | int | 切分索引 | 0, 1, 2 |
| title | str | 文档标题 | "LangChain入门指南" |
| author | str | 作者 | "张三" |
| created_at | str | 创建时间 | "2024-01-15" |
| language | str | 语言 | "zh", "en" |
| doc_type | str | 文档类型 | "pdf", "web", "code" |
| category | str | 内容分类 | "技术", "产品" |
| token_count | int | Token数量 | 512 |

**元数据在检索中的应用**：

```python
from langchain_core.documents import Document

docs = [
    Document(
        page_content="Python是一种解释型、面向对象的编程语言。",
        metadata={"source": "python_intro.pdf", "page": 1, "category": "编程语言", "language": "zh"}
    ),
    Document(
        page_content="Java是一种编译型、面向对象的编程语言。",
        metadata={"source": "java_intro.pdf", "page": 1, "category": "编程语言", "language": "zh"}
    ),
    Document(
        page_content="Rust是一种系统级编程语言，注重安全和性能。",
        metadata={"source": "rust_intro.pdf", "page": 1, "category": "编程语言", "language": "zh"}
    ),
]

# 按元数据过滤
filtered = [doc for doc in docs if doc.metadata.get("source") == "python_intro.pdf"]
print(f"过滤后文档数: {len(filtered)}")
```

**元数据设计的常见错误**：

| 错误 | 后果 | 正确做法 |
|------|------|----------|
| 不设置元数据 | 无法过滤检索，无法溯源 | 每个Document至少设置source |
| 元数据值类型不一致 | 过滤逻辑出错 | 统一类型（如page始终为int） |
| 元数据字段名不统一 | 跨文档检索困难 | 定义统一的元数据Schema |
| 元数据过于冗长 | 增加存储和检索开销 | 只保留必要的元数据字段 |

---

## 7.2 文档加载器（Document Loaders）

![文档加载器选型指南](../assets/figures/fig-07-4.webp)

<p align="center"><b>图 07-4 文档加载器选型指南</b></p>

文档加载器负责将各种格式的数据源转换为LangChain的Document对象列表。理解加载器的内部机制，才能做出正确的选型决策。

### 7.2.1 加载器的统一接口与内部机制

所有文档加载器都继承自`BaseLoader`，遵循统一的接口规范：

```python
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from typing import Iterator, List

class BaseLoader:
    """文档加载器基类"""

    def load(self) -> List[Document]:
        """加载所有文档（一次性加载到内存）"""
        return list(self.lazy_load())

    def lazy_load(self) -> Iterator[Document]:
        """懒加载——按需生成文档，节省内存"""
        raise NotImplementedError

    async def aload(self) -> List[Document]:
        """异步加载"""
        return [doc async for doc in self.alazy_load()]

    async def alazy_load(self) -> Iterator[Document]:
        """异步懒加载"""
        raise NotImplementedError
```

**load() vs lazy_load()的选择**：

```
load()：一次性将所有文档加载到内存
  ├── 适用：文档数量少（<1000），内存充足
  └── 风险：大量文档可能导致内存溢出

lazy_load()：按需生成文档，不一次性占用内存
  ├── 适用：文档数量大，内存有限
  └── 优势：可以流式处理，边加载边切分边入库
```

在生产环境中，**始终优先使用lazy_load()**，除非你确定文档量很小。

### 7.2.2 纯文本与CSV加载

**TextLoader：纯文本加载**

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader(
    "example.txt",
    encoding="utf-8",
)

docs = loader.load()
print(f"加载文档数: {len(docs)}")
print(f"第一篇内容: {docs[0].page_content[:100]}")
print(f"元数据: {docs[0].metadata}")
```

**CSVLoader：CSV文件加载**

```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(
    "data.csv",
    csv_args={
        "delimiter": ",",
        "quotechar": '"',
    },
    source_column="id",
)

docs = loader.load()
for doc in docs[:3]:
    print(doc.page_content)
    print(doc.metadata)
    print("---")
```

CSVLoader将每行转换为一个Document，所有列的值以`column_name: value`的格式拼接为page_content。

### 7.2.3 PDF加载：深入理解三种方案的取舍

PDF是最常见的文档格式之一，也是最棘手的格式——PDF的设计初衷是**打印呈现**，而非**结构化数据提取**。PDF中的文字位置、字体、排版信息与语义结构之间没有必然对应关系。

**PyPDFLoader：轻量级PDF加载**

```bash
pip install pypdf
```

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("document.pdf")
docs = loader.load()
print(f"总页数: {len(docs)}")

for doc in docs:
    print(f"第{doc.metadata['page']}页: {doc.page_content[:100]}...")
```

PyPDFLoader的优点是轻量、无外部依赖；缺点是对复杂排版（多栏、表格、图片）的解析能力有限。

**PyMuPDFLoader：高质量PDF加载（推荐）**

```bash
pip install pymupdf
```

```python
from langchain_community.document_loaders import PyMuPDFLoader

loader = PyMuPDFLoader("document.pdf")
docs = loader.load()

for doc in docs:
    print(f"页码: {doc.metadata.get('page')}")
    print(f"内容: {doc.page_content[:100]}...")
```

PyMuPDFLoader解析质量更高，支持表格提取，元数据更丰富，是PDF加载的推荐选择。

**UnstructuredPDFLoader：处理复杂PDF**

```bash
pip install unstructured
```

```python
from langchain_community.document_loaders import UnstructuredPDFLoader

loader = UnstructuredPDFLoader(
    "complex_document.pdf",
    mode="elements",
)

docs = loader.load()
for doc in docs[:5]:
    print(f"类型: {doc.metadata.get('category', 'unknown')}")
    print(f"内容: {doc.page_content[:80]}...")
```

**PDF加载方案深度对比**：

| 维度 | PyPDFLoader | PyMuPDFLoader | UnstructuredPDFLoader |
|------|-------------|---------------|----------------------|
| 解析质量 | 一般 | 好 | 最好 |
| 表格支持 | 无 | 基础 | 完整 |
| 图片OCR | 无 | 无 | 支持（需配置） |
| 安装复杂度 | 低 | 中（需C库） | 高（依赖重） |
| 速度 | 快 | 中 | 慢 |
| 元数据丰富度 | 基础 | 丰富 | 最丰富 |
| 适用场景 | 简单文本PDF | 大多数PDF | 含表格/图片的复杂PDF |

**PDF加载的常见陷阱**：

1. **扫描件PDF**：扫描件是图片而非文本，需要OCR才能提取文字。PyPDFLoader和PyMuPDFLoader都无法处理扫描件
2. **多栏排版**：PDF中的多栏排版可能被按列提取，导致阅读顺序错乱
3. **表格丢失**：简单PDF加载器会将表格内容线性化，丢失行列结构
4. **页眉页脚干扰**：页眉页脚的重复内容会污染检索结果

### 7.2.4 Office文档加载：Word、Excel、PowerPoint

**Word文档加载**

```bash
pip install python-docx
```

```python
from langchain_community.document_loaders import Docx2txtLoader

loader = Docx2txtLoader("report.docx")
docs = loader.load()
print(docs[0].page_content[:200])
```

**Excel文档加载**

```python
from langchain_community.document_loaders import UnstructuredExcelLoader

loader = UnstructuredExcelLoader("data.xlsx")
docs = loader.load()
for doc in docs[:3]:
    print(doc.page_content[:100])
```

**PowerPoint文档加载**

```python
from langchain_community.document_loaders import UnstructuredPowerPointLoader

loader = UnstructuredPowerPointLoader("presentation.pptx")
docs = loader.load()
for doc in docs:
    print(f"页码: {doc.metadata.get('page_number')}")
    print(doc.page_content[:100])
```

### 7.2.5 Web页面加载：从HTML到结构化内容

Web页面加载的核心挑战是从HTML中提取**有意义的正文内容**，而非导航栏、广告、页脚等噪音。

**WebBaseLoader：基础网页加载**

```bash
pip install beautifulsoup4
```

```python
from langchain_community.document_loaders import WebBaseLoader
import bs4

loader = WebBaseLoader(
    web_paths=["https://python.langchain.com/docs/introduction/"],
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(class_="main-content")
    ),
)

docs = loader.load()
print(f"内容长度: {len(docs[0].page_content)}")
print(docs[0].page_content[:200])
```

**批量加载多个网页**

```python
loader = WebBaseLoader(
    web_paths=[
        "https://python.langchain.com/docs/introduction/",
        "https://python.langchain.com/docs/tutorials/",
    ],
)

docs = loader.load()
print(f"加载网页数: {len(docs)}")
```

**AsyncChromiumLoader：异步加载（支持JS渲染）**

```bash
pip install playwright
playwright install chromium
```

```python
from langchain_community.document_loaders import AsyncChromiumLoader
from langchain_community.document_transformers import BeautifulSoupTransformer

loader = AsyncChromiumLoader(["https://example.com"])
docs = loader.load()

bs_transformer = BeautifulSoupTransformer()
transformed_docs = bs_transformer.transform_documents(docs)
```

**WebBaseLoader vs AsyncChromiumLoader**：

| 维度 | WebBaseLoader | AsyncChromiumLoader |
|------|---------------|---------------------|
| 渲染方式 | 静态HTML | Chromium浏览器渲染 |
| JS支持 | 不支持 | 支持 |
| 速度 | 快 | 慢 |
| 资源消耗 | 低 | 高 |
| 适用场景 | 静态网页 | SPA/动态加载页面 |

### 7.2.6 数据库加载

```python
from langchain_community.document_loaders import SQLDatabaseLoader
from langchain_community.utilities import SQLDatabase

db = SQLDatabase.from_uri("sqlite:///example.db")

loader = SQLDatabaseLoader(
    query="SELECT title, content, author FROM articles WHERE status = 'published'",
    db=db,
    page_content_columns=["content"],
    metadata_columns=["title", "author"],
)

docs = loader.load()
for doc in docs:
    print(f"标题: {doc.metadata.get('title')}")
    print(f"内容: {doc.page_content[:100]}...")
```

### 7.2.7 代码仓库加载

```bash
pip install gitpython
```

```python
from langchain_community.document_loaders import GitLoader
from git import Repo

repo_path = "./langchain_repo"
if not os.path.exists(repo_path):
    Repo.clone_from("https://github.com/langchain-ai/langchain", repo_path, branch="master")

loader = GitLoader(
    repo_path=repo_path,
    file_filter=lambda file_path: file_path.endswith(".py"),
    branch="master",
)

docs = loader.load()
print(f"加载文件数: {len(docs)}")
for doc in docs[:3]:
    print(f"文件: {doc.metadata['file_path']}")
    print(f"内容: {doc.page_content[:80]}...")
```

### 7.2.8 多格式统一加载：UnstructuredLoader

Unstructured是一个强大的文档解析库，支持几乎所有常见格式，是"一站式"文档加载的最佳选择。

```bash
pip install unstructured
```

```python
from langchain_community.document_loaders import UnstructuredFileLoader

loader = UnstructuredFileLoader(
    "document.pdf",
    mode="elements",
    strategy="hi_res",
)

docs = loader.load()
for doc in docs[:5]:
    category = doc.metadata.get("category", "unknown")
    print(f"[{category}] {doc.page_content[:80]}...")
```

**mode参数说明**：

| 模式 | 说明 | 输出粒度 |
|------|------|----------|
| `"single"` | 整个文档作为一个Document | 粗粒度 |
| `"elements"` | 按元素拆分（标题、段落、表格等） | 细粒度 |
| `"paged"` | 按页拆分 | 中粒度 |

### 7.2.9 自定义文档加载器开发

当内置加载器无法满足需求时，可以继承`BaseLoader`创建自定义加载器。

```python
import os
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from typing import Iterator, List

class ApiDataLoader(BaseLoader):
    """从REST API加载数据的自定义加载器"""

    def __init__(self, api_url: str, headers: dict = None, data_key: str = "data"):
        self.api_url = api_url
        self.headers = headers or {}
        self.data_key = data_key

    def lazy_load(self) -> Iterator[Document]:
        """懒加载——按需获取数据，节省内存"""
        import requests

        response = requests.get(self.api_url, headers=self.headers)
        response.raise_for_status()

        data = response.json()
        items = data.get(self.data_key, [])

        for item in items:
            content = item.pop("content", "")
            yield Document(
                page_content=content,
                metadata={
                    "source": self.api_url,
                    **item,
                },
            )

    def load(self) -> List[Document]:
        return list(self.lazy_load())

loader = ApiDataLoader(
    api_url="https://api.example.com/articles",
    headers={"Authorization": f"Bearer {os.environ.get('API_TOKEN', '')}"},
    data_key="articles",
)

docs = loader.load()
print(f"加载文档数: {len(docs)}")
```

**自定义加载器的最佳实践**：

1. **始终实现lazy_load()**：即使你同时实现了load()，lazy_load()也是必须的，因为它是内存友好的基础
2. **设置source元数据**：每个Document至少应包含source字段，便于溯源
3. **错误处理**：网络请求可能失败，应添加重试和超时机制
4. **分页支持**：对于大量数据，实现分页加载，避免一次性请求过多

---

## 7.3 文档切分（Text Splitters）

![四类文本切分器选型对比](../assets/figures/fig-07-5.webp)

<p align="center"><b>图 07-5 四类文本切分器选型对比</b></p>

文档切分是RAG流程中**影响检索质量最关键的预处理步骤**。切分质量直接决定了检索的精度和生成的质量。

### 7.3.1 切分的理论基础：为什么切分是RAG的关键

切分质量直接影响RAG系统的检索准确率和生成质量：

- **切分过大**：片段包含过多无关信息，稀释关键内容的检索相关性。向量嵌入是对整段文本的"压缩摘要"，信息密度越低，检索精度越差
- **切分过小**：片段缺乏上下文，模型无法理解完整语义。"Python"这个词在"Python编程语言"和"Python蟒蛇"中含义完全不同
- **切分不当**：在句子或段落中间截断，破坏语义完整性

三种切分结果对语义完整性与向量稳定性的影响如图 07-6 所示。

```mermaid
flowchart TB
    A["原始文本"] --> B["片段过大：多主题压缩进一个向量"]
    A --> C["片段过小：缺乏上下文语义不稳定"]
    A --> D["边界得当：完整句子或段落"]
    B --> B1["相关性被稀释"]
    C --> C1["含义易被误解"]
    D --> D1["语义完整、向量位置稳定"]
```

<p align="center"><b>图 07-6 切分策略对语义完整性的影响</b></p>
<p align="center">片段过大会稀释关键信息，片段过小会丢失上下文，在句子或段落边界处切分才能保留完整语义并得到稳定的向量表示。</p>

**从向量检索的视角理解切分**：

向量嵌入将文本映射到高维空间中的一个点。当片段过长时，多个主题被压缩到一个向量中，导致向量在空间中的位置"模糊"——既不完全靠近主题A，也不完全靠近主题B。当片段过短时，缺乏足够的语义信息，向量位置不稳定。

```
理想切分：每个片段一个主题 → 向量位置精确
  主题A片段 → 向量在A区域
  主题B片段 → 向量在B区域

切分过大：多主题混合 → 向量位置模糊
  主题A+B片段 → 向量在A和B之间（检索时两个主题都匹配不精确）

切分过小：语义不完整 → 向量位置不稳定
  "Python" → 可能匹配编程语言，也可能匹配蟒蛇
```

### 7.3.2 CharacterTextSplitter：按字符切分

CharacterTextSplitter按指定分隔符切分文本，是最基础的切分器。

```python
from langchain_text_splitters import CharacterTextSplitter

text_splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

text = """第一段内容。这是关于Python编程的介绍。
Python是一种解释型语言，具有简洁的语法。

第二段内容。这是关于Java编程的介绍。
Java是一种编译型语言，具有强类型系统。

第三段内容。这是关于Rust编程的介绍。
Rust是一种系统级语言，注重安全和性能。"""

chunks = text_splitter.create_documents([text])
for i, chunk in enumerate(chunks):
    print(f"--- 片段 {i+1} (长度: {len(chunk.page_content)}) ---")
    print(chunk.page_content[:100])
    print()
```

**chunk_overlap参数的深层理解**：

重叠（Overlap）确保相邻片段之间有上下文关联，避免关键信息被截断在片段边界处。

```
无重叠：
  片段1: [A B C D E | F G H I J]
  片段2:                [K L M N O | P Q R S T]
  问题：E-F之间的上下文关系丢失

有重叠（overlap=2）：
  片段1: [A B C D E F | G H I J K]
  片段2:          [F G H I J K | L M N O P]
  优势：F-K在两个片段中都出现，上下文关系得以保留
```

一般建议overlap为chunk_size的10%-20%。过大的overlap会增加冗余，浪费存储和Token；过小的overlap可能导致上下文断裂。

### 7.3.3 RecursiveCharacterTextSplitter：递归智能切分（最常用）

RecursiveCharacterTextSplitter是**最推荐的切分器**，它按优先级依次尝试多个分隔符，尽可能在段落、句子等自然边界处切分。

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    chunk_size=500,
    chunk_overlap=50,
    length_function=len,
)

chunks = text_splitter.create_documents([long_text])
print(f"切分后片段数: {len(chunks)}")
```

**工作原理：递归分隔策略**

RecursiveCharacterTextSplitter的切分逻辑：

1. 首先尝试用第一个分隔符（`\n\n`，段落分隔）切分
2. 如果切分后的片段仍超过chunk_size，用下一个分隔符（`\n`，行分隔）继续切分
3. 依次类推，直到片段大小符合要求
4. 最后的分隔符是空字符串，表示按字符切分（保底方案）

```
原始文本（1500字符）
  │
  ├─ 用"\n\n"切分 → [段落1(600), 段落2(500), 段落3(400)]
  │                    │
  │                    ├─ 段落1(600) > chunk_size(500)
  │                    │   └─ 用"\n"切分 → [行1(300), 行2(300)]
  │                    │
  │                    ├─ 段落2(500) = chunk_size，符合长度
  │                    │
  │                    └─ 段落3(400) < chunk_size，符合长度
  │
  └─ 最终结果: [行1(300), 行2(300), 段落2(500), 段落3(400)]
```

**中文文本的特殊处理**：

中文没有空格分词，分隔符需要包含中文标点：

```python
chinese_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""],
    chunk_size=500,
    chunk_overlap=50,
)
```

### 7.3.4 TokenTextSplitter：按Token切分

TokenTextSplitter按Token数量切分，确保每个片段不超过模型的Token限制。

```python
from langchain_text_splitters import TokenTextSplitter

text_splitter = TokenTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    encoding_name="cl100k_base",
)

chunks = text_splitter.create_documents([long_text])
print(f"切分后片段数: {len(chunks)}")
```

**按字符 vs 按Token的本质区别**：

| 维度 | CharacterTextSplitter | TokenTextSplitter |
|------|----------------------|-------------------|
| 计量单位 | 字符数 | Token数 |
| 精确度 | 与模型实际消耗有偏差 | 与模型消耗精确对应 |
| 计算速度 | 快 | 较慢（需分词） |
| 中英文差异 | 中文1字符≈1信息量，英文1字符信息量低 | 中英文Token数更均衡 |
| 适用场景 | 通用 | 需精确控制Token消耗 |

**关键洞察**：中文字符和英文字符的信息密度差异巨大。一个中文字符通常对应1-2个Token，而一个英文字符可能只是0.2-0.3个Token。因此，对于混合中英文的文档，按Token切分比按字符切分更精确。

### 7.3.5 MarkdownHeaderTextSplitter：按Markdown标题层级切分

MarkdownHeaderTextSplitter按Markdown的标题层级（#、##、###等）切分，保持文档的层级结构。

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

markdown_text = """
# LangChain入门

## 什么是LangChain

LangChain是一个用于开发由大语言模型驱动的应用程序的框架。

## 核心概念

### Model I/O

Model I/O是与大模型交互的核心模块。

### Prompt Template

提示词模板实现了提示词的工程化管理。

## 快速开始

安装LangChain只需一行命令：
"""

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False,
)

chunks = splitter.split_text(markdown_text)
for chunk in chunks:
    print(f"元数据: {chunk.metadata}")
    print(f"内容: {chunk.page_content[:80]}...")
    print()
```

MarkdownHeaderTextSplitter的输出将标题层级信息保存在metadata中，便于后续按层级检索。例如，你可以只检索"核心概念"下的内容，过滤掉"快速开始"部分。

### 7.3.6 HTMLHeaderTextSplitter：按HTML标题切分

```python
from langchain_text_splitters import HTMLHeaderTextSplitter

html_text = """
<html>
<body>
<h1>标题一</h1>
<p>这是第一段内容。</p>
<h2>子标题</h2>
<p>这是子标题下的内容。</p>
</body>
</html>
"""

headers_to_split_on = [
    ("h1", "Header 1"),
    ("h2", "Header 2"),
    ("h3", "Header 3"),
]

splitter = HTMLHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
chunks = splitter.split_text(html_text)
for chunk in chunks:
    print(chunk.metadata)
    print(chunk.page_content[:80])
```

### 7.3.7 代码切分：Language-specific Splitters

LangChain为多种编程语言提供了专门的切分器，按语言的语法结构（类、函数、块）进行切分。

```python
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)

python_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=500,
    chunk_overlap=50,
)

python_code = """
class DataProcessor:
    \"\"\"数据处理器\"\"\"

    def __init__(self, config):
        self.config = config
        self.data = []

    def load_data(self, source):
        \"\"\"加载数据\"\"\"
        with open(source, 'r') as f:
            self.data = f.readlines()
        return self

    def process(self):
        \"\"\"处理数据\"\"\"
        results = []
        for item in self.data:
            processed = self._transform(item)
            results.append(processed)
        return results

    def _transform(self, item):
        \"\"\"转换单条数据\"\"\"
        return item.strip().upper()

def main():
    processor = DataProcessor(config={"format": "csv"})
    processor.load_data("data.csv")
    results = processor.process()
    print(results)

if __name__ == "__main__":
    main()
"""

chunks = python_splitter.create_documents([python_code])
for i, chunk in enumerate(chunks):
    print(f"--- 代码片段 {i+1} ---")
    print(chunk.page_content[:150])
    print()
```

**代码切分的分隔符策略**：

Python语言的递归分隔符优先级为：`class定义 > function定义 > 缩进块 > 换行 > 空格`。这确保了切分优先在类和函数的边界处进行，保持代码的逻辑完整性。

支持的语言包括：Python、JavaScript、TypeScript、Java、C、C++、Go、Rust、Ruby、PHP、Swift、Kotlin、Scala、Markdown、HTML、LaTeX等。

### 7.3.8 JSON切分：RecursiveJsonSplitter

```python
from langchain_text_splitters import RecursiveJsonSplitter

json_data = {
    "company": {
        "name": "TechCorp",
        "founded": 2020,
        "departments": {
            "engineering": {
                "headcount": 50,
                "teams": ["backend", "frontend", "infra"]
            },
            "product": {
                "headcount": 20,
                "teams": ["design", "pm", "research"]
            }
        }
    }
}

splitter = RecursiveJsonSplitter(max_chunk_size=100)
chunks = splitter.split_json(json_data)

for chunk in chunks:
    print(chunk)
    print()
```

### 7.3.9 语义切分：SemanticChunker

语义切分根据文本的语义相似度自动确定切分边界，是目前最智能的切分方式。

```bash
pip install langchain-experimental
```

```python
import os
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

splitter = SemanticChunker(
    OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL")),
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95,
)

text = """机器学习是人工智能的一个分支，通过数据训练模型。
深度学习是机器学习的子集，使用神经网络进行学习。
今天天气很好，适合出去散步。
自然语言处理是AI的重要应用领域。
计算机视觉让机器能够理解图像和视频。"""

chunks = splitter.create_documents([text])
for i, chunk in enumerate(chunks):
    print(f"--- 语义片段 {i+1} ---")
    print(chunk.page_content)
    print()
```

**语义切分的工作原理**：

```
步骤1：按句子拆分文本
  句子1 → 句子2 → 句子3 → 句子4 → 句子5

步骤2：计算每个句子的嵌入向量
  E1     E2     E3     E4     E5

步骤3：计算相邻句子的语义距离
  d(E1,E2)  d(E2,E3)  d(E3,E4)  d(E4,E5)
   0.1       0.1       0.8       0.2
                        ↑
                   距离突增 → 语义断点

步骤4：在语义断点处切分
  片段1: 句子1 + 句子2 + 句子3（AI相关）
  片段2: 句子4 + 句子5（天气相关，与AI语义距离大）
```

**breakpoint_threshold_type参数**：

| 类型 | 说明 | 适用场景 |
|------|------|----------|
| `"percentile"` | 距离超过第N百分位数时切分 | 通用，推荐 |
| `"standard_deviation"` | 距离超过均值+N倍标准差时切分 | 语义变化平缓的文本 |
| `"interquartile"` | 距离超过四分位距时切分 | 语义变化剧烈的文本 |

**语义切分的成本考量**：需要为每个句子计算嵌入向量，成本远高于基于规则的方法。仅在切分质量对检索效果有显著影响的场景下使用。

### 7.3.10 切分策略的选择与评估

| 切分策略 | 优点 | 缺点 | 适用场景 |
|----------|------|------|----------|
| CharacterTextSplitter | 简单快速 | 可能在语义边界处截断 | 简单文本 |
| RecursiveCharacterTextSplitter | 智能选择分隔符 | 不理解语义 | **通用推荐** |
| TokenTextSplitter | 精确控制Token | 计算开销大 | 需精确Token控制 |
| MarkdownHeaderTextSplitter | 保持层级结构 | 仅适用Markdown | Markdown文档 |
| 代码切分器 | 按语法结构切分 | 仅适用代码 | 代码仓库 |
| SemanticChunker | 语义感知 | 依赖嵌入模型、速度慢 | 高质量要求场景 |

**chunk_size的选择指南**：

| 场景 | 推荐chunk_size | 推荐overlap | 原因 |
|------|---------------|-------------|------|
| 问答系统 | 500-1000 | 50-100 | 需要精确匹配问题 |
| 摘要生成 | 1000-2000 | 100-200 | 需要更多上下文 |
| 代码搜索 | 300-500 | 30-50 | 代码片段需要完整性 |
| 对话系统 | 500-800 | 50-80 | 平衡精度和上下文 |

### 7.3.11 自定义切分器开发

```python
from langchain_text_splitters import TextSplitter
from langchain_core.documents import Document
from typing import List

class SentenceTextSplitter(TextSplitter):
    """按句子切分的自定义切分器"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100, **kwargs):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
        self._sentence_endings = ["。", "！", "？", ".", "!", "?"]

    def split_text(self, text: str) -> List[str]:
        """按句子边界切分文本"""
        sentences = []
        current = ""
        for char in text:
            current += char
            if char in self._sentence_endings:
                sentences.append(current.strip())
                current = ""

        if current.strip():
            sentences.append(current.strip())

        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self._chunk_size:
                current_chunk += sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

splitter = SentenceTextSplitter(chunk_size=200, chunk_overlap=0)
chunks = splitter.split_text("这是第一句话。这是第二句话。这是第三句话。这是第四句话。")
for i, chunk in enumerate(chunks):
    print(f"片段{i+1}: {chunk}")
```

---

## 7.4 文档转换与处理管道

```mermaid
flowchart LR
    A["原始文档"] --> B["质量清洗：去空白与冗余标点"]
    B --> C["内容去重：基于内容哈希"]
    C --> D["元数据过滤：按类别时间筛选"]
    D --> E["翻译转换：批量翻译文档"]
    E --> F["元数据增强：LLM 提取标题分类关键词"]
    F --> G["父子文档拆分：小块检索大块生成"]
```

<p align="center"><b>图 07-7 文档后处理操作管道</b></p>

文档加载和切分之后，还需要一系列后处理操作，才能将原始文档转化为高质量的检索数据。

### 7.4.1 文档过滤器：按元数据过滤

```python
from langchain_core.documents import Document

docs = [
    Document(page_content="Python教程", metadata={"category": "编程", "year": 2024}),
    Document(page_content="机器学习入门", metadata={"category": "AI", "year": 2023}),
    Document(page_content="深度学习实战", metadata={"category": "AI", "year": 2024}),
]

filtered = [doc for doc in docs if doc.metadata.get("category") == "AI"]
print(f"AI相关文档: {len(filtered)}篇")
```

### 7.4.2 文档翻译器

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

translate_prompt = ChatPromptTemplate.from_template(
    "请将以下文本翻译为{target_language}，只输出翻译结果：\n\n{text}"
)

translate_chain = translate_prompt | chat | StrOutputParser()

def translate_documents(docs: list[Document], target_language: str = "英文") -> list[Document]:
    """批量翻译文档"""
    translated = []
    for doc in docs:
        result = translate_chain.invoke({
            "target_language": target_language,
            "text": doc.page_content,
        })
        translated.append(Document(
            page_content=result,
            metadata={**doc.metadata, "translated_from": doc.page_content[:50]},
        ))
    return translated
```

### 7.4.3 元数据提取与增强

使用LLM自动提取文档元数据，是提升检索质量的高效手段。

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from pydantic import BaseModel, Field

class DocumentMetadata(BaseModel):
    """文档元数据提取结构"""
    title: str = Field(description="文档标题")
    category: str = Field(description="内容分类")
    keywords: list[str] = Field(description="关键词列表")
    language: str = Field(description="语言：zh/en/ja等")

def enrich_metadata(doc: Document) -> Document:
    """使用LLM提取并增强文档元数据"""
    chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
    structured_chat = chat.with_structured_output(DocumentMetadata)

    metadata = structured_chat.invoke(
        f"请从以下文本中提取元数据：\n\n{doc.page_content[:500]}"
    )

    doc.metadata.update({
        "title": metadata.title,
        "category": metadata.category,
        "keywords": metadata.keywords,
        "language": metadata.language,
    })
    return doc

doc = Document(page_content="Python是一种广泛使用的高级编程语言，由Guido van Rossum于1991年创建。")
enriched_doc = enrich_metadata(doc)
print(enriched_doc.metadata)
```

### 7.4.4 文档去重与质量清洗

```python
from langchain_core.documents import Document
import hashlib

def deduplicate_documents(docs: list[Document]) -> list[Document]:
    """基于内容哈希的文档去重（比前100字符更可靠）"""
    seen = set()
    unique_docs = []

    for doc in docs:
        content_hash = hashlib.md5(doc.page_content.encode()).hexdigest()
        if content_hash not in seen:
            seen.add(content_hash)
            unique_docs.append(doc)

    return unique_docs

def clean_documents(docs: list[Document]) -> list[Document]:
    """文档质量清洗"""
    import re
    cleaned = []
    for doc in docs:
        content = doc.page_content

        content = " ".join(content.split())

        if len(content) < 20:
            continue

        content = re.sub(r'([。！？，；：])\1+', r'\1', content)

        content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', content)

        doc.page_content = content
        cleaned.append(doc)

    return cleaned

raw_docs = [
    Document(page_content="正常文档内容，长度足够。"),
    Document(page_content="短"),
    Document(page_content="正常文档内容，长度足够。"),
    Document(page_content="另一个文档。。。。。。。。"),
]

cleaned = clean_documents(raw_docs)
deduped = deduplicate_documents(cleaned)
print(f"原始: {len(raw_docs)} → 清洗后: {len(cleaned)} → 去重后: {len(deduped)}")
```

### 7.4.5 父子文档模式：小块检索，大块生成

在RAG中存在一个根本性矛盾：**检索需要小片段（精度高），生成需要大上下文（信息全）**。父子文档模式（Parent-Child Document Pattern）通过维护两层文档关系来解决这个问题。

```
父文档（大片段，用于生成）
  ├── 子文档1（小片段，用于检索）
  ├── 子文档2（小片段，用于检索）
  └── 子文档3（小片段，用于检索）
```

检索时匹配子文档，返回时使用对应的父文档作为上下文。

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

def create_parent_child_documents(text: str) -> list[dict]:
    """创建父子文档对"""
    parent_docs = parent_splitter.create_documents([text])

    parent_child_pairs = []
    for parent_id, parent_doc in enumerate(parent_docs):
        child_docs = child_splitter.create_documents([parent_doc.page_content])

        for child_id, child_doc in enumerate(child_docs):
            child_doc.metadata["parent_id"] = parent_id
            parent_doc.metadata["parent_id"] = parent_id

            parent_child_pairs.append({
                "parent": parent_doc,
                "child": child_doc,
            })

    return parent_child_pairs
```

---

## 7.5 生产级数据摄入管道

```mermaid
flowchart TB
    subgraph SRC["数据源接入"]
        S1["文件系统"] --- S2["网页爬虫"] --- S3["数据库同步"] --- S4["API 拉取"]
    end
    subgraph CORE["处理主线"]
        P1["1 调度器：定时 事件 手动触发"] --> P2["2 加载器：适配数据源 输出 Document"]
        P2 --> P3["3 处理器：切分 清洗 增强 过滤 并行"]
        P3 --> P4["4 存储器：向量库 文档库 缓存层"]
    end
    subgraph OPS["生产保障"]
        O1["增量更新：只处理变更文件"] --> O2["错误恢复：失败重试和回滚"]
        O2 --> O3["监控告警：处理进度和异常"]
        O3 --> O4["质量验证：片段质量检查"]
    end
    SRC --> CORE --> OPS
```

<p align="center"><b>图 07-8 生产级数据摄入管道</b></p>

### 7.5.1 管道架构设计

生产级的数据摄入管道需要解决以下问题：增量更新、错误恢复、质量保证、性能优化。

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  数据源   │───▶│  加载器   │───▶│  切分器   │───▶│  后处理   │───▶│  向量库   │
│  监听变更  │    │  格式适配  │    │  智能切分  │    │  清洗增强  │    │  持久存储  │
└──────────┘    └──────────┘    └──────────┘    └──────────┘    └──────────┘
     │                                                               │
     └───────────────────── 状态追踪 ─────────────────────────────────┘
```

对应的逻辑管线可概括为图 07-9。

```mermaid
flowchart LR
    A["文档加载"] --> B["格式解析"]
    B --> C["元数据提取与增强"]
    C --> D["文本切分"]
    D --> E["清洗与去重"]
    E --> F["入库存储"]
```

<p align="center"><b>图 07-9 文档处理管线</b></p>
<p align="center">从多源加载出发，经格式解析、元数据增强、语义切分与清洗去重后写入存储；管线各环节解耦，便于增量更新与错误恢复。</p>

### 7.5.2 完整的数据摄入管道实现

```python
import hashlib
import logging
from datetime import datetime
from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IngestionPipeline:
    """生产级数据摄入管道"""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        min_chunk_length: int = 20,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.min_chunk_length = min_chunk_length
        self._processed_hashes = set()

    def _compute_hash(self, content: str) -> str:
        """计算内容哈希，用于去重"""
        return hashlib.md5(content.encode()).hexdigest()

    def _clean_text(self, text: str) -> str:
        """文本清洗"""
        import re
        text = " ".join(text.split())
        text = re.sub(r'([。！？，；：])\1+', r'\1', text)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
        return text.strip()

    def process_file(self, file_path: str) -> list[Document]:
        """处理单个文件的完整管道"""
        logger.info(f"开始处理文件: {file_path}")

        # 步骤1：加载
        try:
            if file_path.endswith(".pdf"):
                loader = PyMuPDFLoader(file_path)
            elif file_path.endswith(".txt") or file_path.endswith(".md"):
                from langchain_community.document_loaders import TextLoader
                loader = TextLoader(file_path, encoding="utf-8")
            else:
                logger.warning(f"不支持的文件格式: {file_path}")
                return []

            raw_docs = loader.load()
            logger.info(f"加载文档数: {len(raw_docs)}")
        except Exception as e:
            logger.error(f"加载失败: {file_path}, 错误: {e}")
            return []

        # 步骤2：清洗
        for doc in raw_docs:
            doc.page_content = self._clean_text(doc.page_content)
            if "source" not in doc.metadata:
                doc.metadata["source"] = file_path

        # 步骤3：去重
        unique_docs = []
        for doc in raw_docs:
            content_hash = self._compute_hash(doc.page_content)
            if content_hash not in self._processed_hashes:
                self._processed_hashes.add(content_hash)
                unique_docs.append(doc)
        logger.info(f"去重后文档数: {len(unique_docs)}")

        # 步骤4：切分
        all_chunks = []
        for doc in unique_docs:
            chunks = self.splitter.split_documents([doc])
            for i, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = i
                chunk.metadata["ingested_at"] = datetime.now().isoformat()
            all_chunks.extend(chunks)
        logger.info(f"切分后片段数: {len(all_chunks)}")

        # 步骤5：过滤过短片段
        valid_chunks = [
            chunk for chunk in all_chunks
            if len(chunk.page_content) >= self.min_chunk_length
        ]
        logger.info(f"有效片段数: {len(valid_chunks)}")

        return valid_chunks

    def process_directory(self, dir_path: str, extensions: list = None) -> list[Document]:
        """处理目录下所有文件"""
        import os
        extensions = extensions or [".pdf", ".txt", ".md"]
        all_docs = []

        for root, dirs, files in os.walk(dir_path):
            for file in files:
                if any(file.endswith(ext) for ext in extensions):
                    file_path = os.path.join(root, file)
                    docs = self.process_file(file_path)
                    all_docs.extend(docs)

        logger.info(f"目录处理完成，总片段数: {len(all_docs)}")
        return all_docs

# 使用
pipeline = IngestionPipeline(chunk_size=500, chunk_overlap=50)
docs = pipeline.process_file("document.pdf")
print(f"处理结果: {len(docs)}个有效片段")
```

### 7.5.3 增量更新策略

生产环境中，文档会持续更新。全量重建索引成本高昂，增量更新是必须的。

```python
class IncrementalIngestionPipeline(IngestionPipeline):
    """支持增量更新的数据摄入管道"""

    def __init__(self, state_store: dict = None, **kwargs):
        super().__init__(**kwargs)
        self.state_store = state_store or {}

    def _get_file_hash(self, file_path: str) -> str:
        """计算文件哈希，用于检测变更"""
        with open(file_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    def process_file_incremental(self, file_path: str) -> list[Document]:
        """增量处理文件：只处理新增或变更的文件"""
        current_hash = self._get_file_hash(file_path)
        previous_hash = self.state_store.get(file_path)

        if previous_hash == current_hash:
            logger.info(f"文件未变更，跳过: {file_path}")
            return []

        logger.info(f"文件已变更，重新处理: {file_path}")
        docs = self.process_file(file_path)
        self.state_store[file_path] = current_hash

        return docs
```

---

![一图看懂：Document 结构与切分策略](../assets/knowledge/ch07-document.png)

<p align="center"><b>图 07-11 Document 结构与切分策略</b></p>

## 7.6 本章小结与避坑指南

![本章要点与 Document 体系回顾](../assets/figures/fig-07-10.webp)

<p align="center"><b>图 07-10 本章要点与 Document 体系回顾</b></p>

### 核心知识点回顾

| 知识域 | 核心要点 |
|--------|----------|
| Document模型 | 统一抽象，page_content + metadata；元数据是检索质量的倍增器 |
| 文档加载器 | 统一BaseLoader接口；PyMuPDFLoader推荐用于PDF；Unstructured是一站式方案 |
| 文本切分 | RecursiveCharacterTextSplitter是通用推荐；chunk_overlap 10%-20%；语义切分最智能但成本高 |
| 文档处理 | 清洗→去重→增强→过滤；父子文档模式解决检索精度与生成上下文的矛盾 |
| 数据管道 | 生产级管道需要增量更新、错误恢复、质量保证 |

### 常见误区与避坑指南
| 误区 | 正确做法 |
|------|----------|
| 不做切分直接入库 | 必须切分，否则检索效果差且浪费Token |
| chunk_size设置过大 | 一般500-1000字符，根据模型窗口和检索精度调整 |
| 忽略chunk_overlap | 设置10%-20%的overlap避免信息丢失 |
| 用CharacterTextSplitter处理所有文档 | 优先使用RecursiveCharacterTextSplitter |
| PDF只提取文本不处理表格 | 使用PyMuPDFLoader或UnstructuredPDFLoader |
| 不做文档清洗直接入库 | 去除空白、去重、过滤过短文档 |
| 忽略元数据 | 元数据支持过滤检索和结果溯源，务必保留 |
| 加载大量文档时不使用懒加载 | 实现lazy_load方法，避免内存溢出 |
| 全量重建索引 | 实现增量更新，只处理变更的文件 |
| 切分后不验证片段质量 | 检查片段长度分布、是否有截断问题 |
