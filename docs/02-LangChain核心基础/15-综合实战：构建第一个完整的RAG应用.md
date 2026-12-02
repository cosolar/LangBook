# 第15章 综合实战：构建第一个完整的 RAG 应用

> **章节概述**：前面各章分别讲解了 Model I/O、提示词、记忆、链、工具、回调等核心模块。本章把这些模块整合起来，从零构建一个完整的 RAG（Retrieval-Augmented Generation，检索增强生成）应用。这不是一个只演示链路的最小 Demo，而是按生产视角组织的完整案例：覆盖文档加载、切分、向量化、索引、检索、重排、生成、评估八个环节，说明每一步的参数取舍与典型失败模式，并给出最小可用的评估方法。通过本章，读者应当理解各模块如何协同工作，以及从原型走向生产时需要补充哪些工程能力。
>
> **前置知识**：第5章至第14章全部内容，重点是第7章文档处理、第8章嵌入与向量库、第9章 RAG 技术、第11章记忆管理、第13章工具、第14章可观测性
>
> **学习目标**：
> - 掌握 RAG 应用的完整链路拆解与模块划分
> - 理解加载、切分、向量化、索引、检索、重排、生成各环节的参数取舍与失败模式
> - 能够整合文档处理、向量存储、检索、生成与对话记忆构建完整链路
> - 掌握最小可用的 RAG 评估方法，区分检索质量与生成质量
> - 了解 RAG 应用的生产部署要点与检查清单

---

## 15.1 RAG 应用架构设计

### 15.1.1 核心流程与链路拆解

RAG 的核心思想是：在生成回答前，先从知识库中检索相关文档，把检索结果作为上下文注入提示词，让模型基于真实数据生成回答。一个完整的 RAG 链路可以拆解为八个阶段，离线阶段负责把原始资料加工成可检索的索引，在线阶段负责把用户问题转化为有依据的回答。

| 阶段 | 输入 | 关键动作 | 主要参数取舍 | 典型失败模式 |
|------|------|----------|--------------|--------------|
| 加载 | 原始文档文件 | 按格式选择加载器，提取文本与元数据 | 加载器与文件格式匹配；保留来源、页码等元数据 | 解析乱码、表格丢失、元数据缺失 |
| 切分 | 提取后的文本 | 按结构或长度切分为片段 | 片段大小、重叠长度、分隔符优先级 | 关键信息被切断、片段过长或过碎 |
| 向量化 | 文本片段 | 调用嵌入模型生成向量 | 嵌入模型与语言、领域匹配 | 嵌入模型不匹配导致语义相似度失真 |
| 索引 | 文本与向量 | 写入向量库，建立可检索结构 | 索引持久化方式、集合划分、增量更新策略 | 索引未持久化、重复写入、更新不同步 |
| 检索 | 用户问题 | 向量相似度检索，必要时多路召回 | 召回数量、检索类型、过滤条件 | 召回不足、结果重复、噪声过多 |
| 重排 | 召回文档 | 按相关性重新排序，截取Top N | 重排模型或规则、保留条数 | 重排滞后于检索、关键文档被挤出 |
| 生成 | 问题、上下文、历史 | 构建提示词，调用模型生成回答 | 上下文长度约束、引用要求、输出格式 | 上下文溢出、模型脱离上下文编造 |
| 评估 | 问题、上下文、回答 | 检查检索与生成质量 | 标注集规模、指标选择、人工抽检比例 | 只凭主观感觉优化、缺少基线对比 |

这八个阶段并非线性堆砌：离线的加载、切分、向量化、索引只在资料更新时执行；在线的检索、重排、生成随每次请求执行；评估贯穿始终，用于判断每一步优化是否有效。

### 15.1.2 完整架构模块划分

一个具备生产特征的 RAG 应用，在链路之外还需要配套模块：对话记忆用于支持多轮问答中的指代与省略；问题改写把依赖上下文的问题转换为独立查询；工具扩展在知识库覆盖不足时接入外部检索或计算；可观测性模块记录 Token、延迟、工具调用与错误；持久化存储保证索引与会话在重启后可恢复。

模块之间的职责应当清晰：文档处理管道只负责产出片段与索引；检索模块只负责返回候选文档；生成模块只负责基于上下文组织回答；记忆与观测作为横切能力接入，不侵入核心链路。这样在替换嵌入模型、向量库或生成模型时，不会牵动整条链路。

离线支路与在线支路之间需要保持数据一致性：索引基于哪一版文档、哪一版嵌入模型构建，应当有记录可查。源资料更新后，增量写入与删除要同步反映到索引；在线检索读到的内容必须与知识库当前状态一致，避免出现"文档已更新、索引仍是旧版本"的不一致问题。分离离线与在线的意义，正在于让资料加工不阻塞线上问答，同时通过版本与更新机制约束两侧的一致性。

### 15.1.3 端到端数据流

```mermaid
flowchart TB
    subgraph OFF["离线索引支路"]
        D1["文档加载"] --> D2["文本切分"]
        D2 --> D3["向量嵌入"]
        D3 --> D4["向量索引"]
    end
    subgraph ON["在线问答支路"]
        Q1["用户问题"] --> Q2["问题改写"]
        Q2 --> Q3["相似度检索"]
        Q3 --> Q4["重排截取"]
        Q4 --> Q5["上下文构建"]
        Q5 --> Q6["模型生成"]
        Q6 --> Q7["回答与引用"]
    end
    D4 --> Q3
```

<p align="center"><b>图 15-1 端到端 RAG 数据流</b></p>

如图 15-1 所示，离线索引支路为在线检索提供数据基础；在线支路从问题出发，经过改写、检索、重排、上下文构建与生成，最终返回带引用的回答。记忆模块在在线支路中补充历史上下文，评估模块离线检查检索与生成质量。

---

## 15.2 文档处理管道

### 15.2.1 多格式文档加载

真实知识库往往混合 PDF、Word、Markdown、纯文本等多种格式。加载阶段按文件扩展名选择对应加载器，提取正文文本，并尽量保留来源文件、页码、标题层级等元数据——这些元数据在后续引用溯源与过滤检索时会用到。

```python
import os

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    Docx2txtLoader,
    DirectoryLoader,
)
from langchain_core.documents import Document

class DocumentLoaderFactory:
    """文档加载器工厂"""

    LOADERS = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
        ".docx": Docx2txtLoader,
    }

    @classmethod
    def load_file(cls, file_path: str) -> list[Document]:
        """加载单个文件"""
        ext = os.path.splitext(file_path)[1].lower()
        loader_cls = cls.LOADERS.get(ext)
        if not loader_cls:
            raise ValueError(f"不支持的文件格式：{ext}")
        loader = loader_cls(file_path)
        return loader.load()

    @classmethod
    def load_directory(cls, dir_path: str, glob_pattern: str = "**/*.*") -> list[Document]:
        """加载目录下的所有文档"""
        documents = []
        for ext, loader_cls in cls.LOADERS.items():
            try:
                loader = DirectoryLoader(
                    dir_path,
                    glob=f"**/*{ext}",
                    loader_cls=loader_cls,
                    show_progress=True,
                )
                documents.extend(loader.load())
            except Exception as e:
                print(f"加载 {ext} 文件失败：{e}")
        return documents

# 使用
docs = DocumentLoaderFactory.load_directory("./knowledge_base")
print(f"共加载 {len(docs)} 个文档")
```

**参数取舍与失败模式**：

- 加载器必须与格式匹配。PDF 扫描件需要先经过 OCR，普通文本加载器无法识别图片中的文字；表格密集的文档要关注表格结构是否被保留为可读文本。
- 单个文件解析失败不应中断整批加载。目录加载循环中应捕获异常、记录失败文件，最后给出成功与失败清单。
- 元数据要在加载阶段补齐。缺少来源与页码的文档，在生成阶段无法标注引用，回答的可验证性会下降。

### 15.2.2 智能文档分块

切分决定了检索粒度的上限：片段太大，召回的相关信号被稀释；片段太小，上下文不完整，模型拼不出完整结论。切分策略需要结合文档结构选择，而不是对所有文本使用同一套固定长度。

```python
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)
from langchain_core.documents import Document

class SmartChunker:
    """智能文档分块器"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ".", " ", ""],
            length_function=len,
        )

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """对文档列表进行分块"""
        chunked_docs = []
        for doc in documents:
            # 根据文档类型选择分块策略
            if doc.metadata.get("source", "").endswith(".md"):
                chunked_docs.extend(self._chunk_markdown(doc))
            else:
                chunked_docs.extend(self._chunk_text(doc))
        return chunked_docs

    def _chunk_text(self, doc: Document) -> list[Document]:
        """普通文本分块"""
        return self.text_splitter.split_documents([doc])

    def _chunk_markdown(self, doc: Document) -> list[Document]:
        """Markdown 按标题分块"""
        try:
            md_splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=[
                    ("#", "h1"),
                    ("##", "h2"),
                    ("###", "h3"),
                ]
            )
            md_chunks = md_splitter.split_text(doc.page_content)
            # 对过大的块进一步分割
            result = []
            for chunk in md_chunks:
                if len(chunk.page_content) > self.chunk_size:
                    sub_chunks = self.text_splitter.split_documents([chunk])
                    result.extend(sub_chunks)
                else:
                    result.append(chunk)
            return result
        except Exception:
            return self._chunk_text(doc)

# 使用
chunker = SmartChunker(chunk_size=500, chunk_overlap=50)
chunked_docs = chunker.chunk_documents(docs)
print(f"分块后共 {len(chunked_docs)} 个文档块")
```

**参数取舍**：

- **片段大小**：中文问答场景通常在 300–800 字之间取值；法规、制度等需要完整条款的文档可取偏大值，术语解释、FAQ 类内容可取偏小值。
- **重叠长度**：重叠一般为片段大小的 10%–20%，用于避免边界处语义断裂；重叠过大则带来冗余，增加检索与生成成本。
- **结构感知**：Markdown、代码、论文摘要等结构明确的文档，优先按标题、段落、函数边界切分；纯自由文本再退回递归字符切分。

**失败模式**：关键定义被标题与正文切开；列表项或表格行被硬切断；片段过长导致单条向量包含多个主题；片段过碎导致每条上下文都不完整。出现这类问题时，应先检查切分边界是否落在结构分隔符上，再调整大小与重叠参数。

**父子文档检索**是缓解粒度矛盾的常用结构：切分时同时保存原始父文档与子片段，检索用粒度更小的子片段提高命中精度，命中后返回其父文档作为上下文。这样既保留了检索的精确性，又避免把不完整的小片段直接交给模型。实现上需要在元数据中记录父子对应关系，召回后按父文档聚合去重。

### 15.2.3 向量存储与索引构建

向量化把文本片段转换为可计算语义相似度的向量，索引则把文本、向量与元数据组织到可检索的存储结构中。嵌入模型必须与知识库的语言和领域匹配：中文资料使用面向中文优化的嵌入模型，专业领域资料可考虑领域微调或领域适配的嵌入模型。

```python
import os

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.vectorstores import VectorStoreRetriever

class VectorStoreManager:
    """向量存储管理器"""

    def __init__(self, collection_name: str = "rag_collection",
                 persist_directory: str = "./chroma_db"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    def build_index(self, documents: list[Document]) -> Chroma:
        """构建向量索引"""
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )
        return vectorstore

    def load_index(self) -> Chroma:
        """加载已有索引"""
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

    def get_retriever(self, search_type: str = "mmr",
                      search_kwargs: dict = None) -> VectorStoreRetriever:
        """获取检索器"""
        vectorstore = self.load_index()
        if search_kwargs is None:
            search_kwargs = {"k": 5, "fetch_k": 20} if search_type == "mmr" else {"k": 5}
        return vectorstore.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )

    def add_documents(self, documents: list[Document]):
        """增量添加文档"""
        vectorstore = self.load_index()
        vectorstore.add_documents(documents)

# 使用
vs_manager = VectorStoreManager()
if os.path.exists("./chroma_db"):
    retriever = vs_manager.get_retriever()
else:
    vectorstore = vs_manager.build_index(chunked_docs)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20},
    )
```

**参数取舍与失败模式**：开发阶段可以使用本地持久化的向量库快速验证；生产环境再迁移到分布式向量数据库。索引需要支持增量更新：新文档追加写入，失效文档标记删除，避免全量重建带来的服务中断。索引重建时要保留嵌入模型版本记录，更换嵌入模型后旧向量与新向量不能混用，必须全量重建。

---

## 15.3 检索与生成链路

### 15.3.1 基础 RAG 链

基础 RAG 链把检索结果与问题组装进提示词，调用模型生成回答。提示词需要明确约束：只基于参考资料回答、资料不足时说明无法回答、回答注明来源。

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# 模型名从环境变量 OPENAI_MODEL 读取，配置方式见 0.5 节
chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

# RAG 提示词模板
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个专业的知识问答助手。请根据以下参考资料回答用户的问题。

要求：
1. 只基于参考资料中的信息回答，不要编造内容
2. 如果参考资料中没有相关信息，请明确告知用户
3. 回答时引用参考资料的来源
4. 用中文回答

参考资料：
{context}"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

def format_docs(docs):
    """格式化检索结果"""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知来源")
        formatted.append(f"[{i}] 来源：{source}\n{doc.page_content}")
    return "\n\n".join(formatted)

# 基础 RAG 链
basic_rag_chain = (
    RunnableParallel({
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
        "history": lambda x: [],
    })
    | rag_prompt
    | chat
    | StrOutputParser()
)

result = basic_rag_chain.invoke("什么是机器学习？")
print(result)
```

基础 RAG 链的提示词设计直接影响回答质量，有四条原则需要把握。第一，约束生成范围：明确要求只基于参考资料回答，限制模型用自身记忆补全资料之外的内容。第二，覆盖无答案场景：资料不足时应当明确告知，而不是强行作答。第三，引导引用：要求回答标注资料来源，便于用户核对，也为后续溯源留下依据。第四，控制输出形态：对回答长度、结构与语言作出约定，避免冗长发散。提示词本身也应纳入版本管理，每次调整后在评估集上复跑，确认质量没有回退。

### 15.3.2 带记忆的 RAG 链

多轮问答中，后续问题常包含代词与省略。带记忆的 RAG 链保存会话历史，并在生成时把历史一并传入；注意检索阶段使用的是改写后的独立问题，历史主要服务于理解与连贯表达。

> **版本提示**：`RunnableWithMessageHistory` 在 LangChain 1.x 中依然可用（位于 `langchain_core.runnables.history`），适合纯 LCEL 链的场景。但框架主线已转向"检查点 + `thread_id`"：用 LangGraph 图或 `create_agent` 构建的应用，应把 `InMemorySaver`、`SqliteSaver` 等检查点后端传给图或智能体，调用时在 `config` 中携带 `configurable.thread_id`，由运行时按线程保存全部状态（详见第 11 章）。检查点方案的优势是历史、中间步骤与中断恢复统一管理，不必为每种链单独维护 history 存取逻辑。

```python
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import RedisChatMessageHistory

def get_session_history(session_id: str) -> RedisChatMessageHistory:
    """获取会话历史"""
    return RedisChatMessageHistory(
        session_id=session_id,
        url="redis://localhost:6379",
        key_prefix="rag:",
    )

# 带记忆的 RAG 链
rag_chain_with_history = RunnableWithMessageHistory(
    basic_rag_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history",
)

# 使用
result1 = rag_chain_with_history.invoke(
    {"question": "什么是机器学习？"},
    config={"configurable": {"session_id": "user-001"}},
)

result2 = rag_chain_with_history.invoke(
    {"question": "它和深度学习有什么关系？"},  # "它"指代上一轮的"机器学习"
    config={"configurable": {"session_id": "user-001"}},
)
```

### 15.3.3 带问题改写的 RAG 链

依赖对话历史的问题直接拿去检索，往往因为缺少关键词而召回不准。问题改写先结合历史把问题补全为独立查询，再用改写后的问题检索，最后把原始问题交给生成环节。

```python
from langchain_core.runnables import RunnableLambda

# 问题改写链
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个问题改写专家。根据对话历史，将用户的最新问题改写为一个独立的、完整的问题。

要求：
1. 补全代词指代（如"它"替换为对应实体）
2. 补充省略的上下文
3. 保持原意不变
4. 只输出改写后的问题，不要解释"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

rewrite_chain = rewrite_prompt | chat | StrOutputParser()

# 带问题改写的 RAG 链
def rewrite_and_retrieve(inputs: dict) -> dict:
    """先改写问题，再检索"""
    history = inputs.get("history", [])
    question = inputs["question"]

    # 有历史对话时先改写问题，无历史时直接使用原始问题
    if history:
        rewritten = rewrite_chain.invoke({
            "question": question,
            "history": history,
        })
    else:
        rewritten = question

    docs = retriever.invoke(rewritten)
    return {
        "context": format_docs(docs),
        "question": question,
        "rewritten_question": rewritten,
        "history": history,
    }

enhanced_rag_chain = (
    RunnableLambda(rewrite_and_retrieve)
    | rag_prompt
    | chat
    | StrOutputParser()
)
```

改写环节本身是一次额外模型调用，增加延迟与成本。判断是否需要改写，可以依据问题是否包含代词、省略或指代；首轮独立问题直接检索即可，避免不必要的调用。

### 15.3.4 检索后的重排与上下文构建

召回阶段追求覆盖面，重排阶段追求精确度。召回数量可以稍大（例如 10–20 条），经过重排后只取相关性最高的若干条进入上下文。重排可以使用交叉编码类重排模型，也可以先用规则排序；在资源受限的原型阶段，至少应做去重与长度截断。

上下文构建需要控制总长度：进入提示词的片段越多，Token 成本越高，注意力也越分散。保留条数应结合模型窗口、单次回答预留长度与检索质量共同确定；检索结果为空时，提示词应明确告知模型不要编造，由应用层返回"未找到相关资料"的友好提示。

上下文的排列顺序也会影响回答质量：相关性最高的片段优先放置，避免关键信息落在长上下文的中段被注意力稀释；每个片段保留来源与编号，使回答中的引用可以回溯到具体文档与位置。上下文拼接近近窗口上限时，应优先压缩冗余片段、合并重复内容，而不是简单截断尾部文档。

### 15.3.5 带工具扩展的 RAG 链

当知识库覆盖不足时，可以为 RAG 链路补充外部工具，例如公网搜索、计算器、内部系统查询。需要说明的是，包含工具调用循环的完整智能体流程应使用 `create_agent` 配合 LangGraph 编排；本节只展示工具定义与绑定方式，完整循环调度不在 LCEL 管道中手写。

```python
from langchain_core.tools import tool

@tool
def search_web(query: str) -> str:
    """在互联网上搜索信息。当知识库中没有相关信息时使用此工具。"""
    from langchain_community.tools.tavily_search import TavilySearchResults
    search = TavilySearchResults(max_results=3)
    return search.invoke(query)

@tool
def calculate(expression: str) -> str:
    """计算数学表达式。当需要精确计算时使用此工具。"""
    try:
        result = eval(expression)  # 生产环境应使用安全的计算方式
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算错误：{e}"

# 工具清单可传入 create_agent 挂载，由智能体在循环中决定是否调用
tools = [search_web, calculate]
```

工具接入 RAG 后，需要明确触发边界：先查知识库，知识库不足再调用外部工具；工具返回的内容同样需要标注来源，并纳入审计与可观测性记录。

---

## 15.4 RAG 评估与优化

### 15.4.1 最小可用评估方法

RAG 评估不需要一开始就搭建完整平台，最小可用方法可以分三步落地。

**第一步：建立小标注集**。选取 20–50 个有代表性的真实问题，每题记录标准答案要点与应当命中的文档编号。问题应覆盖事实查询、概念解释、制度条款、跨文档综合等类型，避免全是简单事实题。

**第二步：评估检索质量**。检查每题召回的文档是否包含标准答案所需内容，统计命中率与相关文档排名。检索问题优先于生成问题：如果上下文里根本没有正确资料，模型再强也无法答对。

**第三步：抽检生成质量**。按忠实度、相关性、完整性三个维度人工抽检回答，判断是否脱离上下文编造、是否答非所问、是否遗漏要点。早期可以人工评审，样本积累后再引入 LLM 辅助打分。

评估必须有基线：第一次运行的指标作为基线，后续每次调整分块、检索或提示词后复跑同一标注集，对比指标变化，避免凭感觉优化。

标注集本身需要分层构造。核心层是高频业务问题，覆盖最常见的问答路径；边界层是模糊问题、跨文档问题与资料缺失问题，用于检验兜底能力；回归层保留历史上出过错的案例，防止修复后再次复发。标注时标准答案应写清要点而非唯一措辞，相关文档编号用于检索定位。评审流程上，早期由人工逐条打分并讨论分歧，样本量积累后再用 LLM 辅助初筛、人工复核争议样本；评估结果按问题类型分组统计，而不是只看一个总分。

### 15.4.2 检索质量与生成质量评估

检索质量关注上下文是否包含回答所需信息，生成质量关注回答是否忠实、相关、完整。下面的示例用结构化输出分别评审检索相关性与生成质量。

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

eval_chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)

# 检索质量评估
retrieval_eval_prompt = ChatPromptTemplate.from_messages([
    ("system", """评估检索结果与问题的相关性。

评分标准：
- 5 分：完全相关，包含回答问题所需的所有信息
- 4 分：高度相关，包含大部分所需信息
- 3 分：部分相关，包含一些有用信息
- 2 分：略微相关，包含少量有用信息
- 1 分：不相关，没有有用信息

只输出分数（1-5 的整数）。"""),
    ("human", "问题：{question}\n\n检索结果：{context}"),
])

# 生成质量评估
generation_eval_prompt = ChatPromptTemplate.from_messages([
    ("system", """评估生成的回答质量。

评分维度：
1. 忠实度：回答是否基于参考资料，有无编造
2. 相关性：回答是否与问题相关
3. 完整性：回答是否完整覆盖问题

每个维度 1-5 分，输出 JSON 格式：{"faithfulness": X, "relevance": X, "completeness": X}"""),
    ("human", "问题：{question}\n\n参考资料：{context}\n\n回答：{answer}"),
])

def evaluate_rag(question: str, context: str, answer: str) -> dict:
    """评估 RAG 回答质量"""
    retrieval_score = (retrieval_eval_prompt | eval_chat | StrOutputParser()).invoke({
        "question": question,
        "context": context,
    })

    generation_scores = (generation_eval_prompt | eval_chat | StrOutputParser()).invoke({
        "question": question,
        "context": context,
        "answer": answer,
    })

    return {
        "retrieval_score": retrieval_score,
        "generation_scores": generation_scores,
    }
```

### 15.4.3 常见优化策略

**策略一：调整分块参数**。小分块检索更精确，但可能丢失上下文；大分块保留上下文，但会引入噪声。推荐中等分块配合父子文档检索：用小分块命中位置，返回对应的父文档作为上下文。

**策略二：混合检索**。向量检索擅长语义匹配，关键词检索（BM25）擅长专有名词、编号、术语精确匹配。两者加权融合可以互补。注意：`EnsembleRetriever` 属于历史能力，已移入 `langchain-classic`（需 `pip install langchain-classic`）；混合融合也可以在应用层自行实现。

```python
# 关键词检索（BM25）与向量检索加权融合的思路
from langchain_community.retrievers import BM25Retriever

vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
bm25_retriever = BM25Retriever.from_documents(chunked_docs, k=5)

# 两路召回后按权重融合；历史版 EnsembleRetriever 位于 langchain_classic.retrievers
```

**策略三：重排序**。召回较多候选后，用重排模型把最相关的文档前置，再截取 Top N；资源受限时至少做去重与长文本截断。

**策略四：查询扩展**。对复杂问题生成多个查询角度分别召回，合并去重后进入重排；查询扩展增加调用成本，适合模糊探索类问题，不适合所有查询。

### 15.4.4 失败点分布与定位

RAG 出问题时，先按链路阶段定位失败点，再选择对应优化手段，避免把所有问题都归结为"模型不好"。

```mermaid
flowchart LR
    A["加载失败：乱码缺表格"] --> B["切分失败：语义被切断"]
    B --> C["索引失败：重复或未持久化"]
    C --> D["检索失败：召回不足或噪声"]
    D --> E["重排失败：关键文档被挤出"]
    E --> F["生成失败：脱离上下文编造"]
```

<p align="center"><b>图 15-2 RAG 链路失败点分布</b></p>

定位方法与对应关系：检索不到相关文档，优先检查加载、切分与嵌入匹配；检索到了但回答不对，检查重排与上下文构建；回答与资料不符，检查提示词约束与忠实度。每类失败都应在标注集中保留典型案例，用于回归验证修复效果。

---

## 15.5 生产部署要点

### 15.5.1 应用封装

把链路参数、模型、向量库与历史存储收敛到应用配置中，对外暴露统一的查询接口。配置项包括片段参数、检索条数、检索类型、历史存储地址与持久化目录；模型名从环境变量读取，不在代码中硬编码。

```python
import os
from dataclasses import dataclass

@dataclass
class RAGConfig:
    """RAG 应用配置"""

    temperature: float = 0.0
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_top_k: int = 5
    retrieval_search_type: str = "mmr"
    redis_url: str = "redis://localhost:6379"
    chroma_persist_dir: str = "./chroma_db"
    max_history_turns: int = 10

class RAGApplication:
    """RAG 应用封装"""

    def __init__(self, config: RAGConfig = None):
        self.config = config or RAGConfig()
        self.chat = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL"),
            temperature=self.config.temperature,
        )
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self._init_vectorstore()
        self._init_chain()

    def _init_vectorstore(self):
        """初始化向量存储"""
        self.vs_manager = VectorStoreManager(
            persist_directory=self.config.chroma_persist_dir,
        )
        self.retriever = self.vs_manager.get_retriever(
            search_type=self.config.retrieval_search_type,
            search_kwargs={"k": self.config.retrieval_top_k},
        )

    def _init_chain(self):
        """初始化 RAG 链"""
        self.chain = (
            RunnableParallel({
                "context": self.retriever | format_docs,
                "question": RunnablePassthrough(),
            })
            | rag_prompt
            | self.chat
            | StrOutputParser()
        )

        self.chain_with_history = RunnableWithMessageHistory(
            self.chain,
            self._get_session_history,
            input_messages_key="question",
            history_messages_key="history",
        )

    def _get_session_history(self, session_id: str):
        """获取会话历史"""
        return RedisChatMessageHistory(
            session_id=session_id,
            url=self.config.redis_url,
        )

    def query(self, question: str, session_id: str = "default") -> str:
        """查询"""
        return self.chain_with_history.invoke(
            {"question": question},
            config={"configurable": {"session_id": session_id}},
        )

    async def aquery(self, question: str, session_id: str = "default") -> str:
        """异步查询"""
        return await self.chain_with_history.ainvoke(
            {"question": question},
            config={"configurable": {"session_id": session_id}},
        )

    def stream_query(self, question: str, session_id: str = "default"):
        """流式查询"""
        return self.chain_with_history.stream(
            {"question": question},
            config={"configurable": {"session_id": session_id}},
        )

# 使用
app = RAGApplication()
result = app.query("什么是机器学习？", session_id="user-001")
```

### 15.5.2 API 服务封装

对外接口通常提供同步查询、流式查询与文档上传三类端点。流式接口按 SSE 协议逐块推送；文档上传入口负责加载、切分与增量写入索引。

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import json

app_api = FastAPI(title="RAG API")
rag_app = RAGApplication()

@app_api.post("/query")
async def query(question: str, session_id: str = "default"):
    """同步查询接口"""
    result = rag_app.query(question, session_id)
    return {"answer": result, "session_id": session_id}

@app_api.post("/query/stream")
async def stream_query(question: str, session_id: str = "default"):
    """流式查询接口"""
    def generate():
        for chunk in rag_app.stream_query(question, session_id):
            yield f"data: {json.dumps({'chunk': chunk}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")

@app_api.post("/documents/upload")
async def upload_documents(file_path: str):
    """上传文档接口"""
    docs = DocumentLoaderFactory.load_file(file_path)
    chunked = SmartChunker().chunk_documents(docs)
    rag_app.vs_manager.add_documents(chunked)
    return {"status": "ok", "chunks_added": len(chunked)}
```

接口工程上还需要考虑幂等、并发与超时。查询接口本身是只读操作，重复调用不应产生副作用；文档上传接口需要处理重复文件与并发写入，避免同一文档被重复索引。服务端应设置请求超时与链路超时，防止下游模型或检索服务长时间挂起占用连接；批量导入文档时限制并发写入数量，避免压垮向量库。对外返回的错误信息应当区分"资料不足""服务繁忙""系统异常"等类型，便于调用方与监控系统分别处理。

### 15.5.3 生产环境检查清单

| 检查项 | 说明 |
|--------|------|
| 持久化存储 | 向量数据库使用持久化存储，索引重启后可恢复 |
| 会话管理 | 使用 Redis 或 SQL 存储会话历史，不依赖内存 |
| 错误处理 | 配置降级链与重试策略，区分可重试与不可重试错误 |
| 可观测性 | 接入追踪与自定义回调，记录 Token、延迟与工具调用 |
| 并发控制 | 批量处理限制并发数，避免触发外部服务限流 |
| 超时控制 | 设置请求超时与链路超时，避免长时间挂起 |
| 安全校验 | 工具输入校验、权限控制与敏感数据脱敏 |
| 日志记录 | 结构化日志，关键事件可检索，敏感内容不落盘 |
| 监控告警 | 监控错误率、延迟与 Token 消耗，配置分级告警 |
| 文档更新 | 支持增量索引，定期检查索引与源资料一致性 |

---

## 15.6 本章小结与避坑指南

### 核心要点回顾

1. **RAG 等于检索加生成**：先检索相关文档，再基于文档生成回答，链路可拆为八个阶段逐个优化。
2. **文档处理是基础**：加载、切分、向量化决定了检索质量的上限，切分参数需要按文档结构调整。
3. **检索策略是关键**：MMR、混合检索、重排序可以分别解决重复、关键词匹配与精度问题。
4. **记忆让对话连贯**：带记忆的 RAG 才能处理多轮对话中的指代与省略，检索前先做问题改写。
5. **评估是优化的前提**：建立小标注集，分别评估检索与生成质量，用基线对比判断优化是否有效。
6. **生产部署需要全面考虑**：持久化、错误处理、可观测性、安全、监控与索引更新缺一不可。

### 常见误区与避坑指南
**误区一：分块越大越好**

错误做法：片段长度设置过大，导致检索不精确、上下文噪声多。
正确做法：片段控制在 300–500 字量级，配合父子文档检索保留上下文。

**误区二：只用向量检索**

错误做法：仅依赖语义检索，专有名词与编号匹配能力弱。
正确做法：向量检索与关键词检索混合，兼顾语义与精确匹配。

**误区三：不评估就优化**

错误做法：凭感觉调整参数，没有标注集与基线。
正确做法：先建立小标注集，量化检索与生成质量，每次调整后复跑对比。

**误区四：忽略幻觉问题**

错误做法：信任模型的所有输出，不约束回答来源。
正确做法：提示词强调只基于参考资料回答，并做忠实度评估与引用追踪。

**误区五：不处理长对话**

错误做法：把所有历史都塞入上下文。
正确做法：用滑动窗口或摘要压缩控制历史长度，超长按策略裁剪。

**误区六：生产环境不用流式**

错误做法：等待完整响应再返回，用户长时间等待无反馈。
正确做法：使用流式输出逐块推送，改善交互体验。

**误区七：知识库不更新**

错误做法：建好索引后不再维护，资料过期仍留在库中。
正确做法：支持增量添加与失效删除，定期重建并核对索引一致性。
