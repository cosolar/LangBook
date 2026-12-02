# 附录M LangChain.js 跨语言开发入门

> 本附录为 JavaScript/TypeScript 开发者提供 LangChain.js 的快速入门，说明 LangChain.js 与 LangChain Python 的概念对应、语法差异与对照方式，以及如何在 Node.js 项目中集成 LangChain 能力。
>
> 重要说明：两套生态由同一项目维护，核心抽象保持对齐，但 **JS 包与 Python 包的版本号不是一一对应**，发布节奏也各自独立。本附录不标注 JS 包版本号；具体包名、版本与 API 以 js.langchain.com 与 npm 官方页面为准，Python 侧版本口径见附录 C。

---

## M.1 LangChain.js 概述

### M.1.1 什么是 LangChain.js

LangChain.js 是 LangChain 的 JavaScript/TypeScript 实现，提供与 Python 版对应的核心抽象（Runnable、提示词模板、聊天模型、智能体、检索），并针对 JavaScript 生态做了适配。

| 维度 | LangChain Python | LangChain.js |
|------|-----------------|--------------|
| 运行环境 | Python 3.13+ | Node.js 18+ / Bun / Deno |
| 安装方式 | pip / uv | npm / yarn / pnpm |
| 包管理 | PyPI | npm Registry |
| 异步基础 | asyncio | Web API（fetch）/ Event Stream |
| 类型系统 | Pydantic v2 | Zod / TypeScript |
| Web 框架 | FastAPI 等 | Next.js / Express / Hono |

### M.1.2 版本与对应关系说明

- 核心概念（Runnable、消息、文档、检索器、图编排）在两套生态之间保持同名或近义对应，学习 Python 侧的概念可以直接迁移到 JS 侧。
- 包间版本约束、最低运行时要求各自独立，**不能用 Python 侧的版本号去推断 JS 侧包版本**；遇到安装或类型问题时，先查 JS 官方文档与 npm 包页面。
- API 细节存在差异：例如 Python 用 `|` 串联 LCEL 管道，JS 用 `.pipe()`；校验模型用 Pydantic，JS 用 Zod。对照关系见 M.2.1。

### M.1.3 安装

```bash
# 使用 npm
npm install langchain @langchain/core @langchain/openai

# 使用 yarn
yarn add langchain @langchain/core @langchain/openai

# 使用 pnpm
pnpm add langchain @langchain/core @langchain/openai

# 可选：其他模型与向量库集成（包名以官方文档为准）
npm install @langchain/anthropic @langchain/google-genai @langchain/community
```

---

## M.2 核心概念与语法对照

### M.2.1 概念对应总表

| 概念 | Python 侧 | JS/TS 侧 | 对应说明 |
|------|-----------|----------|----------|
| 可运行组件 | `Runnable` | `Runnable`（`@langchain/core`） | 抽象一致，`invoke` / `ainvoke` / `stream` 方法对应 |
| 链式管道 | LCEL `|` 操作符 | `.pipe()` 方法 | 线性串联，对应 `RunnableSequence` |
| 结构化模型 | Pydantic `BaseModel` | Zod schema | 数据校验与输出 schema 生成 |
| 图编排 | LangGraph `StateGraph` | LangGraph.js `StateGraph` | Graph API 概念一致：State、Node、Edge、Compile |
| 消息类型 | `BaseMessage` | `BaseMessage`（`@langchain/core`） | human / ai / system / tool 角色一一对应 |
| 文档对象 | `Document` | `Document` | 页面内容与元数据结构对应 |
| 嵌入模型 | `Embeddings` | `Embeddings` | 接口方法一致 |
| 聊天模型 | `ChatOpenAI` | `ChatOpenAI`（`@langchain/openai`） | 类名与调用方法大体对应 |

### M.2.2 Chat Model 调用

**Python 版**：

```python
import os
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
response = llm.invoke("你好，今天天气怎么样？")
print(response.content)
```

**JavaScript/TypeScript 版**：

```typescript
import { ChatOpenAI } from "@langchain/openai";

const llm = new ChatOpenAI({
  model: process.env.OPENAI_MODEL,
  temperature: 0,
});
const response = await llm.invoke("你好，今天天气怎么样？");
console.log(response.content);
```

### M.2.3 Prompt Template

**Python 版**：

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("翻译成{language}：{text}")
chain = prompt | llm
result = chain.invoke({"language": "英文", "text": "你好世界"})
```

**JavaScript/TypeScript 版**：

```typescript
import { ChatPromptTemplate } from "@langchain/core/prompts";

const prompt = ChatPromptTemplate.fromTemplate("翻译成{language}：{text}");
const chain = prompt.pipe(llm);
const result = await chain.invoke({ language: "英文", text: "你好世界" });
```

### M.2.4 LCEL 管道操作符

**Python 版**（使用 `|` 操作符）：

```python
chain = prompt | llm | output_parser
```

**JavaScript/TypeScript 版**（使用 `.pipe()` 方法）：

```typescript
const chain = prompt.pipe(llm).pipe(outputParser);
```

### M.2.5 结构化输出

**Python 版**（Pydantic）：

```python
from pydantic import BaseModel, Field

class Movie(BaseModel):
    title: str = Field(description="电影名称")
    rating: int = Field(description="评分")

structured_llm = llm.with_structured_output(Movie)
```

**JavaScript/TypeScript 版**（Zod）：

```typescript
import { z } from "zod";

const MovieSchema = z.object({
  title: z.string().describe("电影名称"),
  rating: z.number().int().min(1).max(10).describe("评分"),
});

const structuredLlm = llm.withStructuredOutput(MovieSchema);
```

### M.2.6 RAG 管道

**JavaScript/TypeScript 版 RAG**：

```typescript
import { OpenAIEmbeddings } from "@langchain/openai";
import { Chroma } from "@langchain/community/vectorstores/chroma";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";

// 文档加载与切分
const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});
const docs = await splitter.createDocuments([text]);

// 向量存储
const embeddings = new OpenAIEmbeddings();
const vectorStore = await Chroma.fromDocuments(docs, embeddings, {
  collectionName: "my_collection",
});

// 检索
const retriever = vectorStore.asRetriever(3);
const results = await retriever.invoke("用户问题");
```

### M.2.7 Agent 智能体

Python 主线的智能体入口是 `langchain.agents.create_agent`，通过模型、工具与中间件（middleware）组装执行骨架。JS 侧的智能体封装位于 LangGraph.js 与 `@langchain/agents` 相关包，函数命名与参数以官方文档为准；Python 侧的弃用状态与参数迁移结论不要直接套用到 JS 生态。

**JavaScript/TypeScript 示例**（工具定义与调用形态；智能体构造函数来自 LangGraph.js 或 `@langchain/agents` 相关包，具体名称与参数以 JS 官方文档为准）：

```typescript
import { TavilySearchResults } from "@langchain/community/tools/tavily_search";

const tools = [new TavilySearchResults({ maxResults: 3 })];

// 按 JS 官方文档接入智能体构造函数，传入 llm 与 tools
// const agent = <JS 侧智能体构造函数>({ llm, tools });

const result = await agent.invoke({
  messages: [{ role: "user", content: "介绍一下检索到的最新资料" }],
});
```

### M.2.8 一段 Python 代码对照到 JS 的完整示例

下面以"翻译管道"为例，展示从 Python 实现到 TypeScript 实现的逐项对照：模板构造对应 `from_template` / `fromTemplate`，管道连接对应 `|` / `.pipe()`，模型名统一从环境变量读取。

**Python 版**：

```python
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是简洁的翻译助手。"),
    ("human", "把下面句子翻译成{language}：{text}"),
])
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
chain = prompt | llm
result = chain.invoke({"language": "英文", "text": "你好世界"})
print(result.content)
```

**JavaScript/TypeScript 版**：

```typescript
import { ChatOpenAI } from "@langchain/openai";
import { ChatPromptTemplate } from "@langchain/core/prompts";

const prompt = ChatPromptTemplate.fromMessages([
  ["system", "你是简洁的翻译助手。"],
  ["human", "把下面句子翻译成{language}：{text}"],
]);
const llm = new ChatOpenAI({
  model: process.env.OPENAI_MODEL,
  temperature: 0,
});
const chain = prompt.pipe(llm);
const result = await chain.invoke({ language: "英文", text: "你好世界" });
console.log(result.content);
```

对照要点：消息角色数组一一对应；`os.getenv` 对应 `process.env`；同步阻塞调用在 JS 侧需要 `await`。

---

## M.3 与前端框架集成

### M.3.1 Next.js 集成（App Router）

```typescript
// app/api/chat/route.ts
import { NextRequest, NextResponse } from "next/server";
import { ChatOpenAI } from "@langchain/openai";
import { ChatPromptTemplate } from "@langchain/core/prompts";

export async function POST(req: NextRequest) {
  const { message } = await req.json();

  const llm = new ChatOpenAI({
    model: process.env.OPENAI_MODEL,
    temperature: 0,
  });

  const prompt = ChatPromptTemplate.fromMessages([
    ["system", "你是一个有用的 AI 助手。"],
    ["human", "{input}"],
  ]);

  const chain = prompt.pipe(llm);
  const response = await chain.invoke({ input: message });

  return NextResponse.json({ response: response.content });
}
```

### M.3.2 流式响应（Server-Sent Events）

```typescript
// app/api/chat/stream/route.ts
import { ChatOpenAI } from "@langchain/openai";
import { ChatPromptTemplate } from "@langchain/core/prompts";

export async function POST(req: Request) {
  const { message } = await req.json();

  const llm = new ChatOpenAI({
    model: process.env.OPENAI_MODEL,
    temperature: 0,
    streaming: true,
  });

  const prompt = ChatPromptTemplate.fromMessages([
    ["system", "你是一个有用的 AI 助手。"],
    ["human", "{input}"],
  ]);

  const chain = prompt.pipe(llm);
  const stream = await chain.stream({ input: message });

  // 返回 SSE 流
  const encoder = new TextEncoder();
  const readableStream = new ReadableStream({
    async start(controller) {
      for await (const chunk of stream) {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify({ content: chunk.content })}\n\n`));
      }
      controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      controller.close();
    },
  });

  return new Response(readableStream, {
    headers: {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
    },
  });
}
```

---

## M.4 包管理差异

下表为概念级对照，具体包名与子路径以 JS 官方文档和 npm 页面为准。

| 功能 | Python 包 | 对应的 npm 包（概念对照） |
|------|-----------|---------------|
| 核心框架 | `langchain` | `langchain` |
| 核心抽象 | `langchain-core` | `@langchain/core` |
| OpenAI | `langchain-openai` | `@langchain/openai` |
| Anthropic | `langchain-anthropic` | `@langchain/anthropic` |
| Google | `langchain-google-genai` | `@langchain/google-genai` |
| 向量库集成 | `langchain-chroma` 等 | `@langchain/community`（部分） |
| 嵌入与加载器 | `langchain-community` | `@langchain/community` |
| 文本切分器 | `langchain-text-splitters` | `langchain/text_splitter` |
| 图编排 | `langgraph` | `@langchain/langgraph` |

---

## M.5 两套生态的对应关系

从分层视角看，Python 与 JS 两侧在核心抽象、类型校验、图编排和模型集成四个层面逐一对应，如图 M-1 所示。

```mermaid
flowchart LR
    subgraph PY["Python 生态"]
        P1["Runnable / LCEL"]
        P2["Pydantic"]
        P3["LangGraph StateGraph"]
        P4["langchain-openai 等"]
    end
    subgraph JS["JS/TS 生态"]
        J1["Runnable / .pipe()"]
        J2["Zod"]
        J3["LangGraph.js StateGraph"]
        J4["@langchain/openai 等"]
    end
    P1 --- J1
    P2 --- J2
    P3 --- J3
    P4 --- J4
```

<p align="center"><b>图 M-1 Python 与 JS 生态对应关系</b></p>

---

## M.6 环境变量配置

```bash
# .env.local（Next.js）
OPENAI_API_KEY=sk-your-key-here
ANTHROPIC_API_KEY=sk-ant-your-key-here
TAVILY_API_KEY=tvly-your-key-here

# 浏览器端安全注意：
# 客户端代码中不要包含 API Key
# 所有 LLM 调用应在 Server Components 或 API Routes 中执行
```

---

## M.7 推荐学习资源

### M.7.1 官方文档

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain.js 官方文档 | https://js.langchain.com/ | 完整的 JavaScript SDK 文档 |
| LangChain.js API 参考 | https://api.js.langchain.com/ | API 参考文档 |
| LangGraph.js 文档 | https://langchain-ai.github.io/langgraphjs/ | LangGraph JS SDK |
| GitHub 仓库 | https://github.com/langchain-ai/langchainjs | 源码与 Issue |

### M.7.2 教程与示例

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain.js 快速开始 | https://js.langchain.com/docs/get_started/ | 官方入门指南 |
| Next.js + LangChain 教程 | https://js.langchain.com/docs/tutorials/llm_chain/ | 集成 Next.js 示例 |
| Vercel AI SDK + LangChain | https://sdk.vercel.ai/providers/langchain | Vercel AI SDK 集成 |
| LangChain.js Cookbook | https://github.com/langchain-ai/langchainjs/tree/main/examples | 官方示例集 |

### M.7.3 视频资源

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain.js 入门（YouTube） | https://www.youtube.com/results?search_query=langchain.js+tutorial | 搜索英文教程 |
| Next.js AI 全栈开发（B站） | https://search.bilibili.com/all?keyword=LangChain.js | 搜索中文教程 |
| Vercel AI 应用开发 | https://www.youtube.com/@VercelHQ | Vercel 官方频道 |

### M.7.4 社区资源

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain.js Discord | https://discord.com/invite/langchain | 官方 Discord（#js 频道） |
| LangChain.js GitHub Discussions | https://github.com/langchain-ai/langchainjs/discussions | 社区讨论 |
| npm 包页面 | https://www.npmjs.com/package/langchain | LangChain.js npm |

### M.7.5 相关框架与工具

| 资源 | 链接 | 说明 |
|------|------|------|
| Next.js | https://nextjs.org/ | React 全栈框架 |
| Vercel AI SDK | https://sdk.vercel.ai/ | AI 应用 SDK（支持 LangChain） |
| Hono | https://hono.dev/ | 轻量级 Web 框架 |
| Express | https://expressjs.com/ | Node.js Web 框架 |
| Zod | https://zod.dev/ | TypeScript 数据校验（对标 Pydantic） |

---

> **适用场景**：正在使用 Node.js/TypeScript 构建全栈应用，需要在前端或边缘运行时集成 LLM 能力；团队以 JavaScript/TypeScript 为主要技术栈；或正在使用 Next.js、Vercel 等生态构建 AI 应用。对于纯后端数据处理、机器学习工作流等场景，LangChain Python 仍是更成熟的选择。

---

*本附录不标注 JS 包版本号；Python 侧版本口径见附录 C，JS 侧以 js.langchain.com 与 npm 官方页面为准。*
