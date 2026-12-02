# 附录A Python异步编程速查

> 本附录为读者提供Python异步编程的快速参考，涵盖async/await核心语法、asyncio标准库常用API、常见异步模式，以及LangChain/LangGraph中异步编程的最佳实践。

---

## A.1 核心概念速览

### A.1.1 async/await 语法

| 概念 | 语法 | 说明 |
|------|------|------|
| 协程函数 | `async def func():` | 定义一个协程函数，调用后返回协程对象 |
| 协程调用 | `await func()` | 等待协程执行完成 |
| 事件循环 | `asyncio.run(main())` | 启动事件循环并运行主协程 |
| 任务创建 | `asyncio.create_task(coro())` | 将协程包装为Task，并发调度 |
| 任务等待 | `asyncio.gather(*tasks)` | 并发等待多个任务完成 |
| 超时控制 | `asyncio.wait_for(coro, timeout)` | 设置协程执行超时时间 |
| 异步生成器 | `async for item in async_gen()` | 异步迭代 |
| 异步上下文管理器 | `async with async_context():` | 异步资源管理 |

事件循环（Event Loop）是异步编程的调度核心：协程提交后进入就绪队列，由事件循环逐个调度；遇到 IO 等待时挂起当前任务并切换到其他任务，IO 完成后再由回调唤醒重新入队，最后通过 `gather` 汇总结果，如图 A-1 所示。

```mermaid
flowchart TD
    A["提交协程对象"] --> B["事件循环注册任务"]
    B --> C["就绪任务队列"]
    C --> D["调度执行 Task"]
    D --> E{"是否遇到 IO 等待"}
    E -->|"否"| F["任务完成"]
    E -->|"是"| G["挂起当前任务"]
    G --> H["事件循环转去执行其他任务"]
    H --> C
    G --> I["IO 完成后回调唤醒"]
    I --> C
    F --> J["汇总结果 gather"]
```

<p align="center"><b>图 A-1 事件循环与异步任务调度流程</b></p>

### A.1.2 基本示例

```python
import asyncio

async def fetch_data(url: str) -> dict:
    """模拟异步获取数据"""
    await asyncio.sleep(1)  # 模拟网络IO
    return {"url": url, "data": "模拟数据"}

async def main():
    # 方式1：顺序执行
    result1 = await fetch_data("https://api.example.com/1")
    
    # 方式2：并发执行
    task2 = asyncio.create_task(fetch_data("https://api.example.com/2"))
    task3 = asyncio.create_task(fetch_data("https://api.example.com/3"))
    results = await asyncio.gather(task2, task3)
    
    return result1, results

# 运行
asyncio.run(main())
```

---

## A.2 asyncio 常用API速查

| API | 签名 | 用途 |
|-----|------|------|
| `asyncio.run()` | `run(main, *, debug=False)` | 最高层入口，创建事件循环并运行 |
| `asyncio.create_task()` | `create_task(coro, *, name=None)` | 创建Task，立即调度 |
| `asyncio.gather()` | `gather(*aws, return_exceptions=False)` | 并发执行多个awaitable |
| `asyncio.wait_for()` | `wait_for(aw, timeout)` | 设置超时，超时抛出TimeoutError |
| `asyncio.shield()` | `shield(aw)` | 保护协程不被取消 |
| `asyncio.sleep()` | `sleep(delay, result=None)` | 休眠，让出事件循环 |
| `asyncio.to_thread()` | `to_thread(func, /, *args)` | 在独立线程中运行同步函数 |
| `asyncio.Queue()` | `Queue(maxsize=0)` | 异步队列，支持生产-消费模式 |
| `asyncio.Semaphore()` | `Semaphore(value)` | 异步信号量，控制并发数 |
| `asyncio.Event()` | `Event()` | 异步事件，等待某个条件触发 |
| `asyncio.Lock()` | `Lock()` | 异步锁，保护共享资源 |

---

## A.3 常见异步模式

### A.3.1 并发控制：限定最大并发数

```python
semaphore = asyncio.Semaphore(5)  # 最多5个并发

async def safe_fetch(url: str) -> dict:
    async with semaphore:
        return await fetch_data(url)

async def main():
    urls = [f"https://api.example.com/{i}" for i in range(100)]
    tasks = [safe_fetch(url) for url in urls]
    results = await asyncio.gather(*tasks)
```

### A.3.2 超时与降级

```python
async def fetch_with_timeout(url: str, timeout: float = 5.0) -> dict | None:
    try:
        result = await asyncio.wait_for(fetch_data(url), timeout=timeout)
        return result
    except asyncio.TimeoutError:
        print(f"请求 {url} 超时，返回降级结果")
        return {"url": url, "data": None, "error": "timeout"}
```

### A.3.3 生产者-消费者模式

```python
import asyncio
from asyncio import Queue

async def producer(queue: Queue, count: int):
    for i in range(count):
        await queue.put(f"任务-{i}")
        await asyncio.sleep(0.1)
    await queue.put(None)  # 哨兵值

async def consumer(queue: Queue, name: str):
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            break
        print(f"[{name}] 处理: {item}")
        await asyncio.sleep(0.5)
        queue.task_done()

async def main():
    queue: Queue = Queue(maxsize=20)
    producers = [asyncio.create_task(producer(queue, 10))]
    consumers = [asyncio.create_task(consumer(queue, f"Worker-{i}")) for i in range(3)]
    await asyncio.gather(*producers)
    await queue.join()  # 等待所有任务处理完成
    for c in consumers:
        c.cancel()
```

---

## A.4 LangChain/LangGraph 中的异步编程

### A.4.1 Runnable的异步方法等价表

LangChain 的 Runnable 接口为每个同步方法提供了对应的异步版本。本节示例中的模型名统一从环境变量 `OPENAI_MODEL` 读取，需先按前言 0.5 节配置 `.env`，不要在代码中硬编码具体模型型号：

| 同步方法 | 异步方法 | 说明 |
|----------|----------|------|
| `runnable.invoke(input)` | `await runnable.ainvoke(input)` | 单次调用 |
| `runnable.stream(input)` | `async for chunk in runnable.astream(input)` | 流式输出 |
| `runnable.batch(inputs)` | `await runnable.abatch(inputs)` | 批量调用 |
| `runnable.stream_events(input)` | `async for event in runnable.astream_events(input)` | 事件流 |

### A.4.2 异步链式调用

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# 同步
def sync_chain(query: str) -> str:
    prompt = ChatPromptTemplate.from_template("回答：{query}")
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    chain = prompt | llm
    return chain.invoke({"query": query})

# 异步（推荐用于生产环境）
async def async_chain(query: str) -> str:
    prompt = ChatPromptTemplate.from_template("回答：{query}")
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    chain = prompt | llm
    return await chain.ainvoke({"query": query})
```

### A.4.3 异步流式输出

```python
import os

async def async_stream(query: str):
    prompt = ChatPromptTemplate.from_template("回答：{query}")
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0, streaming=True)
    chain = prompt | llm
    async for chunk in chain.astream({"query": query}):
        print(chunk.content, end="", flush=True)
```

### A.4.4 异步批量处理

```python
import os

async def async_batch(queries: list[str]) -> list[str]:
    prompt = ChatPromptTemplate.from_template("回答：{query}")
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    chain = prompt | llm
    inputs = [{"query": q} for q in queries]
    results = await chain.abatch(inputs)
    return [r.content for r in results]
```

### A.4.5 LangGraph 异步节点

```python
import os

from langgraph.graph import StateGraph, MessagesState

async def async_node(state: MessagesState) -> MessagesState:
    """LangGraph 中的异步节点"""
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
    response = await llm.ainvoke(state["messages"])
    return {"messages": [response]}

# 异步运行 LangGraph
async def run_graph():
    graph = StateGraph(MessagesState)
    graph.add_node("model", async_node)
    graph.set_entry_point("model")
    graph.set_finish_point("model")
    app = graph.compile()
    return await app.ainvoke({"messages": [("human", "你好")]})
```

---

## A.5 性能优化技巧

| 技巧 | 说明 |
|------|------|
| **复用事件循环** | 在FastAPI/Flask等Web框架中，不要调用`asyncio.run()`，使用框架自带的事件循环 |
| **连接池复用** | 对httpx、aiohttp等HTTP客户端复用Client Session，避免重复创建 |
| **批量优于并发** | LangChain的`abatch`方法内部做了优化，优于手动`gather` |
| **控制并发度** | 使用Semaphore或自定义并发控制器防止API限流 |
| **超时必设** | 所有异步调用都应设置合理的超时，避免任务挂起 |
| **异常处理** | 在`asyncio.gather`中设置`return_exceptions=True`避免单个失败影响整体 |
| **线程池封装** | 使用`asyncio.to_thread()`将CPU密集型操作移到线程池中执行 |

---

## A.6 推荐学习资源

### A.6.1 官方文档

| 资源 | 链接 | 说明 |
|------|------|------|
| Python asyncio 官方文档 | https://docs.python.org/zh-cn/3/library/asyncio.html | Python官方异步编程文档（中文版） |
| Python 协程与异步编程指南 | https://docs.python.org/zh-cn/3/library/asyncio-task.html | 协程、Task、Future的使用指南 |
| asyncio API参考 | https://docs.python.org/3/library/asyncio-api-index.html | 完整API索引 |

### A.6.2 教程与文章

| 资源 | 链接 | 说明 |
|------|------|------|
| Real Python Async IO Tutorial | https://realpython.com/async-io-python/ | 英文最经典的异步IO教程，从入门到进阶 |
| Python异步编程入门（廖雪峰） | https://www.liaoxuefeng.com/wiki/1016959663602400/1017968846697792 | 中文异步编程入门教程 |
| asyncio 官方示例 | https://docs.python.org/3/library/asyncio-examples.html | 官方提供的asyncio使用示例 |
| Python异步编程模式（掘金） | https://juejin.cn/post/6844904070441328647 | 中文实战异步编程模式总结 |

### A.6.3 书籍

| 资源 | 链接 | 说明 |
|------|------|------|
| 《Python异步编程实战》 | https://www.oreilly.com/library/view/using-asyncio-in/9781492075325/ | O'Reilly出版，深入理解asyncio设计 |
| 《Fluent Python》第22章 | https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/ | 《流畅的Python》第2版第22章详述异步编程 |

### A.6.4 视频与课程

| 资源 | 链接 | 说明 |
|------|------|------|
| asyncio 深入理解（B站） | https://www.bilibili.com/video/BV1s54y1R7Kf | B站中文asyncio原理讲解视频 |
| Python异步编程全攻略 | https://www.youtube.com/watch?v=t5Bo1Je9EmQ | YouTube英文asyncio完整教程 |
| 莫烦Python异步教程 | https://mofanpy.com/tutorials/python-basic/asyncio/ | 中文入门级异步编程教程 |

### A.6.5 工具与框架

| 资源 | 链接 | 说明 |
|------|------|------|
| aiohttp（异步HTTP客户端/服务器） | https://docs.aiohttp.org/ | Python最流行的异步HTTP框架 |
| httpx（支持异步的HTTP客户端） | https://www.python-httpx.org/ | 同时支持同步和异步的HTTP客户端 |
| FastAPI（异步Web框架） | https://fastapi.tiangolo.com/ | 基于asyncio的高性能Web框架 |

---

> **温馨提示**：LangChain/LangGraph的所有API都已提供同步和异步两个版本。在生产环境中，建议优先使用异步版本（`ainvoke`、`astream`、`abatch`），以充分利用异步IO的并发优势。对于涉及大量IO操作的RAG管道和智能体应用，合理的异步编程可以显著提升吞吐量。

---

*本附录示例基于 Python 3.13+ 与 LangChain 1.x / LangGraph 1.x；包间版本约束见附录 C。*
