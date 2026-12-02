# 第13章 Tools与Toolkits：工具集成与开发

> **章节概述**：工具（Tool）是大模型与外部世界交互的桥梁——它让大模型从"只能生成文本"进化为"能够执行操作"。从搜索引擎、数据库查询，到 API 调用、代码执行，工具赋予了大模型真正的行动能力。本章从 Tool 的核心抽象讲起，依次说明工具定义协议、参数校验与错误回传、内置工具的适用边界、自定义工具的三种开发方式、Toolkit 的组织与封装、动态工具选择，以及工具结果过长时的处理策略。工具选择的准确率并不只取决于模型能力，更取决于工具描述、参数 schema 与分组设计；本章同时给出工具选择失败的常见原因与排查路径。
>
> **前置知识**：第5章 Model I/O、第12章 Chains 与 LCEL
>
> **学习目标**：
> - 理解 Tool 的核心抽象与设计哲学，分清 Tool 与 Function Calling 的关系
> - 掌握 `@tool` 装饰器、`BaseTool` 继承、`StructuredTool` 三种自定义方式
> - 掌握参数校验、错误回传与长结果截断等工程化处理
> - 理解 Toolkit 的封装模式、组织方式与自定义开发方法
> - 掌握工具数量控制、动态工具选择与常见选择失败的排查思路
> - 理解工具权限与安全的底线要求

---

## 13.1 Tool 的核心抽象与设计哲学

### 13.1.1 为什么需要 Tool

大模型本质上是一个文本生成器：它依据训练得到的概率分布输出下一段文本，自身不能访问实时系统、不能执行计算、不能触发外部操作。在大量真实场景中，仅靠生成文本无法完成任务，工具正是为弥补这一根本限制而引入的抽象。工具的核心价值体现在四个方面。

第一，**突破文本限制**。模型可以通过工具执行实际操作，例如查询数据库、调用内部 API、向工单系统写入记录，把语言能力延伸为业务系统的操作入口。

第二，**获取实时信息**。模型训练数据存在截止时间，无法回答发布之后发生的事件；搜索工具、文档检索工具、业务数据库工具可以在运行时取到最新数据。

第三，**提供精确计算**。大模型的数值运算与符号推理并不可靠，涉及金额、统计、公式求解时，应由计算器、代码解释器等工具给出确定性结果，模型只负责组织语言。

第四，**接入既有系统**。企业已有的订单、客户、库存、审批等能力都封装在内部系统中，工具层把这些能力以标准化接口暴露给模型，使大模型成为既有系统之上的智能入口，而不是另起一套业务实现。

需要强调的是，工具不是"模型的一部分"，而是模型在推理过程中可以调用的外部能力。模型负责判断"要不要调用、调用哪个、参数填什么"，工具负责"按照约定把事情做完并返回结果"，两者职责边界清晰。

### 13.1.2 Tool 的核心抽象

在 LangChain 中，一个工具由四个核心要素构成，理解这四个要素是开发工具的前提。

- **名称（name）**：工具的唯一标识。模型在返回工具调用请求时，通过名称指定要调用的工具，因此名称应当稳定、表意明确，避免在运行时随意改动。
- **描述（description）**：工具的功能说明。模型主要依据描述判断当前任务是否适合调用该工具，描述的质量直接决定选择准确率。
- **参数模式（args_schema）**：工具输入参数的定义，使用 Pydantic 模型描述每个参数的类型、含义与约束。模型据此生成结构化参数，运行时据此做校验。
- **执行函数（func）**：工具的实际执行逻辑，接收参数并返回字符串或结构化结果。

除上述要素外，工具还可以配置 `return_direct`：为 `True` 时工具结果直接返回给用户，不再经过模型二次组织；为 `False`（默认）时工具结果回填给模型，由模型结合上下文生成最终回答。两种模式的取舍取决于工具结果是否已经是面向用户的最终产物。

```python
from langchain_core.tools import tool
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    """搜索工具的输入模式"""

    query: str = Field(description="搜索关键词")
    max_results: int = Field(default=5, description="最大结果数")

@tool("search_engine", args_schema=SearchInput)
def search_engine(query: str, max_results: int = 5) -> str:
    """在互联网上搜索信息，返回相关结果。

    当需要获取最新信息、事实性知识或实时数据时使用此工具。
    """
    # 实际实现中调用搜索 API
    return f"搜索'{query}'的前{max_results}条结果..."
```

### 13.1.3 Tool 与 Function Calling 的关系

Tool 是 LangChain 层面对工具能力的统一抽象，Function Calling 是各家模型 API 提供的工具调用协议。两者不是同一层的概念：LangChain 的 Tool 会在发送请求前自动转换为目标模型支持的工具格式，模型返回的工具调用请求再被统一解析回 LangChain 的内部结构。

典型转换链路如下：LangChain 工具定义先被转换为模型 API 的 `tools` 字段，请求携带工具清单发送给模型；模型判断需要调用工具时，返回结构化的工具名称与参数；LangChain 运行时解析该请求，执行对应工具，并把结果以工具消息的形式回填到对话中。

这种抽象屏蔽了不同厂商协议之间的差异：不同模型对参数 schema 的表达、工具调用消息的格式并不完全一致，上层工具定义保持同一套写法即可切换模型。反过来，在排错时也应当区分两个层面的问题——工具选择错误可能出在描述与 schema，参数解析失败或格式不被接受则可能是模型协议兼容问题，需要分别定位。

### 13.1.4 工具定义协议：docstring、类型标注与 schema 约束

使用 `@tool` 装饰器时，工具的名称、描述与参数 schema 并不是手写拼凑的，而是从函数签名、类型标注与文档字符串（docstring）中自动提取。理解这套提取规则，才能写出被模型正确理解的工具。

**名称来源**：默认使用函数名；也可以在装饰器中显式传入第一个字符串参数覆盖。名称建议使用小写字母与下划线，见名知义，例如 `query_order` 优于 `do_stuff`。

**描述来源**：docstring 的第一行作为工具的功能描述，模型正是依据这行文字判断工具用途。描述应当说明"做什么"与"什么时候用"，而不是只写一个空泛的名词。docstring 中 `Args:` 段落对每个参数的说明，会被补充进参数 schema 的描述。

**参数模式来源**：每个参数的类型由 Python 类型标注决定，参数含义由 `Field(description=...)` 或 docstring 参数说明补充。可选参数应当给出默认值；枚举类取值建议在描述中列出可选项。

**约束与常见错误**：

| 问题 | 表现 | 正确做法 |
|------|------|----------|
| 缺少类型标注 | 模型无法确定参数类型，生成的参数格式不稳定 | 为每个参数补充明确类型，必要时用 Pydantic 模型约束 |
| 描述为空或过于简略 | 模型在多个工具之间无法区分，容易误选 | 首行写清用途与适用场景，参数说明写清取值含义 |
| 参数名前后不一致 | 函数签名、schema、docstring 三者名称对不上 | 三处保持同名，避免运行时参数绑定失败 |
| 把内部实现细节写进描述 | 描述泄露私有约定，干扰模型判断 | 描述面向调用方，只写外部可见的行为与输入输出 |
| 返回值类型不清 | 模型不知道结果中包含什么信息 | 返回结构化、带字段名的文本，说明结果内容 |

参数模式基于 Pydantic v2 定义，复杂的嵌套结构、枚举、长度与范围约束都可以在 schema 层表达。把约束写进 schema，比在执行函数里临时判断更可靠：运行时会先按 schema 校验参数，不合法的请求在进入执行逻辑前就被拦截。

---

## 13.2 内置工具详解

LangChain 生态提供了一批开箱即用的工具，覆盖常见的外部能力。需要注意，多数内置工具位于 `langchain-community` 包，依赖对应的第三方服务或 SDK；引入前应确认服务凭证、配额与网络可达性。

### 13.2.1 搜索工具

搜索工具用于获取互联网上的最新信息与通用事实。以 Tavily 搜索为例，它面向大模型问答场景返回摘要化结果：

```python
import os

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_openai import ChatOpenAI

# 模型名从环境变量 OPENAI_MODEL 读取，配置方式见 0.5 节
search = TavilySearchResults(max_results=5)

# 直接调用工具
results = search.invoke("Python 最新版本")
print(results)

# 绑定到模型后由模型决定是否调用
chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0.0)
chat_with_tools = chat.bind_tools([search])

response = chat_with_tools.invoke("Python 最新版本是什么？")
```

搜索工具适合时效性强、知识库未覆盖的问题。取舍上需要权衡：搜索结果质量取决于检索服务本身，返回内容可能包含噪声；在企业内网场景中，应优先接入内部文档检索工具，而不是直接调用公网搜索。

### 13.2.2 Python REPL 工具

Python REPL 工具可以在受控环境中执行代码，适合数值计算、数据处理与动态脚本场景。

```python
from langchain_experimental.tools import PythonREPLTool  # pip install langchain-experimental

python_repl = PythonREPLTool()

# 执行 Python 代码
result = python_repl.invoke("print(2 ** 10)")
print(result)  # 1024
```

这是风险最高的一类工具：代码执行能力意味着模型生成的任何指令都会被真实运行。生产环境必须在沙箱、容器或隔离解释器中执行，限制文件系统、网络与系统调用权限，并对执行时长与输出长度设限。面向外部用户的场景，不建议直接开放通用代码执行工具。

### 13.2.3 请求工具

请求工具封装了对外部 HTTP 接口的调用，支持 GET 与 POST 方法，用于对接第三方 REST API。

```python
from langchain_community.tools import RequestsGetTool, RequestsPostTool
from langchain_community.utilities import TextRequestsWrapper

requests = TextRequestsWrapper()

get_tool = RequestsGetTool(requests_wrapper=requests)
post_tool = RequestsPostTool(requests_wrapper=requests)

# 发送 GET 请求
result = get_tool.invoke({"url": "https://api.example.com/data", "output_instructions": "返回 JSON"})
```

使用请求工具时，URL 与请求体不应完全由模型自由填写。常见做法是在工具内部固定接口前缀与参数结构，模型只填写业务参数；同时对域名做白名单校验，避免被诱导访问内部地址或敏感接口。

### 13.2.4 Wikipedia 工具

Wikipedia 工具用于查询公开百科条目，适合概念解释、历史人物、术语定义等静态知识场景。

```python
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

result = wikipedia.invoke("Artificial Intelligence")
print(result)
```

百科类工具的内容相对稳定，但存在语言覆盖不全、条目更新滞后的问题。作为补充知识来源可以，不宜作为唯一事实依据；涉及精确数据时仍应回到权威数据库或检索工具。

### 13.2.5 SQL 数据库工具

SQL 数据库工具把数据库查询能力暴露给模型，支持表结构探查与只读查询。

```python
from langchain_community.tools import QuerySQLDataBaseTool
from langchain_community.utilities import SQLDatabase

db = SQLDatabase.from_uri("sqlite:///example.db")

query_tool = QuerySQLDataBaseTool(db=db)

result = query_tool.invoke("SELECT * FROM users LIMIT 5")
print(result)
```

数据库工具是企业场景中最常用的内置工具之一，也是安全审查的重点：必须限制为只读账号，禁止写操作与 DDL 语句；查询应设置行数上限与超时；返回结果在进入上下文前需要截断（见 13.3.7 节）。

---

## 13.3 自定义工具开发

### 13.3.1 使用 `@tool` 装饰器

`@tool` 装饰器是最简单的自定义工具方式，适合函数逻辑明确、参数结构常规的场景。装饰器会从函数签名与 docstring 自动生成工具元数据，开发时只需关注执行逻辑本身。

```python
from langchain_core.tools import tool

@tool
def calculate_bmi(weight_kg: float, height_m: float) -> str:
    """计算 BMI 指数。

    Args:
        weight_kg: 体重（千克）
        height_m: 身高（米）

    Returns:
        BMI 值和健康评估
    """
    bmi = weight_kg / (height_m ** 2)
    if bmi < 18.5:
        category = "偏瘦"
    elif bmi < 24:
        category = "正常"
    elif bmi < 28:
        category = "偏胖"
    else:
        category = "肥胖"
    return f"BMI: {bmi:.1f}，健康评估：{category}"

# 使用
result = calculate_bmi.invoke({"weight_kg": 70, "height_m": 1.75})
print(result)  # BMI: 22.9，健康评估：正常
```

选择装饰器方式时，函数应当是无状态的：工具本身不保存跨调用的业务状态，连接、凭证等配置通过工具实例或外部依赖注入。

### 13.3.2 使用 `BaseTool` 继承

当需要更精细的控制——例如携带配置参数、复用公共连接、分别实现同步与异步逻辑——可以继承 `BaseTool` 类，显式声明名称、描述、参数模式与执行方法。

```python
from typing import Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

class WeatherInput(BaseModel):
    """天气查询工具的输入模式"""

    city: str = Field(description="城市名称")
    unit: str = Field(default="celsius", description="温度单位：celsius 或 fahrenheit")

class WeatherTool(BaseTool):
    """天气查询工具"""

    name: str = "weather"
    description: str = "查询指定城市的天气信息，包括温度、湿度、天气状况"
    args_schema: Type[BaseModel] = WeatherInput

    api_key: str = ""  # 工具的配置参数

    def _run(self, city: str, unit: str = "celsius") -> str:
        """同步执行"""
        # 实际实现中调用天气 API
        return f"{city}当前天气：晴，温度 25{'°C' if unit == 'celsius' else '°F'}，湿度 60%"

    async def _arun(self, city: str, unit: str = "celsius") -> str:
        """异步执行"""
        # 异步调用天气 API
        return f"{city}当前天气：晴，温度 25{'°C' if unit == 'celsius' else '°F'}，湿度 60%"

# 使用
weather = WeatherTool(api_key="your-api-key")
result = weather.invoke({"city": "北京"})
print(result)
```

继承方式适合需要在工具类内部封装连接池、缓存、鉴权等公共逻辑的场景。同步环境实现 `_run`，异步环境实现 `_arun`；在高并发服务中，应当优先提供异步实现，避免阻塞事件循环。

### 13.3.3 StructuredTool

`StructuredTool` 提供了介于装饰器与继承之间的创建方式：执行函数是普通 Python 函数，工具元数据在创建时显式传入，适合把已有函数包装成工具、或需要在运行时动态组装工具的场景。

```python
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

class EmailInput(BaseModel):
    """发送邮件工具的输入模式"""

    to: str = Field(description="收件人邮箱地址")
    subject: str = Field(description="邮件主题")
    body: str = Field(description="邮件正文")

def send_email(to: str, subject: str, body: str) -> str:
    """发送邮件的实际逻辑"""
    # 实际实现中调用邮件 API
    return f"邮件已发送至 {to}，主题：{subject}"

email_tool = StructuredTool.from_function(
    func=send_email,
    name="send_email",
    description="发送电子邮件。当需要给某人发送邮件时使用此工具。",
    args_schema=EmailInput,
    return_direct=False,  # True 表示工具结果直接返回给用户，不经过模型
)

result = email_tool.invoke({
    "to": "user@example.com",
    "subject": "测试",
    "body": "这是一封测试邮件",
})
```

三种方式的选择可以按复杂度递进：单函数、常规参数用 `@tool`；需要配置与异步分离用 `BaseTool`；包装既有函数或动态组装用 `StructuredTool`。

### 13.3.4 异步工具

在异步应用中，工具内部往往需要发起网络请求、访问数据库，此时应当实现异步版本，让工具调用与应用的异步链路保持一致。

```python
import asyncio

import aiohttp
from langchain_core.tools import tool

@tool
async def async_web_fetch(url: str) -> str:
    """异步获取网页内容。

    Args:
        url: 要获取的网页 URL

    Returns:
        网页的文本内容
    """
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.text()

# 异步调用
result = await async_web_fetch.ainvoke({"url": "https://example.com"})
```

如果工具只实现了同步方法，在异步链路中被调用时，运行时通常会把同步执行放到线程池中处理；这会带来额外的线程调度开销，在高并发下吞吐受限。因此 IO 密集型工具应优先提供异步实现。

### 13.3.5 工具的返回类型设计

工具返回的内容会作为模型上下文的一部分，返回形式直接影响模型理解结果的能力。好的返回应当自解释：字段名清晰、单位明确、关键信息前置；只返回一个孤立数字，模型无法判断它代表价格、库存还是评分。

```python
# 推荐的返回：结构化、信息丰富
@tool
def search_product(product_name: str) -> str:
    """搜索商品信息"""
    return f"""商品：{product_name}
价格：99.00 元
库存：有货
评分：4.8/5.0
描述：高质量产品，用户好评如潮。"""

# 不推荐的返回：过于简单，模型无法理解数字含义
@tool
def search_product_bad(product_name: str) -> str:
    """搜索商品信息"""
    return "99.00"
```

返回内容还应包含必要的状态信息：成功时给出业务字段，失败时给出错误原因与可恢复建议。避免抛出未处理的裸异常——异常虽然会被运行时捕获，但模型拿到的通常是一段堆栈文本，不利于据此调整参数或换用其他工具。

### 13.3.6 参数校验与错误回传

工具入参来自模型生成，不可避免会出现类型不符、取值越界、缺少必填项等问题。健壮的工具需要在执行业务逻辑前做一层校验，并把校验结果以模型可理解的方式回传，而不是让异常直接中断链路。

**校验分层**：第一层是 schema 校验，由 Pydantic 在参数绑定阶段完成类型与必填检查；第二层是业务校验，包括取值范围、枚举白名单、格式合法性、权限归属等，在执行函数内完成。

**错误回传原则**：校验失败时返回一段结构化的错误说明，指明哪个参数不合法、合法取值是什么、应当如何修正。模型看到这样的回传后，可以在后续轮次中调整参数重试；如果只返回"参数错误"或抛出堆栈，模型往往只能放弃任务。

```python
from langchain_core.tools import tool

VALID_PRIORITIES = {"low", "medium", "high", "urgent"}

@tool
def create_ticket(customer_id: str, title: str, description: str,
                  priority: str = "medium") -> str:
    """创建客服工单。

    Args:
        customer_id: 客户编号
        title: 工单标题
        description: 问题描述
        priority: 优先级，可选 low、medium、high、urgent
    """
    # 业务校验：优先级枚举白名单
    if priority not in VALID_PRIORITIES:
        return (
            f"参数校验失败：priority 取值 '{priority}' 不合法，"
            f"合法取值为 {sorted(VALID_PRIORITIES)}，请调整后重试。"
        )

    if not title.strip() or not description.strip():
        return "参数校验失败：title 与 description 不能为空。"

    # 校验通过后执行实际创建逻辑
    return f"工单已创建：TKT-2024-001，优先级：{priority}"
```

**错误分级处理**：可以把错误分为可重试与不可重试两类。参数错误、临时网络抖动属于可重试错误，回传中说明原因，允许模型调整后再次尝试；权限不足、资源不存在属于不可重试错误，应明确告知模型不要再用同一参数重试。对于确实需要抛出的异常，应在工具内部记录日志，再返回面向模型的错误文本。

### 13.3.7 工具结果过长时的截断策略

数据库查询结果、网页正文、日志记录等工具返回可能很长。长结果不仅占用大量上下文 Token、推高成本，还会稀释模型对关键信息的注意力。工具层应当对返回长度有明确控制策略。

| 策略 | 做法 | 适用场景 | 局限 |
|------|------|----------|------|
| 长度截断 | 按字符或 Token 上限截取前部内容，注明已截断 | 结果结构简单、关键信息靠前 | 可能丢掉后部内容 |
| 摘要压缩 | 调用模型或规则提取结果中的关键条目 | 长文本、长日志 | 额外调用成本，摘要可能丢细节 |
| 分页返回 | 首屏返回概要与总数，需要时再取后续页 | 列表类查询、搜索结果 | 需要多轮交互取数 |
| 引用回查 | 只返回条目标识与摘要，详情通过二次工具调用获取 | 文档、订单等明细场景 | 链路变长，实现更复杂 |

截断时应保留结果的结构化骨架：字段名、条目数量、截断提示都应保留，不能只截一段无上下文的文本。截断阈值需要结合上下文预算设定，并在工具描述中说明返回内容的规模，便于模型判断是否还需要进一步取数。

---

## 13.4 Toolkits：工具集封装

### 13.4.1 Toolkit 的设计理念与组织方式

单个工具面向一项能力，而真实业务领域往往需要一组相互配合的工具：以数据库场景为例，通常需要探查表结构、查看表详情、执行只读查询等多个工具。Toolkit（工具集）把同一领域的工具打包在一起，提供统一的初始化与配置方式。

Toolkit 的组织方式有几个要点。**统一配置**：一组工具共享同一个连接、凭证或客户端实例，避免每个工具各自初始化。**依赖注入**：外部资源在 Toolkit 构建时传入，工具内部只消费这些依赖，便于测试与替换。**统一出口**：通过 `get_tools()` 方法返回工具列表，供智能体一次性挂载。**按域分组**：工具按业务领域划分 Toolkit，而不是把所有工具平铺在一个清单中。

| 维度 | 单独工具 | Toolkit |
|------|----------|---------|
| 粒度 | 单一功能 | 功能集合 |
| 配置 | 各自配置 | 统一配置、共享依赖 |
| 使用场景 | 简单任务 | 复杂领域、多步操作 |
| 示例 | 搜索工具 | SQL 数据库工具集 |

从工程角度看，Toolkit 也是一种边界划分：同一 Toolkit 内的工具共享业务上下文，跨 Toolkit 的工具之间不直接依赖，便于独立演进。

### 13.4.2 内置 Toolkit

生态提供了若干面向特定领域的内置 Toolkit，例如 SQL 数据库工具集与 Pandas 数据分析工具集。需要说明的是，`create_sql_agent`、`create_pandas_dataframe_agent` 这类一键封装属于早期社区辅助写法；在 v1 项目中，更推荐的方式是取出 Toolkit 的工具列表，通过 `create_agent` 挂载，由统一的智能体骨架编排。

```python
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase

db = SQLDatabase.from_uri("sqlite:///example.db")
toolkit = SQLDatabaseToolkit(db=db, llm=chat)

# 获取工具列表，交给 create_agent 挂载
tools = toolkit.get_tools()
# 通常包含：表列表查询、表结构查看、SQL 只读查询等工具
```

Pandas 工具集围绕 DataFrame 提供数据探查与分析工具，适合表格数据的交互式问答。无论使用哪种内置 Toolkit，都应当复查其中每个工具的权限边界：只读能力、返回行数、可访问数据范围都要与业务要求一致。

### 13.4.3 自定义 Toolkit 开发

自定义 Toolkit 通常实现为一个普通类：构造函数接收外部依赖，`get_tools()` 方法返回由内部方法构造的工具列表。工具可以在方法内部用 `@tool` 定义，闭包捕获 Toolkit 持有的连接与配置。

```python
from typing import List

from langchain_core.tools import BaseTool, tool

class CRMToolkit:
    """CRM 系统工具集"""

    def __init__(self, api_key: str, base_url: str):
        self.api_key = api_key
        self.base_url = base_url

    def get_tools(self) -> List[BaseTool]:
        """获取所有 CRM 工具"""
        return [
            self._create_customer_search_tool(),
            self._create_order_query_tool(),
            self._create_ticket_create_tool(),
        ]

    def _create_customer_search_tool(self) -> BaseTool:
        @tool
        def search_customer(name: str = None, email: str = None, phone: str = None) -> str:
            """搜索 CRM 中的客户信息。可通过姓名、邮箱或电话号码搜索。"""
            # 调用 CRM API，使用 self.base_url 与 self.api_key
            return "找到客户：张三，邮箱：zhangsan@example.com，电话：13800138000"

        return search_customer

    def _create_order_query_tool(self) -> BaseTool:
        @tool
        def query_order(order_id: str = None, customer_name: str = None) -> str:
            """查询订单信息。可通过订单号或客户姓名查询。"""
            return "订单号：ORD-2024-001，状态：已发货，金额：999.00 元"

        return query_order

    def _create_ticket_create_tool(self) -> BaseTool:
        @tool
        def create_ticket(customer_id: str, title: str, description: str,
                          priority: str = "medium") -> str:
            """创建客服工单。priority 可选：low、medium、high、urgent。"""
            return f"工单已创建：TKT-2024-001，优先级：{priority}"

        return create_ticket

# 使用
crm_toolkit = CRMToolkit(api_key="xxx", base_url="https://crm.example.com/api")
tools = crm_toolkit.get_tools()
```

自定义 Toolkit 时，建议把公共的 API 客户端、鉴权逻辑放在 Toolkit 层，工具方法只负责参数整理与结果格式化，避免每个工具重复编写连接代码。

---

## 13.5 工具选择策略与多工具编排

### 13.5.1 工具描述的优化

工具选择本质上是模型阅读工具清单后做的分类判断，描述质量直接影响准确率。好的描述应当包含三层信息：工具能做什么、适用于什么任务场景、输入输出大致是什么。描述应当具体到可以和同类工具区分，而不是停留在"查询""搜索"这类通用词。

```python
# 推荐的描述：清晰、具体、包含使用场景
@tool
def search_product(name: str) -> str:
    """在商品数据库中搜索商品信息。当用户询问商品价格、库存、规格等信息时使用。
    输入商品名称或关键词，返回商品的详细信息。"""
    pass

# 不推荐的描述：模糊、缺乏场景
@tool
def search_product_bad(name: str) -> str:
    """搜索商品。"""
    pass
```

描述优化后应当用一批典型问题做验证：让模型在包含该工具的清单中做选择，统计选中率与误选率，而不是凭主观判断描述是否清楚。

### 13.5.2 工具冲突的解决

当多个工具功能重叠时，模型很容易选错。解决冲突的核心不是删除工具，而是在描述中划清各自的边界：数据来源不同、任务类型不同、触发条件不同，都应当写进描述。

```python
@tool
def search_web(query: str) -> str:
    """在互联网上搜索信息。当需要获取最新新闻、实时数据、通用知识时使用。"""

@tool
def search_internal_docs(query: str) -> str:
    """在公司内部文档库中搜索。当需要查找公司政策、内部流程、项目文档时使用。"""

@tool
def search_code_repo(query: str) -> str:
    """在代码仓库中搜索代码。当需要查找代码实现、API 定义、技术文档时使用。"""
```

如果两个工具在某个问题上确实都可能被调用，可以通过参数或返回结构进一步区分；若业务上允许，也可以把重叠能力合并为一个工具，用参数区分数据来源。

### 13.5.3 工具数量控制与动态工具选择

模型的工具选择能力随工具数量增加而下降：工具清单过长时，描述在上下文中占比增大，模型容易遗漏或混淆工具。实践中建议单次挂载的工具控制在 5–10 个；超出这个范围时，应通过分组与动态加载控制清单规模。

**动态工具选择**有两种常见做法。一是按场景分组：先判断当前任务属于哪个业务域，再只加载该域对应的工具子集。二是两级路由：第一级由模型或规则选择工具类别，第二级在类别内部选择具体工具；第二级看到的工具清单更短，选择更准。

```python
# 按场景动态加载工具子集
def get_tools_for_scenario(scenario: str) -> list:
    """根据场景动态加载工具"""
    tool_sets = {
        "customer_service": [search_customer, query_order, create_ticket],
        "data_analysis": [query_database, generate_chart, export_report],
        "development": [search_code, run_code, deploy_service],
    }
    return tool_sets.get(scenario, [])
```

动态选择还可以结合语义检索：把工具描述向量化，运行时按当前问题召回最相关的若干工具，再挂载给模型。这种方式适合工具总数很多、但单次任务只用到少数几个的大型系统。无论哪种方式，动态加载的工具子集都必须在模型推理前确定，避免工具清单在推理过程中变动。

```mermaid
flowchart TB
    Q["用户问题"] --> R1["第一级：识别业务域"]
    R1 --> S1["客服域工具子集"]
    R1 --> S2["数据分析工具子集"]
    R1 --> S3["开发域工具子集"]
    S1 --> R2["第二级：域内选择具体工具"]
    S2 --> R2
    S3 --> R2
    R2 --> C["挂载给模型调用"]
```

<p align="center"><b>图 13-1 两级路由的动态工具选择</b></p>

### 13.5.4 工具选择失败的常见原因与排查

工具选择失败表现为：该调用工具时没有调用、调用了错误的工具、或在相似工具之间反复犹豫。按出现频率，常见原因与排查方向如下。

| 失败原因 | 典型表现 | 排查与修复方向 |
|----------|----------|----------------|
| 描述歧义或过于简略 | 模型不清楚工具用途，随机选择 | 补充场景说明与输入输出约定，用样例问题验证选择率 |
| 工具功能重叠、边界不清 | 相似工具之间误选 | 在描述中划分数据来源与触发条件，必要时合并工具 |
| 工具数量过多 | 清单过长，模型遗漏部分工具 | 分组加载、两级路由、语义召回工具子集 |
| 参数 schema 不清 | 选错工具，或生成的参数格式不稳定 | 补全类型标注与参数描述，复杂结构用 Pydantic 模型约束 |
| 命名冲突或语义重复 | 名称相近导致混淆 | 重新命名，保证名称与功能对应且彼此可区分 |
| 上下文缺少判断依据 | 模型不了解当前有哪些工具可用 | 检查工具清单是否完整传入，系统提示是否说明工具用途 |
| 模型能力不足 | 简单问题也选错工具 | 更换能力更强的模型，或把复杂选择拆成显式规则路由 |

排查时建议先分离问题层面：如果模型根本没有返回工具调用请求，优先检查描述与工具清单；如果返回了调用但工具错误，检查选择依据；如果工具选择正确但参数错误，问题出在 schema 与参数说明。逐轮记录模型的选择与理由，可以快速定位是描述问题、分组问题还是模型能力问题。

### 13.5.5 工具权限与安全

工具直接对接外部系统，安全是底线。权限控制应当在工具内部落实，而不是依赖模型自觉：敏感操作前校验调用者身份与权限；只读工具禁止写操作；输入参数做白名单与格式校验；高风险操作纳入人工审批流程。

```python
from langchain_core.tools import tool

@tool
def delete_user(user_id: str) -> str:
    """删除用户账号。此操作不可逆，需要管理员权限。"""
    # 在实际执行前检查权限
    if not has_admin_permission():
        return "权限不足：此操作需要管理员权限"
    # 执行删除
    return f"用户 {user_id} 已删除"

@tool
def execute_sql(query: str) -> str:
    """执行 SQL 查询。仅允许 SELECT 语句。"""
    # 防止 SQL 注入与危险操作
    normalized = query.strip().upper()
    if not normalized.startswith("SELECT"):
        return "安全限制：仅允许 SELECT 查询"
    if any(kw in normalized for kw in ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER"]):
        return "安全限制：检测到危险 SQL 操作"
    # 执行安全的查询
    return db.execute(query)
```

安全设计还包括：工具输入不直接拼接进命令行或 SQL 字符串；外部 URL 做域名白名单；工具调用记录完整审计日志；破坏性操作具备回滚或确认机制。

---

## 13.6 本章小结与避坑指南

### 核心要点回顾

1. **Tool 是大模型的行动能力**：没有工具，大模型只能生成文本；工具把模型连接到数据、系统与实时信息。
2. **四要素构成工具**：名称、描述、参数模式、执行函数；描述与 schema 是选择准确率的关键。
3. **三种开发方式递进**：常规函数用 `@tool`，需要配置与异步分离用 `BaseTool`，包装既有函数用 `StructuredTool`。
4. **校验与回传要工程化**：参数分层校验，错误以结构化文本回传，允许模型调整后重试。
5. **长结果必须控制**：截断、摘要、分页或引用回查，避免长结果挤占上下文。
6. **Toolkit 按域封装**：统一配置、依赖注入、`get_tools()` 出口，工具按业务领域分组。
7. **工具数量需要控制**：单次 5–10 个为宜，超出时分组加载或动态选择。
8. **安全是底线**：权限校验、输入清洗、只读约束与审计日志缺一不可。

### 常见误区与避坑指南
**误区一：工具描述过于简单**

错误做法：描述只写"搜索"两个字。
正确做法：描述写清用途、适用场景与输入输出，并用样例问题验证选择率。

**误区二：工具数量过多**

错误做法：一次给模型提供 20 个以上工具。
正确做法：按场景分组，动态加载，每次只挂载 5–10 个相关工具。

**误区三：忽略工具的安全性**

错误做法：直接执行模型生成的 SQL 或命令。
正确做法：校验输入、限制操作类型、检查权限，敏感操作纳入审批。

**误区四：工具返回结果不清晰**

错误做法：只返回"99.00"这样的孤立数字。
正确做法：返回带字段名与单位的结构化文本，说明结果包含的信息。

**误区五：同步工具用于高并发场景**

错误做法：在高并发 API 中只实现同步工具方法。
正确做法：IO 密集型工具提供异步实现，与应用异步链路保持一致。

**误区六：工具结果不做长度控制**

错误做法：把整段数据库结果或网页正文原样塞进上下文。
正确做法：按结果类型选择截断、摘要、分页或引用回查策略。

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as 智能体
    participant M as 模型
    participant R as 工具运行时
    participant T as 外部系统
    U->>A: 提交任务
    A->>M: 传入上下文与工具清单
    M->>R: 返回工具调用请求
    R->>T: 执行工具
    T-->>R: 返回结果或错误
    R-->>A: 回填工具消息
    A->>M: 基于结果继续推理
    M-->>U: 生成最终回答
```

<p align="center"><b>图 13-2 工具调用生命周期时序</b></p>
