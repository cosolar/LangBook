# 附录B Pydantic模型定义指南

> 本附录为读者提供 Pydantic v2 模型定义的快速参考指南。Pydantic 是 Python 生态中最流行的数据验证库，也是 LangChain 和 LangGraph 中结构化数据定义的核心依赖。掌握 Pydantic 是高效使用 LangChain 输出解析、结构化输出、状态定义等功能的前提。

---

## B.1 Pydantic v2 核心概念

### B.1.1 版本说明

| 版本 | LangChain 1.x 支持情况 | 核心变化 |
|------|---------------|----------|
| Pydantic v1 | 不再兼容 | 基于 `pydantic.BaseModel`，旧写法需迁移到 v2 |
| Pydantic v2 | 全书使用版本 | 基于 `pydantic.BaseModel`，底层由 Rust 重写，模型校验与序列化性能较 v1 有明显提升 |

**提示**：本书所有内容基于 Pydantic v2（`pydantic 2.14.x` 口径，包间版本约束见附录 C）。如果你的项目仍在使用 Pydantic v1，建议尽快按官方迁移指南升级。

### B.1.2 基本模型定义

```python
from pydantic import BaseModel, Field

class User(BaseModel):
    """用户模型"""
    id: int
    name: str = Field(..., min_length=1, max_length=50)
    email: str = Field(..., pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$")
    age: int = Field(default=0, ge=0, le=150)
    tags: list[str] = Field(default_factory=list)
    
    # 额外校验
    @field_validator("name")
    @classmethod
    def name_must_be_valid(cls, v: str) -> str:
        if " " not in v and len(v) < 2:
            raise ValueError("姓名必须包含至少2个字符")
        return v.strip()
```

---

## B.2 字段定义速查表

### B.2.1 Field() 参数速查

| 参数 | 类型 | 说明 | 示例 |
|------|------|------|------|
| `default` | Any | 默认值 | `default=0` |
| `default_factory` | Callable | 默认值工厂函数 | `default_factory=list` |
| `alias` | str | 字段别名（用于JSON序列化） | `alias="user_name"` |
| `title` | str | 字段标题 | `title="用户名"` |
| `description` | str | 字段描述 | `description="用户的唯一标识"` |
| `gt` | float | 大于 | `gt=0` |
| `ge` | float | 大于等于 | `ge=18` |
| `lt` | float | 小于 | `lt=100` |
| `le` | float | 小于等于 | `le=200` |
| `min_length` | int | 最小字符串长度 | `min_length=1` |
| `max_length` | int | 最大字符串长度 | `max_length=100` |
| `pattern` | str | 正则表达式校验 | `pattern=r"^\d{11}$"` |
| `frozen` | bool | 禁止字段修改 | `frozen=True` |
| `exclude` | bool | 从JSON序列化中排除 | `exclude=True` |
| `examples` | list | 示例值 | `examples=["zhangsan@example.com"]` |

### B.2.2 常见数据类型

```python
from pydantic import BaseModel, Field
from typing import Optional, Union, Literal
from datetime import datetime, date
from enum import Enum

class Status(str, Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    PENDING = "pending"

class AdvancedModel(BaseModel):
    """高级数据类型示例"""
    
    # 基本类型
    name: str
    count: int
    price: float
    is_valid: bool
    
    # 可选类型（Python 3.13+ 原生支持 str | None 写法）
    description: Optional[str] = None
    
    # 列表与字典
    tags: list[str] = []
    scores: list[int] = Field(default_factory=list)
    metadata: dict[str, str] = {}
    
    # 枚举
    status: Status = Status.PENDING
    
    # 字面量类型
    role: Literal["admin", "user", "guest"] = "user"
    
    # 时间类型
    created_at: datetime = Field(default_factory=datetime.now)
    birthday: Optional[date] = None
    
    # 嵌套类型
    address: Optional["Address"] = None  # 前向引用
```

### B.2.3 嵌套模型与前向引用

```python
from pydantic import BaseModel
from typing import Optional

class Address(BaseModel):
    street: str
    city: str
    zip_code: str

class Company(BaseModel):
    name: str
    address: Address  # 嵌套模型
    employees: list["Employee"] = Field(default_factory=list)  # 前向引用

class Employee(BaseModel):
    id: int
    name: str
    company: Company  # 双向引用
    
# 模型转为JSON Schema
schema = Company.model_json_schema()
```

---

## B.3 高级校验与配置

### B.3.1 字段校验器

```python
from pydantic import BaseModel, Field, field_validator, model_validator

class Order(BaseModel):
    items: list[str]
    total: float
    discount: float = 0.0
    
    # 单字段校验
    @field_validator("total")
    @classmethod
    def total_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("订单金额必须大于0")
        return round(v, 2)
    
    # 全模型校验（校验后）
    @model_validator(mode="after")
    def check_discount(self) -> "Order":
        if self.discount > self.total:
            raise ValueError("折扣不能超过订单金额")
        return self
```

### B.3.2 模型配置（ConfigDict）

```python
from pydantic import BaseModel, ConfigDict

class Config(BaseModel):
    model_config = ConfigDict(
        # 从任意类型创建
        extra="forbid",         # forbid/ignore/allow 禁止/忽略/允许额外字段
        frozen=True,            # 模型不可变
        validate_assignment=True,  # 赋值时重新校验
        populate_by_name=True,  # 允许通过字段名或别名访问
        str_strip_whitespace=True,  # 自动去除字符串两端空格
        str_min_length=1,       # 字符串最小长度
        str_max_length=1000,    # 字符串最大长度
        use_enum_values=True,   # 使用枚举值而非枚举对象
        arbitrary_types_allowed=True,  # 允许任意类型的字段
    )
```

> Pydantic v2 中自定义类型的序列化不再使用 `json_encoders`，应通过 `@model_serializer` 或字段级 `serializer` 实现。

### B.3.3 序列化与反序列化

```python
from pydantic import BaseModel
from datetime import datetime

class Product(BaseModel):
    id: int
    name: str
    created_at: datetime

# 从字典创建
product = Product.model_validate({"id": 1, "name": "产品A", "created_at": "2026-01-01T00:00:00"})

# 从JSON字符串创建
product = Product.model_validate_json('{"id": 1, "name": "产品A", "created_at": "2026-01-01T00:00:00"}')

# 转为字典
data = product.model_dump(exclude={"created_at"})  # {'id': 1, 'name': '产品A'}

# 转为JSON
json_str = product.model_dump_json(indent=2)

# 转为JSON Schema
schema = Product.model_json_schema()
```

---

## B.4 在LangChain中使用Pydantic

### B.4.1 结构化输出

```python
import os

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class MovieReview(BaseModel):
    """影评信息提取"""
    title: str = Field(description="电影名称")
    rating: int = Field(description="评分（1-10）", ge=1, le=10)
    summary: str = Field(description="简短评价")
    keywords: list[str] = Field(description="关键词列表")

# 模型名从环境变量读取，需先按前言 0.5 节配置 .env
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
structured_llm = llm.with_structured_output(MovieReview)
result = structured_llm.invoke("评价一下《盗梦空间》这部电影")
print(result.title)     # 盗梦空间
print(result.rating)    # 9
```

### B.4.2 PydanticOutputParser

```python
import os

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

class Recipe(BaseModel):
    name: str = Field(description="菜谱名称")
    ingredients: list[str] = Field(description="食材列表")
    steps: list[str] = Field(description="步骤列表")

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL"), temperature=0)
parser = PydanticOutputParser(pydantic_object=Recipe)
prompt = ChatPromptTemplate.from_template(
    "请提供一个菜谱。\n{format_instructions}\n{query}"
).partial(format_instructions=parser.get_format_instructions())

chain = prompt | llm | parser
recipe = chain.invoke({"query": "宫保鸡丁"})
```

### B.4.3 LangGraph 状态定义

```python
from typing import TypedDict, Annotated, Sequence
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

# 方式1：TypedDict（轻量）
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    next_step: str
    
# 方式2：Pydantic BaseModel（复杂状态）
class AdvancedState(BaseModel):
    messages: Annotated[list[BaseMessage], add_messages]
    retrieved_docs: list[str] = []
    user_intent: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    error_count: int = 0
```

---

## B.5 常见模式与最佳实践

| 模式 | 推荐做法 | 避免做法 |
|------|----------|----------|
| 可选字段 | 使用 `Optional[str] = None` | 使用 `str = ""` 作为缺失值 |
| 可变默认值 | 使用 `default_factory=list` | 使用 `default=[]` |
| 模型配置 | 使用 `model_config = ConfigDict(...)` | 在 `class Meta` 中配置 |
| 自定义校验 | 使用 `@field_validator` | 在 `__init__` 中校验 |
| JSON Schema | 使用 `model_json_schema()` | 手写JSON Schema |
| 枚举字段 | 继承 `str, Enum` | 直接使用字符串字面量 |
| 时间类型 | 使用 `datetime`、`date` | 使用字符串表示时间 |

---

## B.6 推荐学习资源

### B.6.1 官方文档

| 资源 | 链接 | 说明 |
|------|------|------|
| Pydantic 官方文档（v2） | https://docs.pydantic.dev/latest/ | Pydantic v2 完整文档 |
| Pydantic 快速入门 | https://docs.pydantic.dev/latest/getting-started/ | 适合新手的入门指南 |
| Pydantic Field 参考 | https://docs.pydantic.dev/latest/concepts/fields/ | Field() 参数完整参考 |
| Pydantic Validators | https://docs.pydantic.dev/latest/concepts/validators/ | 校验器全面指南 |
| Pydantic JSON Schema | https://docs.pydantic.dev/latest/concepts/json_schema/ | JSON Schema 生成指南 |

### B.6.2 教程与文章

| 资源 | 链接 | 说明 |
|------|------|------|
| Pydantic v2 保姆级教程（知乎） | https://zhuanlan.zhihu.com/p/647514377 | 中文Pydantic v2入门教程 |
| Pydantic v2 新特性一览 | https://realpython.com/pydantic-v2/ | Real Python的Pydantic v2详解 |
| Pydantic v1 vs v2 迁移指南 | https://docs.pydantic.dev/latest/migration/ | 官方迁移指南 |
| 结合FastAPI使用Pydantic | https://fastapi.tiangolo.com/tutorial/body/ | FastAPI中的Pydantic应用 |

### B.6.3 实战资源

| 资源 | 链接 | 说明 |
|------|------|------|
| LangChain Pydantic 输出解析 | https://python.langchain.com/docs/how_to/output_parser_structured/ | LangChain官方结构化输出教程 |
| LangChain with_structured_output | https://python.langchain.com/docs/how_to/structured_output/ | with_structured_output方法详解 |
| Pydantic 与 LangGraph 状态 | https://langchain-ai.github.io/langgraph/concepts/high_level/ | LangGraph状态定义指南 |

---

> **温馨提示**：在 LangChain 中定义结构化输出时，Pydantic 模型的字段描述（`Field(description=...)`）会被注入到提示词中，从而指导模型生成符合预期的输出结构。字段描述越清晰，模型输出的结构准确率越高。

---

*本附录示例基于 Python 3.13+、Pydantic 2.14.x 与 LangChain 1.x / LangGraph 1.x；包间版本约束见附录 C。*
