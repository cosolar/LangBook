# 附录K LangGraph可视化图示例集

> 本附录是 LangGraph 常见图结构的可复制样例集：每个样例先说明"画的是什么、在哪种场景使用"，再给出可直接粘贴到 Markdown 渲染的 Mermaid 代码。附录同时标注各类结构对应的可视化工具与生成方法，供设计工作流时直接套用。

---

## K.1 LangGraph 原生可视化

### K.1.1 使用 `get_graph()` 生成图

LangGraph 内置了图结构导出功能，可以生成 mermaid 格式的图描述：

```python
from langgraph.graph import StateGraph, START, END

# 构建图
builder = StateGraph(State)
builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"continue": "tools", "end": END})
builder.add_edge("tools", "agent")
graph = builder.compile()

# 方法1：获取 mermaid 格式（用于嵌入 Markdown）
mermaid_code = graph.get_graph().draw_mermaid()
print(mermaid_code)

# 方法2：导出 PNG 图像字节（需安装渲染依赖）
png_bytes = graph.get_graph().draw_mermaid_png()
with open("my_graph.png", "wb") as f:
    f.write(png_bytes)

# 方法3：使用 ASCII 格式（不需要外部工具）
print(graph.get_graph().draw_ascii())
```

### K.1.2 ASCII 图示例

LangGraph 可以直接在终端打印 ASCII 图结构：

```
        +-----------+        
        | __start__ |        
        +-----------+        
         *       *           
       *           *         
      v             v        
+-----------+   +-----------+ 
|   agent   |   |   tools   | 
+-----------+   +-----------+ 
      *             *         
    *   *         *   *       
  *       *     *       *     
 v         v   v         v    
+-----------+   +-----------+ 
| __start__ |   | __start__ | 
+-----------+   +-----------+ 
```

---

## K.2 常见图结构样例（可直接复制）

本节每个样例前先说明"这段画的是什么、在哪种场景使用"，Mermaid 代码可直接复制到 Markdown 中渲染。节点 ID 均为 ASCII，中文标签已加引号；实际使用时把节点文案替换为自己的业务节点即可。

### K.2.1 最小工作流

这段画的是只有一个处理节点的最小图，开始节点经处理节点直达结束节点，用于验证图能否编译并跑通；单步数据转换、最简单的预处理流程可直接套用。

```mermaid
flowchart LR
    START(["开始"]) --> N["处理节点"]
    N --> END(["结束"])
```

<p align="center"><b>图 K-1 最小工作流：单节点直连</b></p>

### K.2.2 线性链式流水线

这段画的是节点按固定顺序串联的线性链，前一步的输出作为后一步的输入，全程没有分支和回环；文档处理、数据清洗等顺序执行的流水线场景套用。

```mermaid
flowchart LR
    A["数据加载"] --> B["数据转换"] --> C["数据输出"]
```

<p align="center"><b>图 K-2 线性链式流水线</b></p>

### K.2.3 条件分支路由

这段画的是一个路由节点按当前状态把任务分发到若干互斥分支，各分支处理完后汇聚到结束；问题分类、意图识别、按角色分流等场景套用。

```mermaid
flowchart TD
    R["路由节点"] -->|"技术问题"| A["技术处理分支"]
    R -->|"产品问题"| B["产品处理分支"]
    R -->|"财务问题"| C["财务处理分支"]
    A --> END(["结束"])
    B --> END
    C --> END
```

<p align="center"><b>图 K-3 条件分支路由</b></p>

### K.2.4 循环与退出条件

这段画的是带回边的迭代循环：节点执行后判断是否达标，未达标则回到上游重试，达标后走向结束；写作打磨、检索迭代等需要反复优化直到满足条件的场景套用。

```mermaid
flowchart TD
    START(["开始"]) --> W["执行步骤"]
    W --> J{"是否达标"}
    J -->|"未达标"| W
    J -->|"达标"| END(["结束"])
```

<p align="center"><b>图 K-4 循环与退出条件</b></p>

### K.2.5 并行 fan-out 与 fan-in

这段画的是多个互不依赖的节点从同一个起点并行起步，全部完成后汇聚到合并节点，结果经 Reducer 合并；批量文档处理、多路检索后汇总等场景套用。

```mermaid
flowchart TD
    START(["开始"]) --> M["分发任务"]
    M --> W1["工作节点一"]
    M --> W2["工作节点二"]
    M --> W3["工作节点三"]
    W1 --> R["合并结果"]
    W2 --> R
    W3 --> R
    R --> END(["结束"])
```

<p align="center"><b>图 K-5 并行 fan-out 与 fan-in</b></p>

### K.2.6 子图嵌套

这段画的是主流程中嵌入一个独立子工作流，父图只看到子图的输入与输出；复杂任务拆分为子流程、子图需要脱离父图单独测试时套用。

```mermaid
flowchart TB
    START(["开始"]) --> A["主流程前置"]
    subgraph SUB["子图：深度研究"]
        S1["子步骤一"] --> S2["子步骤二"]
    end
    A --> SUB
    SUB --> B["主流程后置"]
    B --> END(["结束"])
```

<p align="center"><b>图 K-6 子图嵌套</b></p>

### K.2.7 主管-工人拓扑

这段画的是主管节点拆分任务并分派给多个工人节点并行处理，工人结果回传主管汇总；多智能体协作、并行子任务委派等场景套用。

```mermaid
flowchart TD
    START(["开始"]) --> M["主管节点"]
    M --> W1["工人节点一"]
    M --> W2["工人节点二"]
    M --> W3["工人节点三"]
    W1 --> M
    W2 --> M
    W3 --> M
    M --> END(["结束"])
```

<p align="center"><b>图 K-7 主管-工人拓扑</b></p>

### K.2.8 中断审批状态机

这段用状态图画的是需要人工审批的工作流状态迁移：生成审批请求后进入等待审批态，通过则执行操作，驳回则返回修改，修改后可重新提交；敏感操作人工把关、合同审核等场景套用。

```mermaid
stateDiagram-v2
    [*] --> Idle
    state "待发起" as Idle
    state "等待人工审批" as Waiting
    state "执行操作" as Approved
    state "返回修改" as Rejected
    Idle --> Waiting: 生成审批请求
    Waiting --> Approved: 审批通过
    Waiting --> Rejected: 审批驳回
    Rejected --> Waiting: 修改后重新提交
    Approved --> [*]
```

<p align="center"><b>图 K-8 中断审批状态机（stateDiagram-v2）</b></p>

### K.2.9 Agent 内部推理循环

这段画的是智能体"思考—行动—观察"的内部循环：模型判断需要更多信息时调用工具，工具结果回灌模型继续推理，任务完成后退出；ReAct 式智能体场景套用。

```mermaid
flowchart TD
    START(["开始"]) --> AG["模型思考"]
    AG -->|"需要更多信息"| TL["工具调用"]
    TL --> AG
    AG -->|"任务完成"| END(["结束"])
```

<p align="center"><b>图 K-9 Agent 内部推理循环</b></p>

---

## K.3 推荐的可视化工具

### K.3.1 本地工具

| 工具 | 链接 | 说明 |
|------|------|------|
| LangGraph Studio | https://github.com/langchain-ai/langgraph-studio | 官方桌面应用，加载工作流后可实时可视化 |
| Mermaid CLI | https://github.com/mermaid-js/mermaid-cli | 命令行将 mermaid 代码转为 PNG/SVG |
| Graphviz | https://graphviz.org/ | 经典图可视化引擎，可集成到 Python |
| Diagrams (Python) | https://diagrams.mingrammer.com/ | 用 Python 代码绘制云系统架构图 |
| Draw.io | https://app.diagrams.net/ | 免费的在线流程图工具 |

### K.3.2 在线工具

| 工具 | 链接 | 说明 |
|------|------|------|
| Mermaid Live Editor | https://mermaid.live/ | 在线 mermaid 图编辑与预览 |
| Excalidraw | https://excalidraw.com/ | 手绘风格的白板绘图工具 |
| Miro | https://miro.com/ | 协作白板与流程图 |
| Whimsical | https://whimsical.com/ | 流程图/线框图工具 |
| Diagrams.net | https://app.diagrams.net/ | 免费在线绘图（支持 .drawio 格式） |

### K.3.3 Python 绘图库

| 库 | 链接 | 说明 |
|------|------|------|
| matplotlib | https://matplotlib.org/ | Python 基础绘图库 |
| networkx | https://networkx.org/ | 图结构分析与可视化 |
| pyvis | https://pyvis.readthedocs.io/ | 交互式网络图可视化 |
| plotly | https://plotly.com/python/ | 交互式图表库 |

---

## K.4 LangGraph Studio 使用指南

### K.4.1 安装与启动

```bash
# LangGraph Studio 为官方桌面应用，从 GitHub Releases 下载对应系统版本安装
# https://github.com/langchain-ai/langgraph-studio/releases
```

### K.4.2 主要功能

| 功能 | 说明 |
|------|------|
| 图结构浏览 | 以节点-边图形式可视化工作流 |
| 实时状态查看 | 运行时查看每个节点的输入/输出状态 |
| 时间旅行调试 | 回放工作流的任意历史步骤 |
| 断点调试 | 在任意节点设置断点，暂停执行 |
| 性能分析 | 查看每个节点的执行延迟 |
| 导出截图 | 将工作流导出为图片 |

---

## K.5 推荐学习资源

### K.5.1 可视化教程

| 资源 | 链接 | 说明 |
|------|------|------|
| Mermaid 官方文档 | https://mermaid.js.org/ | 图定义语法完整参考 |
| LangGraph 可视化文档 | https://langchain-ai.github.io/langgraph/how-tos/visualization/ | LangGraph 官方可视化教程 |
| Graphviz 教程 | https://graphviz.org/documentation/ | 图可视化工具教程 |

### K.5.2 架构图设计资源

| 资源 | 链接 | 说明 |
|------|------|------|
| AWS 架构图标 | https://aws.amazon.com/architecture/icons/ | 云架构图标集 |
| Google Cloud 架构图标 | https://cloud.google.com/icons/ | GCP 架构图标 |
| Azure 架构图标 | https://learn.microsoft.com/zh-cn/azure/architecture/icons/ | Azure 架构图标 |

### K.5.3 设计工具

| 资源 | 链接 | 说明 |
|------|------|------|
| Excalidraw + LangChain 风格 | https://excalidraw.com/ | 手绘风格架构图 |
| Diagrams.net 模板 | https://app.diagrams.net/ | 架构模板库 |
| Canva | https://www.canva.com/ | 通用设计工具（含流程图模板） |

---

> **温馨提示**：对于本书中的图示例，建议读者在阅读代码时使用 `graph.get_graph().draw_ascii()` 快速查看图结构，使用 `graph.get_graph().draw_mermaid_png()` 生成可视化图片。对于正式的技术文档和书籍配图，推荐使用 Excalidraw 或 Draw.io 手工调整样式以提升视觉效果。

---

*本附录示例基于 LangGraph 1.x、LangChain 1.x、Python 3.13+（推荐 3.13 或 3.14；各包版本口径见 0.5 节版本说明）。*
