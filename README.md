# LangChain 与 LangGraph：原理、架构与高阶实践

> 从入门到精通：大模型智能体与工作流开发实战

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-blue.svg)](https://www.python.org/)
[![LangChain 1.5.2](https://img.shields.io/badge/LangChain-1.5.2-1C3C3C.svg)](https://python.langchain.com/)
[![LangGraph 1.2.24](https://img.shields.io/badge/LangGraph-1.2.24-1C3C3C.svg)](https://langchain-ai.github.io/langgraph/)

一本写给中文开发者的 LangChain / LangGraph 系统性教程：从大模型应用的基本概念，一路讲到多智能体编排与生产环境落地。全书以纯 Markdown 写作，可直接阅读，也可作为静态站点的源稿。

## 这本书讲什么

- **规模**：7 篇 · 56 章（第 00–55 章）· 附录 A–N，共 71 个 Markdown 文件，约 25 万字
- **主线**：概念底座 → Model I/O 与检索 → 链式编排（LCEL）→ Agent → LangGraph 图式工作流 → 高阶技术 → 项目实战 → 工程化上线
- **图**：正文内联 349 张 Mermaid 图，另将 57 张信息密度高的长图重制为出版级插图，重要章节配 10 张知识卡片
- **代码**：示例与正文同源，依赖版本统一到 `requirements.txt`，避免"抄下来跑不通"

写作上有一条固定的取舍：**先讲清为什么，再讲怎么用**。每个组件都回答三个问题——它解决什么问题、它的边界在哪、什么情况下不该用它。

## 适合谁

| 读者 | 建议路径 | 重点章节 |
|---|---|---|
| 零基础 / 转行开发者 | 按顺序通读 | 第 00–15 章打底，第 41–42 章做第一个完整项目 |
| 有经验的 Python 工程师 | 跳到核心 | 第 05–26 章精读，第 29–31 章补治理能力 |
| 架构师 / 技术负责人 | 精读设计取舍 | 第 27–40 章 + 第 50–55 章 |
| 产品经理 | 读概念与边界 | 第 01、04、14–16 章，第 41–42、50 章 |

## 全书结构

| 篇 | 内容 | 章节 | 目录 |
|---|---|---|---|
| 第一篇 | 前置知识、环境搭建、全局概念地图 | 00–04 | [`01-基础铺垫/`](docs/01-基础铺垫/) |
| 第二篇 | Model I/O、提示词、文档处理、向量检索、RAG、记忆、LCEL | 05–15 | [`02-LangChain核心基础/`](docs/02-LangChain核心基础/) |
| 第三篇 | Agent 决策循环、工具与推理、多智能体协作、评估 | 16–19 | [`03-LangChain智能体/`](docs/03-LangChain智能体/) |
| 第四篇 | LangGraph 状态图、条件边、12 种工作流模式、调试与可视化 | 20–26 | [`04-LangGraph核心/`](docs/04-LangGraph核心/) |
| 第五篇 | 多模态、可解释性、评估、安全、成本、源码解读、选型 | 27–40 | [`05-高阶技术与实践/`](docs/05-高阶技术与实践/) |
| 第六篇 | 九个企业级项目实战：知识库、客服、数据分析、合同审核等 | 41–49 | [`06-项目实战/`](docs/06-项目实战/) |
| 第七篇 | 服务化、模型网关、平台部署、CI/CD、容灾 | 50–55 | [`07-工程化与部署/`](docs/07-工程化与部署/) |
| 附录 | 速查表、排错手册、术语表、面试题等 | A–N | [`08-附录/`](docs/08-附录/) |

完整章节列表见 [docs/README.md](docs/README.md)。

## 快速开始

```bash
git clone https://github.com/cosolar/LangBook.git
cd LangBook

# 创建虚拟环境（Python 3.13+）
uv venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

阅读不需要任何构建步骤：

- **VS Code / Obsidian / Typora**：直接打开 `docs/README.md`，从目录进入各章
- **命令行**：从任意一章的 `.md` 开始读，图片使用相对路径，本地即可显示
- **静态站点**：把根目录指向 `docs/`，MkDocs、VitePress、Docsify 等工具都能直接发布

## 版本口径

| 组件 | 本书基准 | 说明 |
|---|---|---|
| langchain | 1.5.2 | 要求 `langchain-core` ≥ 1.8.0、`langgraph` ≥ 1.2.12 |
| langgraph | 1.2.24 | 要求 `langgraph-checkpoint` ≥ 4.3.0 |
| langchain-core | 1.8.5 | Runnable 协议、消息类型与基类 |
| Python | 3.13+ | 推荐 3.13 / 3.14；框架最低要求 3.11 |

LangChain 1.x 与 0.x 的 API 差异较大：旧版的 `LLMChain`、`SequentialChain` 等已移入 `langchain-classic`，本书正文只讲 v1 写法，历史方案仅在对照章节出现。具体要求见前言 0.5 节与附录 C。

## 仓库结构

```
LangBook/
├─ docs/                       # 正文（唯一内容源）
│  ├─ README.md                # 首页 + 全书目录
│  ├─ 01-基础铺垫/ … 08-附录/   # 8 个目录，共 70 篇正文
│  └─ assets/
│     ├─ figures/              # 57 张出版级信息图（WebP）
│     └─ knowledge/            # 10 张章节知识卡片（PNG）
├─ requirements.txt            # 全书统一依赖
├─ LICENSE                     # AGPL-3.0
└─ README.md
```

## 正文约定

- 篇目录：`NN-篇名`；正文文件：`NN-标题.md`，篇内平铺，不为单章建子目录
- 图片：`docs/assets/` 下按用途分目录，正文用相对路径引用，图注居中放在图片下方
- 插图：信息密度高的长图重制为静态图片（宽度 4800px，WebP），保证在任何阅读器与印刷场景下文字都清晰；其余图保留 Mermaid 源码，方便对照与修改
- 版本与依赖只在一处维护（`requirements.txt` + 前言 0.5 节），正文不各自钉版本号

## 参与贡献

欢迎提 Issue 指出错误、补充案例，或直接发 PR：

1. 内容错误请注明**章节号 + 原文片段**，便于定位
2. 代码问题请附**运行环境与报错栈**，并确认已按 `requirements.txt` 安装
3. 提交信息用英文，一次提交只做一件事

## 许可

本项目采用 [GNU Affero General Public License v3.0](LICENSE) 授权。

你可以自由使用、修改、分发本书内容与代码，但需保留版权声明与许可声明；若将修改后的内容作为网络服务提供，也需向使用者提供对应源码。商业使用请先阅读许可证全文。

书中示例代码仅用于教学演示，未做生产级安全加固；用于真实业务前请自行完成评估与测试。
