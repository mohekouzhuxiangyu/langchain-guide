# LangChain 完整教程（DeepSeek 模型实战版）

> 基于 LangChain 官方教程（[中文站 langchain.com.cn](https://www.langchain.com.cn/docs/tutorials/) 与 [英文站 docs.langchain.com](https://docs.langchain.com/)）编写，
> 全部示例使用 **DeepSeek 大模型**（`deepseek-v4-flash` / `deepseek-v4-pro`）实测运行，配套 13 个 Jupyter Notebook，开箱即用。

---

## 📖 教程概览

本教程从零开始，带你完整掌握 LangChain 的核心概念与实战技能，覆盖官方教程中的
**LLM 应用构建、RAG 检索增强生成、智能体（Agents）、对话历史、文本分类、信息抽取、摘要、SQL 问答**等全部主题。

### 学习路径（13 章）

| 章节 | Notebook | 内容 | 对应官方教程 |
| --- | --- | --- | --- |
| 第 1 章 | `01-环境搭建与DeepSeek接入` | 环境安装、API Key 配置、首次调用、消息类型、invoke/stream/batch、思考模式 | 安装指南 |
| 第 2 章 | `02-聊天模型深入` | 多轮对话、SystemMessage 技巧、token 统计、高级参数、重试与缓存 | Chat Models |
| 第 3 章 | `03-提示词模板` | PromptTemplate、ChatPromptTemplate、MessagesPlaceholder、Few-shot | Prompt Templates |
| 第 4 章 | `04-输出解析器与结构化输出` | Str/List/JSON/Pydantic 解析器、with_structured_output | Output Parsers |
| 第 5 章 | `05-链与LCEL` | LCEL 管道、RunnableParallel/Passthrough/Lambda/Branch | [LLM 应用构建](https://www.langchain.com.cn/docs/tutorials/llm_chain/) |
| 第 6 章 | `06-工具调用` | @tool、bind_tools、工具调用循环、ToolNode | [Tool Calling](https://www.langchain.com.cn/docs/how_to/tool_calling/) |
| 第 7 章 | `07-记忆与对话历史` | InMemoryChatMessageHistory、RunnableWithMessageHistory、session_id | [Memory](https://www.langchain.com.cn/docs/concepts/memory/) |
| 第 8 章 | `08-智能体Agents与LangGraph` | StateGraph、create_react_agent、checkpointer 记忆 | [构建智能体](https://www.langchain.com.cn/docs/tutorials/agents/) |
| 第 9 章 | `09-文档加载与拆分` | 加载器（TXT/CSV/网页/PDF）、文本拆分器 | [Document Loaders](https://www.langchain.com.cn/docs/concepts/document_loaders/) |
| 第 10 章 | `10-检索增强生成RAG` | 嵌入、Chroma 向量库、检索器、RAG 链 | [构建 RAG 应用](https://www.langchain.com.cn/docs/tutorials/rag/) |
| 第 11 章 | `11-对话式RAG与PDF问答` | 问题改写、带记忆 RAG、PDF 问答、多知识源 | [QA Chat History](https://www.langchain.com.cn/docs/tutorials/qa_chat_history/)、[PDF QA](https://www.langchain.com.cn/docs/tutorials/pdf_qa/) |
| 第 12 章 | `12-文本分类与信息抽取` | 标签分类、情感分析、信息抽取、引用消解 | [Classification](https://www.langchain.com.cn/docs/tutorials/classification/)、[Extraction](https://www.langchain.com.cn/docs/tutorials/extraction/) |
| 第 13 章 | `13-文本摘要与SQL问答` | stuff/map-reduce/refine 摘要、SQL 问答链 | [Summarization](https://www.langchain.com.cn/docs/tutorials/summarization/)、[SQL QA](https://www.langchain.com.cn/docs/tutorials/sql_qa/) |

### 教程结构

```
langchain-guide/
├── README.md                    # 本教程文档
├── .env                         # DeepSeek API Key 配置（已填好）
├── requirements.txt             # 依赖清单
├── serve.py                     # LangServe 部署示例（REST API）
├── data/                        # 教程运行产生的数据（知识库、向量库、示例文件）
│   ├── langchain_intro.txt
│   ├── books.csv
│   ├── product_manual.pdf
│   ├── shop.db
│   └── chroma_* / chroma_db      # Chroma 向量库持久化目录
└── notebooks/                   # 13 个 Jupyter Notebook（含 .py 源文件）
    ├── 01-环境搭建与DeepSeek接入.ipynb
    ├── 02-聊天模型深入.ipynb
    ├── ...
    └── 13-文本摘要与SQL问答.ipynb
```

---

## 🚀 快速开始

### 1. 创建虚拟环境并安装依赖

```bash
cd langchain-guide
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

### 2. 配置 DeepSeek API Key

`.env` 文件已为你配置好（本教程使用示例 Key 实测通过）：

```
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

> ⚠️ 安全提醒：`.env` 包含敏感信息，请勿提交到 Git 仓库（加入 `.gitignore`）。

### 3. 启动 Jupyter 并运行

```bash
# 注册内核（一次性）
python -m ipykernel install --user --name=langchain --display-name "Python (langchain)"

# 启动 JupyterLab
jupyter lab
```

打开 `notebooks/` 目录，从 `01` 开始按顺序执行即可。每个 notebook 的代码都已实测运行通过。

---

## 🔑 DeepSeek 接入要点（本教程实测）

本教程使用的 DeepSeek v4 系列模型有几个**重要特性**，教程中已针对性处理：

1. **模型选择**
   - `deepseek-v4-flash`：默认模型，速度快、成本低，适合大多数场景
   - `deepseek-v4-pro`：推理增强模型，适合复杂数学/逻辑任务（响应较慢）

2. **思考模式（Reasoning）默认开启**
   - 模型会先内部推理再回答，推理内容在 `reasoning_content` 字段
   - LangChain 中通过 `resp.additional_kwargs.get("reasoning_content")` 获取
   - `max_tokens` 同时限制推理 token 与回答 token，额度小可能得到空回答

3. **关闭思考模式**（结构化输出 / 强制工具调用时需要）：
   ```python
   llm = ChatDeepSeek(
       model="deepseek-v4-flash",
       extra_body={"thinking": {"type": "disabled"}},
   )
   ```

4. **结构化输出**：`with_structured_output` 需配合关闭思考模式使用（否则 API 报
   `Thinking mode does not support this tool_choice`）。

5. **嵌入模型**：DeepSeek 不提供 Embedding API，RAG 教程使用开源中文嵌入模型
   `BAAI/bge-small-zh-v1.5`（首次运行自动下载）。

---

## 📚 各章导读

### 第 1 章 环境搭建与 DeepSeek 接入
从零搭建 LangChain 开发环境，完成第一次模型调用。理解 LangChain 的核心抽象——
**消息（Message）** 与 **Runnable 接口**（invoke / stream / batch），并认识 DeepSeek v4 的思考模式。

### 第 2 章 聊天模型深入
掌握多轮对话（消息列表 + 追加 AIMessage）、SystemMessage 提示词工程、token 用量统计、
`stop` / `frequency_penalty` 高级参数、错误重试与 LLM 缓存。

### 第 3 章 提示词模板
提示词工程是 LLM 应用效果的上限。学习把提示词沉淀为可复用代码：
`PromptTemplate`、`ChatPromptTemplate`、`MessagesPlaceholder`（多轮对话的关键）、Few-shot 少样本。

### 第 4 章 输出解析器与结构化输出
让模型输出变成**程序可直接消费的数据**：字符串、列表、JSON、Pydantic 对象，
以及一步到位的 `with_structured_output`。

### 第 5 章 链与 LCEL
LangChain 的核心组合语法 `|`：`prompt | llm | parser`。
并行（RunnableParallel）、透传（RunnablePassthrough）、自定义函数（RunnableLambda）、
条件路由（RunnableBranch），并了解 LangSmith 追踪与 LangServe 部署（`serve.py`）。

### 第 6 章 工具调用
让模型拥有"外部能力"：`@tool` 定义工具、`bind_tools` 绑定、工具调用循环
（tool_calls → 执行 → ToolMessage → 最终回答）、`ToolNode` 自动执行、错误处理。

### 第 7 章 记忆与对话历史
模型的"失忆"是常态，记忆 = 保存并回传历史消息。
掌握 `InMemoryChatMessageHistory`、`RunnableWithMessageHistory`、session_id 会话隔离、
历史裁剪，以及 LangGraph MemorySaver 持久化概念。

### 第 8 章 智能体 Agents 与 LangGraph
Agent 是"模型 + 工具 + 循环决策"。从 LangGraph 的 State/Node/Edge 核心概念讲起，
手写 Agent 图理解底层机制，再用 `create_react_agent` 一行创建 ReAct 智能体，
支持流式观察决策过程与 checkpointer 记忆。

### 第 9 章 文档加载与拆分
RAG 的"喂数据"环节：`Document` 结构、多种加载器（TXT/CSV/网页/PDF）、
`RecursiveCharacterTextSplitter` 拆分参数与策略选型。

### 第 10 章 检索增强生成 RAG
RAG 三步骤：**索引 → 检索 → 生成**。使用 Chroma 向量库 + bge 中文嵌入模型，
用 LCEL 构建官方教程同款 RAG 链（retriever | format_docs | prompt | llm | parser），
支持流式输出与知识库实战。

### 第 11 章 对话式 RAG 与 PDF 问答
解决"追问"难题：先把指代不明的追问**改写**成完整问题再检索。
实现带记忆的知识库助手、PDF 文档问答、多知识源合并（MergerRetriever）。

### 第 12 章 文本分类与信息抽取
官方两大经典应用：标签分类（Enum + 结构化输出）、情感分析（Few-shot）、
信息抽取（Pydantic 定义 + Optional 字段）、引用消解、批量抽取、客服工单实战。

### 第 13 章 文本摘要与 SQL 问答
摘要三策略（stuff / map-reduce / refine）对比与选型；SQL 问答链
（问题 → SQL → 执行 → 自然语言回答），以及 SQL 安全实践。

---

## 🌐 官方参考资料

- LangChain 中文站教程：<https://www.langchain.com.cn/docs/tutorials/>
- LangChain 英文站教程：<https://docs.langchain.com/>
- LangChain Python 文档：<https://python.langchain.com/>
- LangGraph 教程：<https://langchain-ai.github.io/langgraph/tutorials/>
- DeepSeek 开放平台：<https://platform.deepseek.com/>
- langchain-deepseek 集成包：<https://github.com/deepseek-ai/langchain-deepseek>

---

## ❓ 常见问题

**Q1：运行时报 `DEEPSEEK_API_KEY` 未找到？**
确认 `.env` 文件在项目根目录，且从 `notebooks/` 目录运行（代码会自动读取 `../.env`）。

**Q2：`with_structured_output` 报 "Thinking mode does not support this tool_choice"？**
DeepSeek v4 默认思考模式不支持强制 tool_choice，创建模型时加
`extra_body={"thinking": {"type": "disabled"}}`（教程第 4、6、12、13 章已处理）。

**Q3：RAG 章节首次运行很慢？**
首次运行会下载中文嵌入模型 `bge-small-zh-v1.5`（约 100MB），之后会缓存到本地。

**Q4：max_tokens 设置后回答为空？**
思考模式下推理 token 会计入 max_tokens，请调大 max_tokens 或关闭思考模式（见第 1 章 1.6 节）。

**Q5：想换成其他模型（OpenAI 等）？**
LangChain 模型接口统一，只需替换模型类：
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini")
```
其余代码无需修改。

---

## 📄 许可证与说明

本教程仅供学习交流使用。示例 API Key 为教程测试用途，请使用自己的 DeepSeek Key。
LangChain、DeepSeek 均为各自所有者的商标/开源项目。
