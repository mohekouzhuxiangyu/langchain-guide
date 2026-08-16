# %% [markdown]
# # 第 9 章：文档加载与拆分
#
# 官方文档参考：[LangChain 文档加载器](https://www.langchain.com.cn/docs/concepts/document_loaders/)、
# [文本拆分器](https://www.langchain.com.cn/docs/concepts/text_splitters/) 与
# [RAG 教程（索引部分）](https://www.langchain.com.cn/docs/tutorials/rag/)。
#
# 本章目标：
# - 掌握 `Document` 数据结构
# - 学会多种文档加载器：文本、CSV、PDF、网页
# - 掌握 `RecursiveCharacterTextSplitter` 文本拆分
# - 了解多种拆分策略（按字符、按 token、按语义等）
# - 为第 10 章 RAG 打基础
#
# **RAG 的第一步是"喂数据"**：把外部文档加载进来，拆分成小块，才能被检索和注入提示词。

# %%
from dotenv import load_dotenv
import os
load_dotenv("../.env")
load_dotenv(".env")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")
print("✅ 环境变量就绪")

# %% [markdown]
# ## 9.1 Document 数据结构
#
# LangChain 中，一份"文档"是 `Document` 对象：`page_content`（正文）+ `metadata`（元数据）。

# %%
from langchain_core.documents import Document

doc = Document(
    page_content="LangChain 是一个开源的大语言模型应用框架。",
    metadata={"source": "wiki.md", "page": 1, "author": "教程作者"},
)
print("正文：", doc.page_content)
print("元数据：", doc.metadata)

# %% [markdown]
# ## 9.2 文档加载器（Document Loaders）
#
# LangChain 提供几十种加载器，覆盖 TXT / PDF / Word / CSV / 网页 / 数据库等。
# 所有加载器的用法一致：`Loader.load()` 返回 `List[Document]`。

# %%
# 准备示例数据文件
data_dir = "../data"
os.makedirs(data_dir, exist_ok=True)

with open(os.path.join(data_dir, "langchain_intro.txt"), "w", encoding="utf-8") as f:
    f.write("""LangChain 简介
LangChain 是一个用于开发大语言模型（LLM）应用的框架。它由 LangChain 公司开发，于 2022 年 10 月开源。

核心能力
一、模型集成：支持 OpenAI、Anthropic、DeepSeek 等上百种模型，接口统一，可随意切换。
二、提示词管理：通过 PromptTemplate 把提示词工程沉淀为可复用代码。
三、链（Chain）：用 LCEL 把多个组件组合成完整的应用流水线。
四、智能体（Agent）：让模型自主决定调用哪些工具、执行哪些步骤。
五、检索增强生成（RAG）：把外部知识注入提示词，让模型回答训练数据之外的问题。

应用场景
智能客服、知识库问答、文档摘要、代码生成、数据分析等。

生态工具
LangSmith 用于调试和追踪，LangServe 用于把链部署成 REST API，LangGraph 用于构建复杂的状态化应用。
""")

# 1) 文本加载器
from langchain_community.document_loaders import TextLoader

loader = TextLoader(os.path.join(data_dir, "langchain_intro.txt"), encoding="utf-8")
docs = loader.load()
print(f"文本加载器：{len(docs)} 个文档，共 {len(docs[0].page_content)} 字符")
print("元数据：", docs[0].metadata)

# %%
# 2) CSV 加载器
import csv
with open(os.path.join(data_dir, "books.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["title", "author", "year", "rating"])
    w.writerow(["三体", "刘慈欣", "2008", "8.9"])
    w.writerow(["活着", "余华", "1993", "9.4"])
    w.writerow(["百年孤独", "加西亚·马尔克斯", "1967", "9.2"])

from langchain_community.document_loaders import CSVLoader

csv_loader = CSVLoader(os.path.join(data_dir, "books.csv"), encoding="utf-8")
csv_docs = csv_loader.load()
print(f"CSV 加载器：{len(csv_docs)} 行")
for d in csv_docs[:2]:
    print("  -", d.page_content)

# %%
# 3) 网页加载器（需要 bs4）
from langchain_community.document_loaders import WebBaseLoader

web_loader = WebBaseLoader("https://www.langchain.com.cn/docs/concepts/")
try:
    web_docs = web_loader.load()
    print(f"网页加载器：{len(web_docs)} 个文档")
    print("网页标题示例：", web_docs[0].page_content[:120].replace("\n", " "))
except Exception as e:
    print("网页加载失败（网络原因）：", str(e)[:150])

# %%
# 4) PDF 加载器（需要 pypdf）
from langchain_community.document_loaders import PyPDFLoader
# 用报告生成一个简单的 PDF 太复杂，这里说明用法即可：
# pdf_loader = PyPDFLoader("文件.pdf")
# pdf_docs = pdf_loader.load()
print("PDF 加载器用法：PyPDFLoader(path).load() -> List[Document]（第 11 章实战会用到）")

# %% [markdown]
# ## 9.3 为什么要拆分文档？
#
# 大模型的上下文窗口有限，而且**检索时希望命中"相关的小片段"而不是整篇文档**。
# 如果整本书作为一条记录存入向量库，检索会非常不精准。
# 所以需要把文档拆分成合适的块（chunk），每个块几百到上千字符。

# %%
# 先加载示例文档
docs = TextLoader(os.path.join(data_dir, "langchain_intro.txt"), encoding="utf-8").load()
print("原始文档长度：", len(docs[0].page_content), "字符")

# %% [markdown]
# ## 9.4 RecursiveCharacterTextSplitter：递归字符拆分
#
# 最常用的拆分器：按优先级尝试分隔符（换行、句号、空格…），
# 尽量把语义完整的内容（段落、句子）保留在同一个块里。

# %%
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,        # 每块目标大小（字符数）
    chunk_overlap=20,      # 相邻块之间重叠 20 字符，避免切断语义
    separators=["\n\n", "\n", "。", "！", "？", " ", ""],  # 分隔符优先级
)

chunks = splitter.split_documents(docs)
print(f"拆分出 {len(chunks)} 个块")
for i, c in enumerate(chunks):
    print(f"\n--- 块 {i+1}（{len(c.page_content)} 字符）---")
    print(c.page_content)

# %% [markdown]
# ## 9.5 其他拆分策略
#
# | 拆分器 | 原理 | 适用场景 |
# | --- | --- | --- |
# | `RecursiveCharacterTextSplitter` | 递归按分隔符切 | 通用（首选） |
# | `CharacterTextSplitter` | 按固定分隔符切 | 简单固定格式 |
# | `TokenTextSplitter` | 按 token 数量切 | 精确控制 token 成本 |
# | `MarkdownHeaderTextSplitter` | 按 Markdown 标题切 | 文档结构清晰时 |
# | `SemanticChunker` | 按语义相似度切 | 追求更高检索质量 |

# %%
# Token 拆分：按 token 数控制块大小
from langchain_text_splitters import TokenTextSplitter

token_splitter = TokenTextSplitter(chunk_size=40, chunk_overlap=5)
token_chunks = token_splitter.split_text(docs[0].page_content)
print(f"Token 拆分：{len(token_chunks)} 个块")
for i, c in enumerate(token_chunks):
    print(f"  块{i+1}: {c[:40]}...")

# %%
# Markdown 标题拆分：保留标题层级到 metadata
from langchain_text_splitters import MarkdownHeaderTextSplitter

md_text = """# 第一章 LangChain 概述
LangChain 是 LLM 应用开发框架。
## 1.1 核心能力
模型集成、提示词管理、链、智能体、RAG。
## 1.2 应用场景
智能客服、知识库问答、文档摘要。
# 第二章 快速上手
安装 langchain 并开始第一次调用。
"""

md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "H1"), ("##", "H2")])
md_docs = md_splitter.split_text(md_text)
for d in md_docs:
    print(f"[metadata={d.metadata}] {d.page_content[:50]}")

# %% [markdown]
# ## 9.6 拆分参数的选择经验
#
# - **chunk_size**：中文场景建议 200~500 字符；英文按 token 建议 200~500 token
# - **chunk_overlap**：建议为 chunk_size 的 10%~20%，减少关键信息被切断的概率
# - 具体取值与文档类型、检索质量要求有关，实践中需要调参对比
# - 好的拆分应该是"块内语义完整、块间边界清晰"

# %%
# 演示 chunk_size 对结果数量的影响
for size in [100, 300, 500]:
    sp = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=int(size * 0.1))
    n = len(sp.split_documents(docs))
    print(f"chunk_size={size}: {n} 个块")

# %% [markdown]
# ## 9.7 小结
#
# 本章掌握了：
# 1. ✅ `Document`：page_content + metadata
# 2. ✅ 多种加载器：TextLoader / CSVLoader / WebBaseLoader / PyPDFLoader
# 3. ✅ `RecursiveCharacterTextSplitter`：chunk_size / chunk_overlap / separators
# 4. ✅ Token 拆分与 Markdown 标题拆分
# 5. ✅ 拆分参数经验
#
# **下一章**将把这些文档向量化，构建真正的 RAG 应用。
