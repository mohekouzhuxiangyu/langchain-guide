# %% [markdown]
# # 第 13 章：实战——文本摘要与 SQL 问答
#
# 官方文档参考：[文本摘要教程](https://www.langchain.com.cn/docs/tutorials/summarization/) 与
# [SQL 问答教程](https://www.langchain.com.cn/docs/tutorials/sql_qa/)。
#
# 本章目标：
# - 掌握三种摘要策略：stuff / map-reduce / refine
# - 学会长文档摘要的工程处理
# - 掌握 SQL 问答：把自然语言翻译成 SQL 并执行
# - 学会使用 `create_sql_query_chain` 构建 SQL 问答链
#
# 摘要与 SQL 问答是官方教程中最贴近"真实业务"的两个场景。

# %%
from dotenv import load_dotenv
import os
load_dotenv("../.env")
load_dotenv(".env")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")

from langchain_deepseek import ChatDeepSeek
llm = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0, api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
print("✅ 模型就绪")

# %% [markdown]
# # 第一部分：文本摘要（Summarization）
#
# ## 13.1 摘要策略概览
#
# | 策略 | 原理 | 适用场景 |
# | --- | --- | --- |
# | **stuff** | 把全部文本塞进一次提示词 | 短文档（< 上下文窗口） |
# | **map-reduce** | 分块各自摘要 -> 合并摘要 | 长文档 |
# | **refine** | 逐块迭代精炼摘要 | 长文档，质量优先 |
#
# LangChain 用 `load_summarize_chain`（旧版）或 LCEL 实现。这里展示三种方式。

# %%
# 准备一篇较长的示例文章
article = """人工智能的发展历程
人工智能（AI）的概念最早可以追溯到 20 世纪 50 年代。1956 年，达特茅斯会议正式确立了"人工智能"这一学科名称，与会者包括麦卡锡、明斯基等先驱。
在随后的几十年里，AI 经历了多次起伏。20 世纪 70 年代和 80 年代，专家系统成为主流，但受限于计算能力和数据规模，发展一度陷入低谷，这就是著名的"AI 寒冬"。
进入 21 世纪，随着互联网积累的海量数据和 GPU 算力的提升，机器学习特别是深度学习开始爆发。2012 年，AlexNet 在图像识别比赛中大幅领先，标志着深度学习时代的开启。2016 年，AlphaGo 击败围棋世界冠军李世石，让大众第一次真切感受到 AI 的力量。
2017 年，Transformer 架构被提出，它采用自注意力机制，能够高效处理序列数据。此后，基于 Transformer 的大语言模型（LLM）迅速发展：GPT 系列、BERT、文心一言、通义千问、DeepSeek 等模型相继问世。
2022 年底，ChatGPT 的发布引发了全球范围的 AI 热潮。大语言模型在对话、写作、编程、翻译等任务上展现出惊人的能力，也带来了版权、隐私、就业等新的社会议题。
当前，AI 正在与各行各业深度融合：医疗影像辅助诊断、自动驾驶、智能制造、个性化教育……同时，AI 安全与对齐问题也成为学界和业界关注的焦点。未来，通用人工智能（AGI）的实现路径仍然充满未知与挑战。
"""
print("文章长度：", len(article), "字符")

# %% [markdown]
# ## 13.2 Stuff：一次性摘要
#
# 最简单的策略：把整篇文章放进一次提示词。

# %%
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

stuff_prompt = PromptTemplate.from_template(
    "请用中文对以下文章进行摘要，控制在 100 字以内，突出关键信息：\n\n{text}"
)
stuff_chain = stuff_prompt | llm | StrOutputParser()

summary = stuff_chain.invoke({"text": article})
print("【Stuff 摘要】")
print(summary)

# %% [markdown]
# ## 13.3 Map-Reduce：分块摘要再合并
#
# 长文档超上下文窗口时的标准方案：
# 1. **Map**：每块独立生成摘要
# 2. **Reduce**：把各块摘要合并成最终摘要
# LangChain 的 `load_summarize_chain(chain_type="map_reduce")` 封装了这一流程
# （使用 LCEL 需要自己组合，这里用官方便捷封装）。

# %%
from langchain.chains.summarize import load_summarize_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# 把文章拆成多块
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunk_docs = splitter.split_documents([Document(page_content=article)])
print(f"文章被拆成 {len(chunk_docs)} 块")

map_reduce_chain = load_summarize_chain(llm, chain_type="map_reduce")
mr_summary = map_reduce_chain.invoke(chunk_docs)
print("\n【Map-Reduce 摘要】")
print(mr_summary["output_text"])

# %% [markdown]
# ## 13.4 Refine：逐块精炼
#
# Refine 策略按顺序处理：第一块生成初步摘要，后续每块"在已有摘要基础上精炼"，
# 质量更好但更慢（每块都要完整调用一次模型）。

# %%
refine_chain = load_summarize_chain(llm, chain_type="refine")
refine_summary = refine_chain.invoke(chunk_docs)
print("【Refine 摘要】")
print(refine_summary["output_text"])

# %% [markdown]
# ## 13.5 摘要实战：新闻标题生成
#
# 用结构化输出生成"标题 + 要点 + 一句话总结"，把摘要变成可复用的产品能力。

# %%
# 用结构化输出生成"标题 + 要点 + 一句话总结"，把摘要变成可复用的产品能力。
from pydantic import BaseModel, Field

class ArticleDigest(BaseModel):
    title: str = Field(description="不超过 20 字的新闻标题")
    key_points: list[str] = Field(description="3~5 个关键要点，每条不超过 30 字")
    one_sentence: str = Field(description="一句话总结全文")

llm_digest = ChatDeepSeek(
    model=DEEPSEEK_MODEL, temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
).with_structured_output(ArticleDigest)

digest = llm_digest.invoke(article)
print("标题：", digest.title)
print("要点：")
for p in digest.key_points:
    print("  -", p)
print("一句话总结：", digest.one_sentence)

# %% [markdown]
# # 第二部分：SQL 问答（SQL QA）
#
# ## 13.6 SQL 问答原理
#
# SQL 问答 = 让模型把**自然语言问题翻译成 SQL 查询**，执行后把结果翻译回自然语言。
# 官方教程使用 `create_sql_query_chain` + `SQLDatabase`。
# 关键：给模型看**表结构**（而不是全表数据），降低幻觉概率。
#
# 我们用 Python 自带的 sqlite3 建一个示例数据库。

# %%
import sqlite3

# 创建示例数据库
db_path = "../data/shop.db"
conn = sqlite3.connect(db_path)
cur = conn.cursor()
cur.execute("DROP TABLE IF EXISTS products")
cur.execute("DROP TABLE IF EXISTS orders")
cur.execute("""CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT,
    category TEXT,
    price REAL,
    stock INTEGER
)""")
cur.execute("""CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    product_id INTEGER,
    quantity INTEGER,
    order_date TEXT,
    customer TEXT
)""")

products = [
    (1, "机械键盘", "电子产品", 399.0, 120),
    (2, "无线鼠标", "电子产品", 129.0, 300),
    (3, "显示器 27寸", "电子产品", 1299.0, 45),
    (4, "人体工学椅", "家具", 899.0, 30),
    (5, "升降桌", "家具", 1599.0, 18),
    (6, "保温杯", "日用品", 79.0, 500),
]
orders = [
    (1, 1, 2, "2025-08-01", "张三"),
    (2, 3, 1, "2025-08-02", "李四"),
    (3, 1, 1, "2025-08-03", "王五"),
    (4, 4, 2, "2025-08-05", "张三"),
    (5, 6, 5, "2025-08-06", "赵六"),
    (6, 5, 1, "2025-08-07", "李四"),
    (7, 2, 3, "2025-08-08", "王五"),
]
cur.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)
cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
conn.commit()
print("✅ 示例数据库已创建：", db_path)

# %% [markdown]
# ## 13.7 用 LangChain 连接数据库并生成 SQL
#
# `SQLDatabase.from_uri` 读取数据库结构；`create_sql_query_chain` 生成 SQL 查询链。

# %%
from langchain_community.utilities import SQLDatabase
from langchain.chains import create_sql_query_chain

db = SQLDatabase.from_uri(f"sqlite:///{db_path}")
print("可用的表：", db.get_usable_table_names())
print("\n表结构：")
print(db.get_table_info()[:600])

# 生成 SQL 的链
sql_chain = create_sql_query_chain(llm, db)

question = "销量最高的商品是什么？卖了多少件？"
query = sql_chain.invoke({"question": question})
print("\n生成的 SQL（模型输出可能带 Question/SQLQuery 前缀，后面会清理）：")
print(query)

# %% [markdown]
# ## 13.8 执行 SQL 并翻译结果（完整问答链）
#
# 完整流程：问题 -> SQL -> 执行 -> 结果 -> 自然语言回答。
#
# 注意两个工程细节：
# 1. `create_sql_query_chain` 的输出可能带 `SQLQuery:` 等前缀，需要清理出纯 SQL
# 2. 执行 SQL 用 `db.run()`，它接受纯 SQL 字符串

# %%
from langchain_core.runnables import RunnableLambda

# 1) 从模型输出中提取纯 SQL
def extract_sql(text: str) -> str:
    """从模型输出中提取 SQL 语句（去掉 Question:/SQLQuery: 等前缀）"""
    if "SQLQuery:" in text:
        return text.split("SQLQuery:", 1)[1].strip()
    return text

# 2) 生成 SQL 并执行（一个函数完成：问题 -> {question, query, result}）
def generate_and_run(question: str) -> dict:
    raw = sql_chain.invoke({"question": question})
    sql = extract_sql(raw)
    result = db.run(sql)
    return {"question": question, "query": sql, "result": str(result)}

# 3) 最终回答提示词
answer_prompt = ChatPromptTemplate.from_template(
    """根据下面的问题、SQL 查询和查询结果，用自然语言回答用户的问题。

问题：{question}
SQL 查询：{query}
查询结果：{result}

请直接给出简洁的中文回答。"""
)

# 4) 组装完整链：生成并执行 SQL -> 翻译成自然语言
full_chain = RunnableLambda(generate_and_run) | answer_prompt | llm | StrOutputParser()

# 提问
for q in [
    "哪个品类的商品库存最少？",
    "8 月份哪位客户买得最多？买了多少？",
    "电子产品类的商品平均价格是多少？",
]:
    print(f"问：{q}")
    print(f"答：{full_chain.invoke(q)}\n")

# %% [markdown]
# ## 13.9 SQL 问答的安全性提醒
#
# 让模型直接执行生成的 SQL 存在**注入风险**（模型可能生成 DELETE/DROP 等破坏性语句）。
# 官方教程的建议：
# 1. **只读数据库**：为问答创建只读账户
# 2. **限制权限**：只授予 SELECT 权限
# 3. **人工确认**：高危操作前人工审批
# 4. 用 `QuerySQLDatabaseTool` 前做语句白名单校验
#
# 示例：检查 SQL 是否只包含 SELECT：

# %%
def safe_sql(sql: str) -> bool:
    dangerous = ["delete", "drop", "update", "insert", "alter", "create", "--", ";"]
    first = sql.strip().lower()
    if not first.startswith("select"):
        return False
    return not any(d in first for d in dangerous)

test_sqls = ["SELECT * FROM products WHERE price > 100", "DELETE FROM products", "SELECT 1; DROP TABLE products"]
for s in test_sqls:
    print(f"{'✅ 安全' if safe_sql(s) else '🚫 危险'}：{s}")

# %% [markdown]
# ## 13.10 小结
#
# 本章掌握了：
# 1. ✅ 摘要三策略：stuff / map-reduce / refine
# 2. ✅ 结构化摘要输出（标题 + 要点 + 总结）
# 3. ✅ SQLDatabase 连接与表结构读取
# 4. ✅ create_sql_query_chain 生成 SQL
# 5. ✅ 完整 SQL 问答链：问题 -> SQL -> 执行 -> 回答
# 6. ✅ SQL 安全：只读权限与语句校验
#
# **恭喜！** 到这里，你已经完成了 LangChain 全流程的学习：
# 环境搭建 -> 聊天模型 -> 提示词 -> 结构化输出 -> 链 -> 工具 -> 记忆 -> 智能体 -> RAG -> 实战应用。
# 最后，请阅读项目根目录的 README.md，了解如何用 LangServe 部署你的应用！
