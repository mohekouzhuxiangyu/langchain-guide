# %% [markdown]
# # 第 5 章：链（Chains）与 LCEL
#
# 官方文档参考：[LangChain 表达式语言 LCEL](https://www.langchain.com.cn/docs/concepts/lcel/) 与
# [构建简单 LLM 应用教程](https://www.langchain.com.cn/docs/tutorials/llm_chain/)。
#
# 本章目标：
# - 理解 Runnable 接口与管道运算符 `|`
# - 掌握 `RunnableParallel` 并行执行
# - 掌握 `RunnablePassthrough` 透传数据
# - 掌握 `RunnableLambda` 自定义函数
# - 掌握 `RunnableBranch` 条件分支
# - 了解链的流式输出与中间步骤调试
#
# LCEL（LangChain Expression Language）是 LangChain 推荐的链式组合语法：
# 用 `|` 把多个 Runnable 组件串联成一个更大的 Runnable。

# %%
from dotenv import load_dotenv
import os
load_dotenv("../.env")
load_dotenv(".env")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")

from langchain_deepseek import ChatDeepSeek
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

llm = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0.3, api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
parser = StrOutputParser()
print("✅ 模型就绪")

# %% [markdown]
# ## 5.1 最简单的链：prompt | llm | parser
#
# `|` 运算符把三个 Runnable 串成一条流水线：prompt 填好模板 -> 模型生成 -> 解析成字符串。

# %%
prompt = ChatPromptTemplate.from_messages([("user", "用一句话介绍{subject}")])

chain = prompt | llm | parser
result = chain.invoke({"subject": "大语言模型"})
print("链输出：", result)
print("输出类型：", type(result).__name__)

# 链本身也是 Runnable，可以继续被组合！
bigger_chain = chain | (lambda x: f"【摘要】{x}") | parser
print("\n组合后的链：", bigger_chain.invoke({"subject": "向量数据库"}))

# %% [markdown]
# ## 5.2 Runnable 接口：invoke / stream / batch / ainvoke
#
# 所有 LCEL 组件都实现统一的 Runnable 接口，因此链的调用方式与单个模型完全一致。

# %%
# 流式输出
print("【stream 流式】")
for chunk in chain.stream({"subject": "机器学习"}):
    print(chunk, end="", flush=True)
print("\n")

# 批量调用
print("【batch 批量】")
results = chain.batch([{"subject": "北京"}, {"subject": "上海"}])
for r in results:
    print("-", r)

# 异步调用（Jupyter 中直接用顶层 await）
r = await chain.ainvoke({"subject": "人工智能"})
print("【ainvoke 异步】", r)

# %% [markdown]
# ## 5.3 RunnableParallel：并行执行
#
# 多个子链可以并行执行、结果合并成一个字典。适合"一次提问，多角度回答"的场景。

# %%
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# 定义三个并行子链
chain_poem = ChatPromptTemplate.from_messages([("user", "写一首关于{topic}的诗")]) | llm | parser
chain_fact = ChatPromptTemplate.from_messages([("user", "给出关于{topic}的三个事实")]) | llm | parser
chain_question = ChatPromptTemplate.from_messages([("user", "针对{topic}提出一个问题")]) | llm | parser

parallel_chain = RunnableParallel(
    poem=chain_poem,
    facts=chain_fact,
    question=chain_question,
)

result = parallel_chain.invoke({"topic": "月亮"})
for k, v in result.items():
    print(f"【{k}】\n{v}\n")

# %% [markdown]
# ## 5.4 RunnablePassthrough：透传数据
#
# - `RunnablePassthrough()`：原样把输入传给下一个组件
# - `RunnablePassthrough.assign(...)`：保留输入，同时添加新字段
# 常用于把原始输入"一路带到"链的末尾。

# %%
from langchain_core.runnables import RunnablePassthrough

# assign：保留原输入，并添加 model 生成的字段
chain = (
    {"topic": RunnablePassthrough()}                 # 输入透传
    | RunnablePassthrough.assign(                    # 在原输入基础上新增字段
        summary=ChatPromptTemplate.from_messages([("user", "用一句话总结{topic}")]) | llm | parser
    )
)

result = chain.invoke("云计算")
print("result =", result)
print("\n原始输入字段：", result["topic"])
print("模型生成字段：", result["summary"])

# %% [markdown]
# ## 5.5 RunnableLambda：自定义函数节点
#
# 任何 Python 函数都可以通过 `RunnableLambda` 变成链中的一个节点，
# 用于数据清洗、格式化、调用其他服务等。配合 `RunnablePassthrough` 可以灵活编排。

# %%
from langchain_core.runnables import RunnableLambda
import re

# 自定义函数 1：清洗输入
def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

# 自定义函数 2：处理模型输出
def post_process(text: str) -> str:
    return text.replace("。", "！") + "（已处理）"

chain = (
    RunnableLambda(clean_text)
    | ChatPromptTemplate.from_messages([("user", "把这句话改得更正式一些：{input}")])
    | llm
    | parser
    | RunnableLambda(post_process)
)

r = chain.invoke("  这个  东西  挺好用的，  就是 有点贵。  ")
print("处理结果：", r)

# %% [markdown]
# ## 5.6 RunnableBranch：条件分支
#
# 根据输入内容走不同的子链，实现"路由"逻辑（官方"查询分析"教程中也用到了类似思想）。

# %%
from langchain_core.runnables import RunnableBranch

# 通用链：直接回答
general = ChatPromptTemplate.from_messages([("user", "请回答：{question}")]) | llm | parser
# 数学链：带步骤提示
math_chain = ChatPromptTemplate.from_messages([
    ("user", "请一步步计算并解释：{question}"),
]) | llm | parser
# 代码链
code_chain = ChatPromptTemplate.from_messages([
    ("user", "请给出实现{question}的 Python 代码和解释"),
]) | llm | parser

branch_chain = RunnableBranch(
    (lambda x: any(k in x["question"] for k in ["计算", "等于", "多少", "求和"]), math_chain),
    (lambda x: any(k in x["question"] for k in ["代码", "函数", "实现"]), code_chain),
    general,   # 默认分支
)

for q in ["123 * 456 等于多少", "用 Python 实现一个斐波那契函数", "什么是黑洞"]:
    print(f"问题：{q}")
    print(f"路由结果：{branch_chain.invoke({'question': q})[:150]}")
    print("-" * 60)

# %% [markdown]
# ## 5.7 链的调试与中间步骤
#
# LCEL 链自动支持 **LangSmith 追踪**。设置环境变量后，每次调用都会记录到 LangSmith 控制台：
#
# ```python
# os.environ["LANGCHAIN_TRACING_V2"] = "true"
# os.environ["LANGCHAIN_API_KEY"] = "lsv2_..."
# ```
#
# 没有 LangSmith 时，可以用 `get_graph()` 查看链的结构，或用 `RunnableLambda` 打印中间结果。

# %%
# 查看链的结构（拓扑图）
graph = chain.get_graph()
# graph.nodes 是 {节点名: 节点对象} 字典；graph.edges 是 (起点, 终点) 列表
print("链的节点：", list(graph.nodes.keys()))
print("链的边：", [(e.source, e.target) for e in graph.edges])

# %% [markdown]
# ## 5.8 综合实战：写作助手（并行 + 透传）
#
# 把本章知识组合成一个小应用：根据主题生成**标题、大纲和正文**，并保留原始输入。

# %%
# 把本章知识组合成一个小应用：根据主题生成**标题、大纲和正文**，并保留原始输入。
writing_chain = (
    {"topic": RunnablePassthrough()}
    | RunnableParallel(
        topic=RunnablePassthrough(),                                   # 透传主题
        title=ChatPromptTemplate.from_messages([("user", "为「{topic}」写 5 个吸引人的文章标题，每行一个")]) | llm | parser,
        outline=ChatPromptTemplate.from_messages([("user", "为「{topic}」写一个文章大纲，用编号列表")]) | llm | parser,
    )
    | RunnableLambda(lambda d: {
        "topic": d["topic"],
        "title": d["title"],
        "outline": d["outline"],
        "full_text": (ChatPromptTemplate.from_messages(
            [("user", "根据以下大纲写一篇关于{topic}的 300 字短文：\n{outline}")]
        ) | llm | parser).invoke({"topic": d["topic"], "outline": d["outline"]}),
    })
)

result = writing_chain.invoke("人工智能改变教育")
print("【主题】", result["topic"])
print("\n【标题】\n", result["title"])
print("\n【大纲】\n", result["outline"])
print("\n【正文】\n", result["full_text"][:300])

# %% [markdown]
# ## 5.9 小结
#
# 本章掌握了：
# 1. ✅ LCEL 管道 `|`：prompt | llm | parser
# 2. ✅ Runnable 统一接口：invoke / stream / batch / ainvoke
# 3. ✅ `RunnableParallel`：并行执行多个子链
# 4. ✅ `RunnablePassthrough`：透传与 assign 扩展现有输入
# 5. ✅ `RunnableLambda`：自定义函数节点
# 6. ✅ `RunnableBranch`：条件路由
# 7. ✅ 链结构调试：get_graph()
#
# **下一章**将学习工具调用（Tool Calling），让模型具备"调用函数"的能力，这是 Agent 的基础。
