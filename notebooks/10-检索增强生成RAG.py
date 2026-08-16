# %% [markdown]
# # 第 10 章：检索增强生成（RAG）
#
# 官方文档参考：[构建 RAG 应用教程](https://www.langchain.com.cn/docs/tutorials/rag/)。
#
# 本章目标：
# - 理解 RAG 的工作原理与适用场景
# - 掌握 Embedding（嵌入）的概念与中文嵌入模型
# - 掌握 Chroma 向量数据库的增删查
# - 掌握两种检索器：similarity_search 与 MMR
# - 用 LCEL 构建完整的 RAG 链
# - 实现流式 RAG 问答
#
# **RAG（Retrieval-Augmented Generation，检索增强生成）**：
# 1. **索引**：把外部文档切块 -> 向量化 -> 存入向量库
# 2. **检索**：用户提问 -> 向量化 -> 在向量库中找到最相关的片段
# 3. **生成**：把"问题 + 检索到的片段"一起发给模型 -> 生成带依据的回答
#
# 这样模型就能回答它"没学过"的内容（企业知识库、私有文档等），且答案可溯源。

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
# ## 10.1 嵌入模型（Embeddings）
#
# 嵌入（Embedding）把文本变成**向量**（一串数字），让"意思相近的文本"在向量空间中距离更近。
# 我们用 `BAAI/bge-small-zh-v1.5`（对中文优化的开源嵌入模型）来向量化中文文本。
#
# > 注意：DeepSeek 目前**不提供**嵌入 API，所以嵌入部分使用开源本地模型
# > （也可换成 OpenAI 的 text-embedding-3、Cohere embed 等，LangChain 接口统一）。

# %%
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

# 单条文本嵌入
vec = embeddings.embed_query("深度学习是什么？")
print("嵌入维度：", len(vec))
print("向量前 5 个值：", vec[:5])

# 语义相似度验证：相关句子距离近，无关句子距离远
import numpy as np

def cos_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

s1 = embeddings.embed_query("苹果是一种很好吃的水果")
s2 = embeddings.embed_query("我喜欢吃苹果")
s3 = embeddings.embed_query("火箭发射成功了")

print(f"「苹果是水果」vs「喜欢吃苹果」相似度：{cos_sim(s1, s2):.3f}")
print(f"「苹果是水果」vs「火箭发射」相似度：{cos_sim(s1, s3):.3f}")

# %% [markdown]
# ## 10.2 向量数据库：Chroma
#
# 向量数据库专门用于**存储向量 + 相似度检索**。Chroma 是轻量级开源方案，
# 数据可以持久化到本地目录，适合学习和小型项目。

# %%
from langchain_chroma import Chroma
from langchain_core.documents import Document

# 准备一批文档（模拟知识库内容）
knowledge_docs = [
    Document(page_content="深度学习是机器学习的一个分支，通过多层神经网络学习数据中的模式。", metadata={"topic": "AI"}),
    Document(page_content="神经网络由输入层、隐藏层和输出层组成，每层包含若干神经元。", metadata={"topic": "AI"}),
    Document(page_content="Transformer 架构是当前大语言模型的基础，使用自注意力机制处理序列数据。", metadata={"topic": "AI"}),
    Document(page_content="苹果公司总部位于美国加利福尼亚州库比蒂诺，主要产品包括 iPhone、Mac 等。", metadata={"topic": "科技"}),
    Document(page_content="苹果是一种蔷薇科水果，富含维生素 C 和膳食纤维，对人体健康有益。", metadata={"topic": "生活"}),
    Document(page_content="长城是中国古代的军事防御工程，总长度超过 2 万公里，是世界文化遗产。", metadata={"topic": "历史"}),
]

# 创建向量库并持久化到磁盘
# 注意：先清空旧目录，避免重复运行 notebook 时数据重复累积
import shutil
shutil.rmtree("../data/chroma_db", ignore_errors=True)

vectorstore = Chroma.from_documents(
    documents=knowledge_docs,
    embedding=embeddings,
    persist_directory="../data/chroma_db",   # 持久化目录
)

print("✅ 已索引文档数量：", vectorstore._collection.count())

# %% [markdown]
# ## 10.3 相似度检索
#
# 检索是 RAG 的核心：把用户问题向量化，找到向量库中最接近的 Top-K 片段。

# %%
# 相似度检索：返回最相似的 k 个文档
results = vectorstore.similarity_search("苹果有什么营养价值？", k=2)
print("== similarity_search 结果 ==")
for i, doc in enumerate(results, 1):
    print(f"{i}. [{doc.metadata['topic']}] {doc.page_content}")

# 带分数检索（距离越小越相似）
scored = vectorstore.similarity_search_with_score("什么是深度学习？", k=3)
print("\n== similarity_search_with_score 结果 ==")
for doc, score in scored:
    print(f"  距离 {score:.4f} | {doc.page_content[:40]}...")

# %% [markdown]
# ## 10.4 MMR 检索：兼顾相关性与多样性
#
# MMR（Maximal Marginal Relevance）在"相关"的基础上还会考虑"多样性"，
# 避免检索出的 k 个结果全是同一段话的变体，适合答案需要多角度时使用。

# %%
# MMR 检索：兼顾相关性与多样性
# 返回 (文档, 相关性分数) 列表，分数越小越相关
mmr_results = vectorstore.max_marginal_relevance_search(
    "AI 相关的知识", k=2, fetch_k=5, lambda_mult=0.7
)
print("== MMR 检索结果 ==")
for doc in mmr_results:
    print(f"  | {doc.page_content[:40]}...")

# %% [markdown]
# ## 10.5 构建完整 RAG 链（官方教程方式）
#
# 官方 RAG 教程的经典组合：`retriever | 格式化上下文 | prompt | llm | parser`。
# 关键点：
# - `as_retriever()`：把向量库变成可调用的检索器
# - `RunnablePassthrough.assign`：把检索结果和问题同时传给模板
# - 提示词模板中给模型"只依据上下文回答"的约束

# %%
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1) 检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 2) 提示词模板
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个知识库问答助手。
请只根据下面提供的「参考上下文」回答问题，不要编造内容。
如果上下文中没有答案，请明确回答"根据现有知识库无法回答"。
回答要简洁、准确，并在最后列出你依据的文档来源。

参考上下文：
{context}"""),
    ("user", "{question}"),
])

# 3) 格式化检索结果（把多个文档拼成一段文本）
def format_docs(docs):
    return "\n\n".join(f"【来源：{d.metadata.get('topic', '未知')}】{d.page_content}" for d in docs)

# 4) RAG 链：检索 -> 格式化 -> 提示词 -> 模型 -> 字符串
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

print("✅ RAG 链构建完成")

# %%
# 提问并查看带来源的回答
question = "苹果有什么营养价值？"
answer = rag_chain.invoke(question)
print(f"问题：{question}\n")
print(f"回答：{answer}")

# %%
# 知识库之外的提问：模型应诚实回答"不知道"
answer2 = rag_chain.invoke("火星上有生命吗？")
print(f"问题：火星上有生命吗？\n")
print(f"回答：{answer2}")

# %% [markdown]
# ## 10.6 查看 RAG 的中间过程
#
# 检索到的上下文是什么？模型"看到"了什么？用 `RunnableLambda` 打印中间结果来理解整个流程：

# %%
from langchain_core.runnables import RunnableLambda

def show_context(docs):
    print("📄 模型看到的上下文：")
    for i, d in enumerate(docs, 1):
        print(f"  {i}. {d.page_content[:60]}...")
    return docs

debug_chain = (
    {"context": retriever | RunnableLambda(show_context) | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

answer = debug_chain.invoke("神经网络由什么组成？")
print(f"\n✅ 回答：{answer}")

# %% [markdown]
# ## 10.7 流式 RAG 问答
#
# RAG 链同样支持流式输出，适合做"打字机"效果的知识库问答界面。

# %%
print("== 流式 RAG 问答 ==")
for chunk in rag_chain.stream("长城是什么？它有什么意义？"):
    print(chunk, end="", flush=True)
print()

# %% [markdown]
# ## 10.8 小规模知识库实战：公司规章制度问答
#
# 综合演练：把一个公司的规章制度文档灌入知识库，然后问答。

# %%
# 1) 准备文档
regulations = [
    Document(page_content="考勤制度：员工每日上下班需打卡，工作时间 9:00-18:00，午休 1 小时。迟到超过 30 分钟按半天事假处理。", metadata={"doc": "考勤制度"}),
    Document(page_content="请假制度：请假需提前一天在 OA 系统提交申请，由直属领导审批。病假超过 3 天需提供医院证明。", metadata={"doc": "人事制度"}),
    Document(page_content="报销制度：差旅报销需在行程结束后 7 个工作日内提交发票，超期不予受理。单笔超过 5000 元需总监审批。", metadata={"doc": "财务制度"}),
    Document(page_content="年假制度：入职满一年的员工享有 5 天带薪年假，每满一年增加 1 天，上限 15 天。", metadata={"doc": "人事制度"}),
]

shutil.rmtree("../data/chroma_company", ignore_errors=True)
company_vs = Chroma.from_documents(regulations, embeddings, persist_directory="../data/chroma_company")
company_retriever = company_vs.as_retriever(search_kwargs={"k": 2})

company_chain = (
    {"context": company_retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

# 2) 提问
for q in ["我请病假需要什么手续？", "年假能休多少天？", "晚上加班打车能报销吗？"]:
    print(f"问：{q}")
    print(f"答：{company_chain.invoke(q)}\n")

# %% [markdown]
# ## 10.9 小结
#
# 本章掌握了：
# 1. ✅ RAG 三步骤：索引 -> 检索 -> 生成
# 2. ✅ 中文嵌入模型 bge-small-zh-v1.5 与语义相似度
# 3. ✅ Chroma 向量库：增（from_documents）查（similarity_search）
# 4. ✅ MMR 多样性检索
# 5. ✅ LCEL 构建 RAG 链：retriever | format_docs | prompt | llm | parser
# 6. ✅ 流式输出与中间过程调试
# 7. ✅ 公司知识库实战
#
# **下一章**将把 RAG 与对话历史结合（对话式 RAG），并完成 PDF 文档问答实战。
