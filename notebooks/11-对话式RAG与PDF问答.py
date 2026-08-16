# %% [markdown]
# # 第 11 章：对话式 RAG 与 PDF 文档问答
#
# 官方文档参考：[带对话历史的 RAG 教程](https://www.langchain.com.cn/docs/tutorials/qa_chat_history/) 与
# [PDF 摄取与问答教程](https://www.langchain.com.cn/docs/tutorials/pdf_qa/)。
#
# 本章目标：
# - 在 RAG 链中加入对话历史（先改写问题，再检索）
# - 掌握"查询改写"（query rewriting）技巧
# - 实现 PDF 文档的摄取与问答
# - 构建一个带记忆的知识库问答助手
#
# 上一章的 RAG 是"单轮问答"。真实场景中用户会追问（如"那它贵吗？"），
# 这类问题缺少上下文，直接检索效果很差。解决方案：**先把追问改写成完整问题，再检索**。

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
# ## 11.1 准备知识库
#
# 复用第 9 章生成的 LangChain 介绍文档，构建向量库。

# %%
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

# 加载 + 拆分
docs = TextLoader("../data/langchain_intro.txt", encoding="utf-8").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=30)
chunks = splitter.split_documents(docs)
print(f"文档拆分：{len(chunks)} 个块")

# 向量化 + 存储（先清空旧目录，避免重复运行导致数据累积）
import shutil
shutil.rmtree("../data/chroma_lc", ignore_errors=True)
vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="../data/chroma_lc")
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
print("✅ 知识库就绪")

# %% [markdown]
# ## 11.2 问题改写：把"追问"变成"完整问题"
#
# 用一个小链把"对话历史 + 当前问题"改写成独立完整的问题：

# %%
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """你负责把用户的提问改写为**独立、完整、可直接检索**的问题。
规则：
- 结合对话历史理解指代词（它、这个、那个等）的含义
- 只输出改写后的问题，不要任何解释
- 如果问题本身已完整，原样输出"""),
    ("user", "对话历史：\n{history}\n\n当前问题：{question}"),
])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()

# 演示
history_example = "用户：LangChain 是什么？\n助手：LangChain 是一个大语言模型应用开发框架。"
question_example = "它支持哪些模型？"
rewritten = rewrite_chain.invoke({"history": history_example, "question": question_example})
print("原始问题：", question_example)
print("改写后：  ", rewritten)

# %% [markdown]
# ## 11.3 对话式 RAG 完整实现
#
# 流程：用户提问 -> 改写 -> 检索 -> 注入上下文 -> 生成回答。
# 用 `RunnableWithMessageHistory` 保存对话历史（第 7 章知识）。

# %%
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 1) 检索格式化
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# 2) 主回答提示词（带历史）
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是知识库问答助手，请仅依据「参考上下文」回答。
如果上下文无法回答，请明确说明。回答使用中文。"""),
    MessagesPlaceholder(variable_name="history"),
    ("user", "参考上下文：\n{context}\n\n问题：{question}"),
])

# 3) 组装核心链：改写 -> 检索 -> 回答
# 先用一个函数实现"改写问题 + 检索上下文"：
def rewrite_and_retrieve(inputs: dict) -> dict:
    """输入 {history, question} -> 输出 {context, question, history}"""
    rewritten = rewrite_chain.invoke({"history": inputs["history"], "question": inputs["question"]})
    docs = retriever.invoke(rewritten)
    return {
        "question": rewritten,
        "context": format_docs(docs),
        "history": inputs["history"],
    }

from langchain_core.runnables import RunnableLambda

chat_rag_core = (
    RunnableLambda(rewrite_and_retrieve)
    | answer_prompt
    | llm
    | StrOutputParser()
)

# 4) 加记忆
store = {}
def get_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chat_rag = RunnableWithMessageHistory(
    chat_rag_core,
    get_history,
    input_messages_key="question",
    history_messages_key="history",
)

print("✅ 对话式 RAG 构建完成")

# %%
# 连续对话测试
config = {"configurable": {"session_id": "rag-session-1"}}

q1 = chat_rag.invoke({"question": "LangChain 有哪些核心能力？"}, config=config)
print("问：LangChain 有哪些核心能力？")
print("答：", q1, "\n")

q2 = chat_rag.invoke({"question": "它支持哪些模型？"}, config=config)
print("问：它支持哪些模型？（追问，验证改写）")
print("答：", q2, "\n")

q3 = chat_rag.invoke({"question": "这个框架是谁开发的？"}, config=config)
print("问：这个框架是谁开发的？（再次追问）")
print("答：", q3)

# %% [markdown]
# ## 11.4 PDF 文档问答
#
# 企业中大量知识以 PDF 形式存在。流程与文本完全一致：
# `PyPDFLoader` 加载 -> 拆分 -> 向量化 -> 检索 -> 问答。
# 下面用代码现场生成一个 PDF 来演示（实际使用中直接加载你的 PDF 即可）。

# %%
# 先生成一个演示 PDF（用 reportlab；实际使用中直接指向已有 PDF）
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# 注册一个支持中文的字体（reportlab 内置 Helvetica 无法渲染中文）
font_name = "Helvetica"
font_candidates = [
    ("/System/Library/Fonts/PingFang.ttc", "PingFangSC"),
    ("/System/Library/Fonts/STHeiti Medium.ttc", "STHeiti"),
    ("/Library/Fonts/Arial Unicode.ttf", "ArialUnicode"),
]
for path, name in font_candidates:
    try:
        if path.endswith(".ttc"):
            pdfmetrics.registerFont(TTFont(name, path, subfontIndex=0))
        else:
            pdfmetrics.registerFont(TTFont(name, path))
        font_name = name
        break
    except Exception:
        continue
print("PDF 使用字体：", font_name)

# %%
# 生成演示 PDF（内容为一段产品说明）
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

pdf_path = "../data/product_manual.pdf"
c = canvas.Canvas(pdf_path, pagesize=A4)
c.setFont(font_name, 12)
text_lines = [
    "SmartWear 智能手环产品说明书",
    "",
    "产品简介：SmartWear 是一款支持心率监测、血氧检测和睡眠分析的智能手环。",
    "",
    "主要功能：",
    "1. 24 小时心率监测，异常时自动提醒；",
    "2. 血氧检测，支持单次测量与连续监测；",
    "3. 睡眠分析，输出深睡、浅睡和 REM 占比；",
    "4. 50 米防水，支持游泳模式；",
    "5. 电池续航 14 天，磁吸充电。",
    "",
    "使用说明：",
    "首次使用请先充电 2 小时。下载 SmartWear App 并完成绑定，",
    "绑定后可在 App 中设置目标、查看历史数据和导出报告。",
    "",
    "保修政策：自购买之日起一年内，非人为损坏免费维修。",
]
y = 780
for line in text_lines:
    c.drawString(60, y, line)
    y -= 22
c.save()
print("✅ 已生成演示 PDF：", pdf_path)

# %%
# 加载 PDF 并构建问答链
from langchain_community.document_loaders import PyPDFLoader

pdf_loader = PyPDFLoader(pdf_path)
pdf_docs = pdf_loader.load()
print(f"PDF 加载：{len(pdf_docs)} 页")
print("第一页内容预览：", pdf_docs[0].page_content[:100].replace("\n", " "))

# 拆分 + 向量化
pdf_chunks = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40).split_documents(pdf_docs)
shutil.rmtree("../data/chroma_pdf", ignore_errors=True)
pdf_vs = Chroma.from_documents(pdf_chunks, embeddings, persist_directory="../data/chroma_pdf")
pdf_retriever = pdf_vs.as_retriever(search_kwargs={"k": 3})

# 单轮 PDF 问答（不需要对话历史，用独立提示词）
pdf_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是文档问答助手，请仅依据「参考上下文」回答，不要编造。回答使用中文。"),
    ("user", "参考上下文：\n{context}\n\n问题：{question}"),
])

pdf_rag = (
    {"context": pdf_retriever | format_docs, "question": RunnablePassthrough()}
    | pdf_prompt
    | llm
    | StrOutputParser()
)

for q in ["SmartWear 的电池能续航多久？", "手环支持哪些健康监测功能？", "保修期是多久？"]:
    print(f"问：{q}")
    print(f"答：{pdf_rag.invoke(q)}\n")

# %% [markdown]
# ## 11.5 综合实战：带记忆的知识库助手
#
# 把"对话式 RAG + 多文档"整合成最终形态：既能多轮追问，又能跨多个知识源回答。

# %%
# 合并两个知识库的检索结果（LangChain 知识库 + PDF 产品手册）
# 注意：MergerRetriever 位于 langchain.retrievers（不同版本位置不同）
from langchain.retrievers import MergerRetriever

merged_retriever = MergerRetriever(retrievers=[retriever, pdf_retriever])

def format_docs_v2(docs):
    seen = set()
    out = []
    for d in docs:
        if d.page_content not in seen:
            seen.add(d.page_content)
            out.append(d.page_content)
    return "\n\n".join(out)

def rewrite_and_retrieve_v2(inputs: dict) -> dict:
    rewritten = rewrite_chain.invoke({"history": inputs["history"], "question": inputs["question"]})
    docs = merged_retriever.invoke(rewritten)
    return {"question": rewritten, "context": format_docs_v2(docs), "history": inputs["history"]}

assistant_core = RunnableLambda(rewrite_and_retrieve_v2) | answer_prompt | llm | StrOutputParser()

store2 = {}
def get_history2(sid):
    if sid not in store2:
        store2[sid] = InMemoryChatMessageHistory()
    return store2[sid]

knowledge_assistant = RunnableWithMessageHistory(
    assistant_core, get_history2,
    input_messages_key="question", history_messages_key="history",
)

config = {"configurable": {"session_id": "assistant-1"}}

for q in [
    "LangChain 的 RAG 能力是什么意思？",
    "那 SmartWear 手环能测血氧吗？",
    "这两者有什么关系吗？",   # 考验模型的判断力
]:
    print(f"问：{q}")
    print(f"答：{knowledge_assistant.invoke({'question': q}, config=config)}\n")

# %% [markdown]
# ## 11.6 小结
#
# 本章掌握了：
# 1. ✅ 问题改写（query rewriting）：把追问改写成可检索的完整问题
# 2. ✅ 对话式 RAG：改写 -> 检索 -> 回答 + RunnableWithMessageHistory 记忆
# 3. ✅ PDF 加载（PyPDFLoader）与 PDF 问答
# 4. ✅ MergerRetriever 合并多个知识源
# 5. ✅ 综合实战：带记忆的多知识库问答助手
#
# **下一章**将学习官方教程中的文本分类与信息抽取两个经典应用。
