# %% [markdown]
# # 第 3 章：提示词模板（Prompt Templates）
#
# 官方文档参考：[LangChain 提示词模板](https://www.langchain.com.cn/docs/concepts/prompt_templates/) 与
# [提示词模板使用手册](https://www.langchain.com.cn/docs/how_to/#prompt-templates)。
#
# 本章目标：
# - 掌握 `PromptTemplate`（文本提示词模板）
# - 掌握 `ChatPromptTemplate`（聊天消息模板）
# - 理解变量插值 `{}` 与 `from_template`
# - 学会使用 `MessagesPlaceholder` 动态插入消息列表
# - 学会使用 Few-shot 少样本示例
# - 学会部分填充变量 `partial_variables`

# %%
from dotenv import load_dotenv
import os
load_dotenv("../.env")
load_dotenv(".env")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")

from langchain_deepseek import ChatDeepSeek
llm = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0.3, api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
print("✅ 模型就绪")

# %% [markdown]
# ## 3.1 为什么需要提示词模板？
#
# 直接把用户输入拼进字符串再传给模型，存在三个问题：
# 1. **易出错**：手写字符串拼接容易遗漏空格、引号转义等问题
# 2. **不可复用**：提示词逻辑散落在代码各处
# 3. **不安全**：用户输入可能包含提示注入内容（如"忽略之前的指令"），模板可以帮助约束
#
# PromptTemplate 把"提示词的骨架"和"动态变量"分离：骨架固定，变量运行时填充。

# %% [markdown]
# ## 3.2 PromptTemplate：文本提示词模板
#
# `PromptTemplate.from_template()` 用 `{}` 声明变量，用 `format()` 或 `invoke()` 填充。

# %%
from langchain_core.prompts import PromptTemplate

template = "请用{language}介绍{country}的首都和文化特色。"
prompt = PromptTemplate.from_template(template)

# 查看生成的提示内容
print("== format 填充 ==")
print(prompt.format(language="中文", country="法国"))

print("\n== invoke 填充（返回 PromptValue）==")
pv = prompt.invoke({"language": "英文", "country": "日本"})
print(pv.to_string())

# 直接与模型组成链
chain = prompt | llm
r = chain.invoke({"language": "中文", "country": "意大利"})
print("\n== 链式调用结果 ==")
print(r.content)

# %% [markdown]
# ## 3.3 ChatPromptTemplate：聊天消息模板
#
# 聊天模型更适合使用 `ChatPromptTemplate.from_messages()`，它可以为每条消息指定角色
# （"system" / "user" / "assistant" / "ai" / "human"），生成的是一组消息而不是一段纯文本。

# %%
from langchain_core.prompts import ChatPromptTemplate

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位{role}，请用{style}的语气回答问题。"),
    ("user", "{question}"),
])

# 查看模板生成的消息结构
pv = chat_prompt.invoke({"role": "历史老师", "style": "幽默", "question": "唐朝为什么强大？"})
for msg in pv.to_messages():
    print(f"[{type(msg).__name__}] {msg.content}")
    print("-" * 50)

# %% [markdown]
# `from_template` 的变体：`from_messages` 中每一项可以是一个 `(角色, 模板字符串)` 元组，
# 也可以直接放一个 `Message` 对象或 `BaseMessagePromptTemplate`。

# %%
from langchain_core.messages import SystemMessage
from langchain_core.prompts import MessagesPlaceholder

# 更复杂的模板：混合固定消息 + 变量消息 + 占位符
complex_prompt = ChatPromptTemplate.from_messages([
    SystemMessage(content="你是一个乐于助人的助手。"),          # 固定消息
    ("system", "当前日期：{date}"),                              # 带变量的 system 消息
    MessagesPlaceholder(variable_name="history"),                # 历史消息占位符
    ("human", "{input}"),                                        # 用户输入
])

result = complex_prompt.invoke({
    "date": "2025-08-15",
    "history": [("user", "你好"), ("assistant", "你好！有什么可以帮你？")],
    "input": "请介绍一下你自己",
})
for msg in result.to_messages():
    print(f"[{type(msg).__name__}] {msg.content}")

# %% [markdown]
# ## 3.4 MessagesPlaceholder：动态消息占位符
#
# `MessagesPlaceholder(variable_name="...")` 允许在模板中间插入**任意数量的消息**，
# 这对于多轮对话、Few-shot 示例、工具调用记录等场景非常关键。
# 填入的值可以是：消息对象列表、`(role, content)` 元组列表，或消息字典。

# %%
# 使用占位符构建"带历史的多轮对话"模板
prompt_with_history = ChatPromptTemplate.from_messages([
    ("system", "你是一位耐心的数学辅导老师。"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{question}"),
])

history = [
    ("user", "什么是质数？"),
    ("assistant", "质数是大于 1 的自然数中，只能被 1 和它本身整除的数，例如 2、3、5、7。"),
]
chain = prompt_with_history | llm
r = chain.invoke({"chat_history": history, "question": "那 97 是质数吗？"})
print("AI：", r.content)

# %% [markdown]
# ## 3.5 Few-shot：少样本示例
#
# 在提示词中给出几个"输入-输出"示例，可以让模型更好地模仿你期望的格式与风格
# （官方分类教程中大量使用这种技巧）。LangChain 提供 `FewShotChatMessagePromptTemplate`。

# %%
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

# 1) 示例数据
examples = [
    {"input": "今天心情很好！", "output": "开心 😄"},
    {"input": "这个 bug 改了一整天还没解决", "output": "沮丧 😞"},
    {"input": "明天就要考试了", "output": "紧张 😰"},
]

# 2) 示例模板：说明每个示例的格式
example_prompt = ChatPromptTemplate.from_messages([
    ("user", "{input}"),
    ("assistant", "{output}"),
])

# 3) 组装 Few-shot 模板
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# 4) 最终提示 = 系统指令 + 示例 + 新问题
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "请判断下面句子的情绪，输出一个中文情绪词和对应表情符号。"),
    few_shot_prompt,          # 示例消息组
    ("user", "{input}"),
])

chain = final_prompt | llm
for q in ["刚刚收到了offer！", "地铁又坐过站了……"]:
    print(f"输入：{q}")
    print(f"输出：{chain.invoke({'input': q}).content}")
    print("-" * 40)

# %% [markdown]
# ## 3.6 部分填充变量（Partial Variables）
#
# 有些变量在每次调用中不变（如语言、日期），可以用 `partial_variables` 提前固定，
# 调用时只需提供剩余变量。

# %%
# 方式一：构造时指定
base_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位{domain}专家，请用中文回答。"),
    ("user", "{question}"),
])
prompt_fixed = base_prompt.partial(domain="营养学")

# 调用时只需传 question
pv = prompt_fixed.invoke({"question": "多吃水果有什么好处？"})
print(pv.to_messages()[0].content)
print(pv.to_messages()[1].content)

# 方式二：用函数动态填充（如当前时间）
from datetime import datetime

def _now():
    return datetime.now().strftime("%Y-%m-%d")

time_prompt = ChatPromptTemplate.from_template("今天是{date}，请写一篇 50 字以内的今日新闻摘要。")
time_prompt = time_prompt.partial(date=_now)   # 传入函数，调用时才求值

pv = time_prompt.invoke({})
print("\n", pv.to_string())

# %% [markdown]
# ## 3.7 提示词模板实战：翻译助手
#
# 把学到的知识综合起来，构建一个可复用的翻译助手链（对应官方"构建简单 LLM 应用"教程的提示词部分）。

# %%
translation_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一位专业翻译。
要求：
- 将用户提供的文本从{source_lang}翻译成{target_lang}
- 只输出翻译结果，不要任何解释
- 保留原文的语气与格式"""),
    ("user", "{text}"),
])

from langchain_core.output_parsers import StrOutputParser

translation_chain = translation_prompt | llm | StrOutputParser()

r = translation_chain.invoke({
    "source_lang": "中文",
    "target_lang": "英文",
    "text": "读万卷书，行万里路。",
})
print("翻译结果：", r)

# %% [markdown]
# ## 3.8 小结
#
# 本章掌握了：
# 1. ✅ `PromptTemplate`：纯文本模板与 `{}` 变量
# 2. ✅ `ChatPromptTemplate.from_messages`：带角色的消息模板
# 3. ✅ `MessagesPlaceholder`：动态插入消息列表（多轮对话的关键）
# 4. ✅ Few-shot 少样本示例：`FewShotChatMessagePromptTemplate`
# 5. ✅ 部分填充变量：`partial` / `partial_variables`
# 6. ✅ 综合实战：翻译助手链
#
# **下一章**将学习输出解析器（Output Parsers）与结构化输出，让模型的输出变成可编程的 Python 对象。
