# %% [markdown]
# # 第 2 章：聊天模型（Chat Models）深入
#
# 官方文档参考：[LangChain 聊天模型概念](https://www.langchain.com.cn/docs/concepts/chat_models/)。
#
# 本章目标：
# - 深入理解聊天模型的输入输出结构
# - 掌握 System / Human / AI / Tool 四种消息的配合使用
# - 了解 `content` 的多样性（文本、多模态——DeepSeek 目前仅文本）
# - 学会统计 token 用量与计算费用
# - 了解 `stop`、`frequency_penalty` 等高级参数
# - 学会处理 API 错误与重试
# - 了解 LangChain 的 LLM 缓存机制

# %%
from dotenv import load_dotenv
import os
load_dotenv("../.env")
load_dotenv(".env")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")

from langchain_deepseek import ChatDeepSeek

llm = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0.7, api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
print("✅ 模型就绪：", DEEPSEEK_MODEL)

# %% [markdown]
# ## 2.1 ChatModel 的输入与输出
#
# **输入**：`BaseMessage` 或消息列表。
# **输出**：`AIMessage`（包含 `content` 和 `response_metadata`）。
#
# 聊天模型的核心能力是"多轮对话上下文"。消息列表的顺序代表对话的时间线。

# %%
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# 模拟一个角色扮演场景
messages = [
    SystemMessage(content="你是一位资深的产品经理，擅长用简洁的语言给出产品建议。"),
    HumanMessage(content="我想做一个帮助用户养成阅读习惯的 App，给我 3 条建议。"),
]
r = llm.invoke(messages)
print("AI：", r.content)

# 把上面的回复追加进历史，继续追问
messages.append(r)  # AIMessage 直接追加
messages.append(HumanMessage(content="其中哪一条最重要？为什么？"))

r2 = llm.invoke(messages)
print("\n追问后 AI：", r2.content)

# %% [markdown]
# 注意上面的用法：`messages.append(r)` 把上一轮的 `AIMessage` 追加到列表里，
# 再追加新的 `HumanMessage`，模型就能"记得"之前的对话。这就是多轮对话的基本实现方式
# （更完善的记忆方案见第 7 章"记忆与对话历史"）。

# %% [markdown]
# ## 2.2 SystemMessage 的使用技巧
#
# SystemMessage 是"看不见的说明书"，在每轮对话中都会生效。设计良好的系统提示词可以显著提升效果。
# 常见的系统提示词结构：**角色 + 任务 + 约束 + 输出格式**。

# %%
system_prompt = """你是一位专业的 Python 代码评审专家。

任务：对用户提交的 Python 代码进行评审。
约束：
1. 只指出真正的问题，不要吹毛求疵；
2. 每条建议要给出修改后的代码示例；
3. 使用中文回复。
输出格式：
- 总体评价（一句话）
- 问题清单（编号列出）
- 修改建议（代码块）
"""

messages = [
    SystemMessage(content=system_prompt),
    HumanMessage(content="""def calc(nums):
    s = 0
    for i in nums:
        s = s + i
    return s"""),
]
r = llm.invoke(messages)
print(r.content)

# %% [markdown]
# ## 2.3 content 的多种形态
#
# OpenAI 兼容 API 中，消息的 `content` 可以是一个字符串，也可以是一个**内容块列表**（用于多模态）。
# DeepSeek v4 目前仅支持文本，但 LangChain 的接口是统一的——换成支持图像的模型（如 GPT-4o）时代码无需大改。

# %%
from langchain_core.messages import HumanMessage

# 字符串形式（最常见）
m1 = HumanMessage(content="你好")

# 内容块列表形式（为多模态预留的结构）
m2 = HumanMessage(content=[
    {"type": "text", "text": "请描述这张图片"},
    # {"type": "image_url", "image_url": {"url": "https://..."}},  # DeepSeek 暂不支持图像
])

for m in (m1, m2):
    print(type(m).__name__, "->", m.content)

# %% [markdown]
# ## 2.4 Token 用量统计与成本计算
#
# 每次调用的 token 用量在 `response_metadata["token_usage"]` 中。
# DeepSeek v4 的计费按"输入 + 输出 token"计算，思考模式的推理 token 也会计费。
# 我们还以用 `llm.get_num_tokens()` 预估一段文本会消耗多少 token。

# %%
# 预估 token 数
text = "LangChain 是一个用于构建大语言模型应用的框架。"
print("预估 token 数：", llm.get_num_tokens(text))

# 实际调用并查看用量
r = llm.invoke("请写一首关于秋天的五言绝句")
usage = r.response_metadata["token_usage"]
print("\n== 本次调用 token 用量 ==")
for k, v in usage.items():
    print(f"  {k}: {v}")

# 估算成本（以 deepseek-v4-flash 为例，价格请以官方为准）
input_price_per_m = 0.0   # 单位：元/百万token，示例值
output_price_per_m = 0.0
cost = usage.get("prompt_tokens", 0) / 1e6 * input_price_per_m + \
       usage.get("completion_tokens", 0) / 1e6 * output_price_per_m
print(f"  估算成本：¥{cost:.6f}（价格以 DeepSeek 官方定价为准）")

# %% [markdown]
# ## 2.5 高级参数：stop、frequency_penalty 等
#
# - `stop`：遇到指定字符串立即停止生成
# - `presence_penalty`：话题多样性惩罚（>0 鼓励谈论新话题）
# - `frequency_penalty`：重复度惩罚（>0 减少重复）
# - `seed`：固定随机种子，让输出更可复现（DeepSeek 兼容参数，按需使用）

# %%
# stop 参数：让模型在说完第一点后停下
llm_stop = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0, stop=["2."])
r = llm_stop.invoke("列出学习编程的 3 个好处，用 1. 2. 3. 编号")
print(r.content)

# %%
# 重复惩罚对比
llm_fp = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0.5, frequency_penalty=1.5)
r = llm_fp.invoke("用不同的说法夸一夸杭州这座城市")
print(r.content)

# %% [markdown]
# ## 2.6 错误处理与重试
#
# 真实项目中 API 调用可能因网络波动、限流（429）、超时等原因失败。
# LangChain 提供：
# - `max_retries`：自动重试次数（默认 2）
# - `timeout`：请求超时时间（秒）
# - `with_retry()`：为 Runnable 手动包装重试逻辑
# - 也可以用 `try/except` 捕获异常

# %%
# 带重试与超时配置的模型
llm_robust = ChatDeepSeek(
    model=DEEPSEEK_MODEL,
    temperature=0,
    max_retries=3,   # 失败后自动重试 3 次
    timeout=60,      # 单次请求超时 60 秒
)

# 使用 with_retry 包装：自定义重试次数与回退策略
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

chain = (llm_robust | StrOutputParser()).with_retry(
    stop_after_attempt=3,   # 最多尝试 3 次
)
print("重试链调用结果：", chain.invoke("你好，请回复'收到'"))

# %%
# 显式异常捕获
from langchain_core.exceptions import OutputParserException
try:
    # 故意传入一个会导致错误的非法类型（演示捕获机制）
    bad_input = {"role": "user"}   # 不是合法的消息或字符串
    llm.invoke(bad_input)
except Exception as e:
    print(f"捕获到异常：{type(e).__name__}: {str(e)[:120]}")

# %% [markdown]
# ## 2.7 LLM 缓存（Cache）
#
# 对完全相同的请求，缓存可以避免重复调用 API，节省成本和时间。
# LangChain 提供内存缓存 `InMemoryCache`，只需一行代码全局启用。

# %%
from langchain.globals import set_llm_cache
from langchain_core.caches import InMemoryCache

set_llm_cache(InMemoryCache())   # 全局启用内存缓存

import time
q = "用一句话解释什么是向量数据库"

t0 = time.time()
r1 = llm.invoke(q)
t1 = time.time()
print(f"第一次调用：{t1 - t0:.2f}s -> {r1.content}")

t0 = time.time()
r2 = llm.invoke(q)
t2 = time.time()
print(f"第二次调用（命中缓存）：{t2 - t0:.2f}s")
print("两次结果一致：", r1.content == r2.content)

# 用完恢复默认（不缓存）
set_llm_cache(None)

# %% [markdown]
# ## 2.8 小结
#
# 本章掌握了：
# 1. ✅ 多轮对话：消息列表 + 追加 AIMessage
# 2. ✅ SystemMessage 提示词工程技巧（角色/任务/约束/输出格式）
# 3. ✅ content 的字符串与内容块列表两种形态
# 4. ✅ token 用量统计与成本估算
# 5. ✅ stop / frequency_penalty 等高级参数
# 6. ✅ 错误处理：max_retries、timeout、with_retry、try/except
# 7. ✅ 内存缓存 InMemoryCache
#
# **下一章**将学习提示词模板（Prompt Templates），把"提示词工程"沉淀为可复用的代码。
