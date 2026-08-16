# %% [markdown]
# # 第 7 章：记忆与对话历史
#
# 官方文档参考：[LangChain 对话历史](https://www.langchain.com.cn/docs/concepts/memory/) 与
# [记忆使用手册](https://www.langchain.com.cn/docs/how_to/message_history/)。
#
# 本章目标：
# - 理解"记忆"的本质：把历史消息传给模型
# - 掌握 `InMemoryChatMessageHistory` 消息历史存储
# - 掌握 `RunnableWithMessageHistory` 给链添加记忆
# - 学会用 session_id 区分不同用户的对话
# - 了解 LangGraph 的持久化记忆方案
#
# 模型本身是"无状态"的——每次调用都是全新开始。**记忆 = 把对话历史保存下来，在下一次调用时一起发给模型**。

# %%
from dotenv import load_dotenv
import os
load_dotenv("../.env")
load_dotenv(".env")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")

from langchain_deepseek import ChatDeepSeek
llm = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0.5, api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
print("✅ 模型就绪")

# %% [markdown]
# ## 7.1 没有记忆 vs 手动记忆
#
# 先看一个"没有记忆"的失败案例：

# %%
from langchain_core.messages import HumanMessage

# 失败案例：模型不记得之前的对话
print("【无记忆】")
r1 = llm.invoke([HumanMessage(content="我的名字叫小明")])
print("第一轮：", r1.content)

r2 = llm.invoke([HumanMessage(content="我叫什么名字？")])
print("第二轮：", r2.content)

# 手动携带历史（相当于自己实现了记忆）
print("\n【手动记忆】")
history = [HumanMessage(content="我的名字叫小明")]
r1 = llm.invoke(history)
history.append(r1)
history.append(HumanMessage(content="我叫什么名字？"))
r2 = llm.invoke(history)
print("第二轮（携带历史）：", r2.content)

# %% [markdown]
# ## 7.2 InMemoryChatMessageHistory：消息历史存储
#
# LangChain 提供标准的消息历史类，负责"存消息、取消息"。`InMemoryChatMessageHistory` 把历史存在内存中
# （重启后消失，适合学习演示）。

# %%
from langchain_core.chat_history import InMemoryChatMessageHistory

history = InMemoryChatMessageHistory()

# 添加消息
history.add_user_message("你好，我叫小红")
history.add_ai_message("你好小红！很高兴认识你。")

print("所有消息：")
for m in history.messages:
    print(f"  [{type(m).__name__}] {m.content}")

print("\n消息数量：", len(history.messages))

# 清空
history.clear()
print("清空后数量：", len(history.messages))

# %% [markdown]
# ## 7.3 RunnableWithMessageHistory：给链加记忆
#
# 这是官方推荐的最简单方案：
# - 提示词模板里用 `MessagesPlaceholder` 留出历史位置
# - `RunnableWithMessageHistory` 包装链，自动管理历史存取
# - 通过 `session_id` 参数区分不同会话（不同用户/不同对话）

# %%
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

# 1) 模板：system + 历史占位符 + 用户输入
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位友好的聊天助手，会记住对话中提到过的信息。"),
    MessagesPlaceholder(variable_name="history"),
    ("user", "{input}"),
])

# 2) 基础链
chain = prompt | llm | StrOutputParser()

# 3) 存储：session_id -> 消息历史
store = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 4) 包装成带记忆的链
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",      # 用户输入对应的字段
    history_messages_key="history",  # 模板中历史占位符的字段名
)

# 5) 使用：传 config={"configurable": {"session_id": ...}}
resp = chain_with_history.invoke(
    {"input": "你好！我的名字叫小明，我喜欢吃火锅。"},
    config={"configurable": {"session_id": "session-001"}},
)
print("第一轮：", resp)

resp = chain_with_history.invoke(
    {"input": "我叫什么名字？我喜欢吃什么？"},
    config={"configurable": {"session_id": "session-001"}},
)
print("第二轮：", resp)

# %% [markdown]
# ## 7.4 不同 session_id 相互隔离
#
# session_id 是对话的"身份证"：同一个 id 共享历史，不同 id 互不干扰。
# 生产环境中，通常用"用户ID"或"用户ID+会话ID"作为 session_id。

# %%
# 另一个会话（session-002）：模型不记得 session-001 的内容
resp = chain_with_history.invoke(
    {"input": "你还记得我叫什么名字吗？"},
    config={"configurable": {"session_id": "session-002"}},
)
print("session-002 的提问：", resp)

# 回到 session-001：记忆还在
resp = chain_with_history.invoke(
    {"input": "再确认一下，我叫什么？"},
    config={"configurable": {"session_id": "session-001"}},
)
print("session-001 的记忆：", resp)

# %% [markdown]
# ## 7.5 限制历史长度：避免上下文爆炸
#
# 对话越长，token 成本越高、响应越慢。常用策略：
# 1. 只保留最近 N 轮消息
# 2. 把旧消息压缩成摘要（LLM 生成摘要后替换）
#
# 这里演示"只保留最近 4 条消息"的简单做法：

# %%
class TrimmedHistory:
    """自动裁剪的消息历史：内部持有 InMemoryChatMessageHistory，只暴露最近 N 条消息"""
    def __init__(self, max_messages: int = 4):
        self._hist = InMemoryChatMessageHistory()
        self.max_messages = max_messages

    @property
    def messages(self):
        return self._hist.messages[-self.max_messages:]

    def add_message(self, message) -> None:
        self._hist.add_message(message)

    def add_user_message(self, content) -> None:
        self._hist.add_user_message(content)

    def add_ai_message(self, content) -> None:
        self._hist.add_ai_message(content)

# 用裁剪版历史重建带记忆的链
store2 = {}
def get_trimmed_history(session_id: str) -> TrimmedHistory:
    if session_id not in store2:
        store2[session_id] = TrimmedHistory(max_messages=4)
    return store2[session_id]

chain_trimmed = RunnableWithMessageHistory(chain, get_trimmed_history,
                                           input_messages_key="input",
                                           history_messages_key="history")

for i in range(6):
    r = chain_trimmed.invoke(
        {"input": f"这是第 {i+1} 句话，请用'收到{i+1}'回复"},
        config={"configurable": {"session_id": "trim-1"}},
    )
print("连续 6 轮后，历史中实际保留的消息数：", len(store2["trim-1"].messages))

# %% [markdown]
# ## 7.6 LangGraph 持久化记忆
#
# LangGraph 提供了更强的记忆方案：`MemorySaver` 检查点（checkpointer）可以在图执行的
# **任意节点之间**保存状态，重启进程后仍可恢复（配合 SQLite/Postgres 可持久化到磁盘）。
# 完整用法见第 8 章智能体。这里先演示基本概念：

# %%
from langgraph.checkpoint.memory import MemorySaver

saver = MemorySaver()
print("✅ MemorySaver 就绪：", type(saver).__name__)
print("   它可以把 LangGraph 图的状态保存为检查点，并通过 thread_id 恢复。")

# %% [markdown]
# ## 7.7 记忆实战：记住用户偏好的旅行助手
#
# 综合练习：一个能记住用户偏好的小助手。

# %%
travel_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位旅行规划助手。对话中用户会提到自己的偏好（目的地、预算、时间等），请在后续回答中利用这些信息。"),
    MessagesPlaceholder(variable_name="history"),
    ("user", "{input}"),
])
travel_chain = (travel_prompt | llm | StrOutputParser())

store3 = {}
def get_hist(sid):
    if sid not in store3:
        store3[sid] = InMemoryChatMessageHistory()
    return store3[sid]

travel_assistant = RunnableWithMessageHistory(
    travel_chain, get_hist,
    input_messages_key="input", history_messages_key="history",
)

conversations = [
    "我喜欢海边，预算 5000 元左右，想去 3 天",
    "帮我推荐一下目的地",
    "如果下雨怎么办？",
]
for q in conversations:
    r = travel_assistant.invoke({"input": q}, config={"configurable": {"session_id": "travel-1"}})
    print(f"用户：{q}")
    print(f"助手：{r}\n")

# %% [markdown]
# ## 7.8 小结
#
# 本章掌握了：
# 1. ✅ 记忆的本质：把历史消息回传给模型
# 2. ✅ `InMemoryChatMessageHistory` 存取消息
# 3. ✅ `RunnableWithMessageHistory` 给链添加记忆
# 4. ✅ session_id 会话隔离
# 5. ✅ 历史长度裁剪（限制 token 成本）
# 6. ✅ LangGraph MemorySaver 持久化概念
#
# **下一章**将学习智能体（Agents）——用 LangGraph 构建能自主决策、循环调用工具的 Agent。
