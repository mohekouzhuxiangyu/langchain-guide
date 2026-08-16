# %% [markdown]
# # 第 8 章：智能体（Agents）与 LangGraph
#
# 官方文档参考：[构建智能体教程](https://www.langchain.com.cn/docs/tutorials/agents/) 与
# [LangGraph 教程](https://langchain-ai.github.io/langgraph/tutorials/)。
#
# 本章目标：
# - 理解 Agent（智能体）的概念与"Agent 循环"
# - 掌握 LangGraph 的核心概念：State、Node、Edge、StateGraph
# - 用 `create_react_agent` 快速构建 ReAct 智能体
# - 手动搭建一个 Agent 图（理解底层机制）
# - 给智能体配置记忆（checkpointer）
# - 流式查看智能体的思考与行动过程
#
# **Agent = 大模型 + 工具 + 循环决策**。与"固定链"不同，Agent 能根据任务自主决定
# "调用哪个工具、调用几次、什么时候结束"，非常适合开放式任务。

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
# ## 8.1 准备工具
#
# 智能体需要用工具与外部世界交互。这里准备一个计算器和一个小型知识库查询工具。

# %%
from langchain_core.tools import tool

@tool
def add(a: float, b: float) -> float:
    """计算两个数的和。"""
    return a + b

@tool
def multiply(a: float, b: float) -> float:
    """计算两个数的乘积。"""
    return a * b

@tool
def divide(a: float, b: float) -> float:
    """计算 a 除以 b 的结果。"""
    if b == 0:
        raise ValueError("除数不能为 0")
    return a / b

@tool
def sqrt(x: float) -> float:
    """计算 x 的平方根。"""
    if x < 0:
        raise ValueError("负数没有实数平方根")
    return x ** 0.5

@tool
def search_knowledge_base(query: str) -> str:
    """在本地知识库中检索信息。"""
    knowledge = {
        "langchain": "LangChain 是一个用于构建大语言模型应用的开源框架，提供模型集成、提示词管理、链、智能体、RAG 等能力。",
        "deepseek": "DeepSeek 是由深度求索公司开发的国产大语言模型，API 兼容 OpenAI 格式，提供 deepseek-v4-flash 和 deepseek-v4-pro 等模型。",
        "rag": "RAG（检索增强生成）是把外部知识检索结果注入模型提示词，从而让模型回答超出训练数据范围的问题。",
    }
    for k, v in knowledge.items():
        if k in query.lower():
            return v
    return f"知识库中没有关于「{query}」的信息。"

tools = [add, multiply, divide, sqrt, search_knowledge_base]
print("✅ 已准备工具：", [t.name for t in tools])

# %% [markdown]
# ## 8.2 LangGraph 核心概念
#
# LangGraph 用**图**来描述 Agent 的执行流程：
# - **State（状态）**：整个执行过程中共享的数据（如消息列表），在节点间传递
# - **Node（节点）**：一个执行单元（如"调用模型"、"执行工具"）
# - **Edge（边）**：节点间的连线，决定执行顺序
# - **Conditional Edge（条件边）**：根据当前状态决定下一步走向哪个节点
#
# 最简单的 Agent 图只有两个节点：**agent**（调用模型，决定下一步）和 **tools**（执行工具），
# 构成一个循环：`agent -> (有工具调用? -> tools) / (无工具调用? -> 结束)`。

# %%
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage

# 1) 定义共享状态：消息列表（add_messages 是消息合并器，自动追加）
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# 2) 定义节点：agent（模型调用 + 工具绑定）
llm_with_tools = llm.bind_tools(tools)

def agent_node(state: AgentState) -> dict:
    """调用模型，返回新的 AI 消息。"""
    result = llm_with_tools.invoke(state["messages"])
    return {"messages": [result]}

# 3) 定义节点：tools（自动执行所有请求的工具）
tool_node = ToolNode(tools)

# 4) 定义路由：判断是否继续调用工具
def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    return "tools" if last_message.tool_calls else END

# 5) 组装图
graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")   # 工具执行完回到 agent 继续决策

app = graph.compile()
print("✅ Agent 图编译完成")

# %% [markdown]
# ## 8.3 运行手动搭建的 Agent
#
# 输入一个问题，观察 Agent 的完整决策过程：它会自主决定调用哪些工具、调用几次。

# %%
from langchain_core.messages import HumanMessage

result = app.invoke({"messages": [HumanMessage(content="帮我计算 (12 + 35) * 4 的平方根，保留 2 位小数")]})

print("== 完整消息流 ==")
for m in result["messages"]:
    role = type(m).__name__
    tool_calls = getattr(m, "tool_calls", [])   # 只有 AIMessage 才有 tool_calls 属性
    if tool_calls:
        print(f"[{role}] 请求调用工具：{[(tc['name'], tc['args']) for tc in tool_calls]}")
    elif m.content:
        print(f"[{role}] {m.content[:200]}")

# %% [markdown]
# ## 8.4 create_react_agent：一行代码创建智能体
#
# `langgraph.prebuilt.create_react_agent` 把上面的"agent + tools 循环"封装好，
# 是官方教程推荐的最快方式（ReAct = Reasoning + Acting，推理与行动交替）。

# %%
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(llm, tools)

resp = agent.invoke({"messages": [HumanMessage(content="什么是 RAG？它和 LangChain 有什么关系？")]})
print("== Agent 回答 ==")
for m in resp["messages"]:
    if m.content:
        print(f"[{type(m).__name__}] {m.content[:300]}")
        print()

# %% [markdown]
# ## 8.5 流式观察 Agent 的行动过程
#
# `stream` 模式可以看到每一步（agent 思考 / 工具执行）的实时输出。
# 对于复杂任务，这既是用户体验（显示"正在思考..."），也是调试利器。

# %%
print("== 流式输出 ==")
for event in agent.stream(
    {"messages": [HumanMessage(content="计算 25 的平方根，再乘以 3，最后加上 10 等于多少？")]},
    stream_mode="updates",
):
    for node_name, node_output in event.items():
        msgs = node_output.get("messages", [])
        if not msgs:
            continue
        m = msgs[-1]
        if node_name == "tools":
            print(f"🛠️ [工具执行] {m.content}")
        elif getattr(m, "tool_calls", []):
            print(f"🤖 [模型决策] 调用 {[(tc['name'], tc['args']) for tc in m.tool_calls]}")
        elif m.content:
            print(f"✅ [最终回答] {m.content}")

# %% [markdown]
# ## 8.6 给 Agent 添加记忆
#
# 传入 `checkpointer` 后，Agent 可以跨多轮对话记住上下文（用 `thread_id` 标识会话）。
# 生产环境可用 `SqliteSaver` / `PostgresSaver` 持久化到磁盘/数据库。

# %%
from langgraph.checkpoint.memory import MemorySaver

# 带记忆的 Agent
memory_agent = create_react_agent(llm, tools, checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "agent-session-1"}}

# 第一轮：让 Agent 记住一个数字
r1 = memory_agent.invoke(
    {"messages": [HumanMessage(content="请记住我的幸运数字是 7，不要计算，只需要记住。")]},
    config=config,
)
print("第一轮回答：", r1["messages"][-1].content)

# 第二轮：利用记忆
r2 = memory_agent.invoke(
    {"messages": [HumanMessage(content="我的幸运数字乘以 6 等于多少？")]},
    config=config,
)
print("第二轮回答：", r2["messages"][-1].content)

# 新 thread_id = 新会话，什么都不记得
config2 = {"configurable": {"thread_id": "agent-session-2"}}
r3 = memory_agent.invoke(
    {"messages": [HumanMessage(content="我的幸运数字是多少？")]},
    config=config2,
)
print("新会话的回答：", r3["messages"][-1].content)

# %% [markdown]
# ## 8.7 多工具复杂任务实战
#
# 让 Agent 完成一个需要"多次工具调用 + 组合推理"的任务，直观感受 Agent 的威力：

# %%
resp = agent.invoke({"messages": [HumanMessage(content="一个长方形的长是 15，宽是 8。请先算出面积，再算出周长的平方根，最后告诉我结果并解释计算过程。")]})

for m in resp["messages"]:
    if getattr(m, "tool_calls", []):
        print(f"🤖 调用：{[(tc['name'], tc['args']) for tc in m.tool_calls]}")
    elif m.content and m.type == "ai":
        print(f"✅ {m.content}")
    elif m.type == "tool":
        print(f"🛠️ 结果：{m.content}")

# %% [markdown]
# ## 8.8 小结
#
# 本章掌握了：
# 1. ✅ Agent 概念：模型 + 工具 + 循环决策
# 2. ✅ LangGraph 核心：StateGraph / Node / Edge / Conditional Edge
# 3. ✅ 手写 Agent 图（理解底层机制）
# 4. ✅ `create_react_agent` 快速创建 ReAct 智能体
# 5. ✅ stream 流式观察决策过程
# 6. ✅ checkpointer 记忆（thread_id 会话）
# 7. ✅ 多工具复杂任务实战
#
# **下一章**将进入 RAG（检索增强生成）的世界——让模型回答它"没学过"的知识。
