# %% [markdown]
# # 第 6 章：工具调用（Tool Calling）
#
# 官方文档参考：[LangChain 工具](https://www.langchain.com.cn/docs/concepts/tools/) 与
# [工具调用使用手册](https://www.langchain.com.cn/docs/how_to/tool_calling/)。
#
# 本章目标：
# - 用 `@tool` 装饰器定义工具
# - 用 `bind_tools` 把工具绑定到模型
# - 理解工具调用的完整循环（模型请求调用 -> 执行工具 -> 回传结果）
# - 掌握 DeepSeek v4 工具调用的注意事项
# - 用 `ToolNode` 自动化执行工具
#
# **工具调用（Function Calling）** 是让模型具备"外部能力"的关键机制：
# 模型本身不能计算、搜索或访问数据库，但它可以**请求**调用你提供的函数，再由你的代码执行。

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
# ## 6.1 用 @tool 定义工具
#
# `@tool` 装饰器把任意 Python 函数变成 LangChain 的 `BaseTool`。
# **函数签名（参数名、类型、docstring）会被自动转换成模型的工具 Schema**，所以写好类型注解和文档字符串非常重要。

# %%
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的积。"""
    return a * b

@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气情况。"""
    # 演示用模拟数据，实际可接入天气 API
    weather_data = {
        "北京": "晴，25°C，空气质量优",
        "上海": "多云，28°C，有微风",
        "广州": "阵雨，30°C，注意带伞",
    }
    return weather_data.get(city, f"暂无{city}的天气数据")

print("工具 add：", add)
print("工具参数 schema：")
print(add.args_schema.model_json_schema() if hasattr(add.args_schema, "model_json_schema") else add.args_schema)

# 工具可以直接被 Python 调用
print("直接调用 add(3, 4) =", add.invoke({"a": 3, "b": 4}))

# %% [markdown]
# ## 6.2 bind_tools：把工具绑定到模型
#
# `model.bind_tools(tools)` 返回一个"知道这些工具存在"的模型。
# 当任务需要工具时，模型会返回 `tool_calls`，而不是直接回答。

# %%
llm_with_tools = llm.bind_tools([add, multiply, get_weather])

# 场景 1：需要计算的提问 -> 模型发起工具调用
resp = llm_with_tools.invoke("请计算 23 * 47 等于多少")
print("模型回复内容：", resp.content)
print("工具调用请求：", resp.tool_calls)

# %%
# 场景 2：不需要工具的提问 -> 模型直接回答
resp2 = llm_with_tools.invoke("你好，介绍一下你自己")
print("工具调用请求：", resp2.tool_calls)
print("直接回答：", resp2.content)

# %% [markdown]
# ## 6.3 工具调用循环：手动执行
#
# 完整的工具调用流程是一个**循环**：
# 1. 模型收到用户问题，判断需要调用工具，返回 `tool_calls`
# 2. 我们的代码**真正执行**工具函数
# 3. 把执行结果封装成 `ToolMessage` 回传给模型
# 4. 模型基于工具结果给出最终回答（可能继续调用下一个工具）
#
# 先演示手动执行：

# %%
from langchain_core.messages import HumanMessage, ToolMessage

tools = {"add": add, "multiply": multiply, "get_weather": get_weather}

# 第一轮：模型请求调用工具
query = "北京天气怎么样？顺便算一下 12 * 8"
resp = llm_with_tools.invoke([HumanMessage(content=query)])
print("模型请求的工具：", resp.tool_calls)

# 执行所有请求的工具，并构造 ToolMessage
messages = [HumanMessage(content=query), resp]
for tc in resp.tool_calls:
    tool_result = tools[tc["name"]].invoke(tc["args"])
    messages.append(ToolMessage(content=str(tool_result), tool_call_id=tc["id"]))
    print(f"执行工具 {tc['name']}({tc['args']}) = {tool_result}")

# 第二轮：把工具结果交给模型，得到最终回答
final = llm_with_tools.invoke(messages)
print("\n最终回答：", final.content)

# %% [markdown]
# ## 6.4 强制调用指定工具
#
# 有时我们希望模型**必须**调用某个工具（例如必须查询数据库再回答）。
# 用 `bind_tools(tools, tool_choice="...")` 强制指定。
#
# > **DeepSeek v4 注意**：默认思考模式下 API 不支持强制 `tool_choice`，需要关闭思考模式。

# %%
llm_forced = ChatDeepSeek(
    model=DEEPSEEK_MODEL, temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
).bind_tools([get_weather], tool_choice="get_weather")

resp = llm_forced.invoke("今天适合去公园吗？")
print("强制调用结果：", resp.tool_calls)

# 执行工具
messages = [HumanMessage(content="今天适合去公园吗？"), resp]
messages.append(ToolMessage(content=str(get_weather.invoke(resp.tool_calls[0]["args"])),
                             tool_call_id=resp.tool_calls[0]["id"]))
final = llm_forced.invoke(messages)
print("最终回答：", final.content)

# %% [markdown]
# ## 6.5 多工具自动执行：ToolNode
#
# 手动循环写起来繁琐。LangGraph 提供了 `ToolNode`，可以自动执行模型请求的所有工具
# 并返回 `ToolMessage` 列表。我们把它接到一个简单的图里（第 8 章会完整介绍 LangGraph）。

# %%
from langgraph.prebuilt import ToolNode

tool_node = ToolNode([add, multiply, get_weather])

# 模拟一轮工具执行
ai_msg = llm_with_tools.invoke("广州天气如何？")
messages = [HumanMessage(content="广州天气如何？"), ai_msg]
print("模型请求的工具：", [tc["name"] for tc in ai_msg.tool_calls])

result = tool_node.invoke(messages)
for m in result:
    print(f"[{type(m).__name__}] content={m.content}")

# %% [markdown]
# ## 6.6 自定义工具：带状态与异常
#
# 真实工具往往需要访问数据库、文件或外部服务。工具函数体内可以做任何 Python 能做的事。

# %%
@tool
def query_stock(symbol: str) -> dict:
    """查询股票代码对应的最新价格（模拟数据）。"""
    import random
    prices = {"AAPL": 189.5, "MSFT": 415.2, "BABA": 82.3, "600519": 1710.0}
    if symbol not in prices:
        raise ValueError(f"未知股票代码: {symbol}")
    return {"symbol": symbol, "price": prices[symbol], "currency": "USD" if symbol.isalpha() else "CNY"}

@tool
def fibonacci(n: int) -> int:
    """计算斐波那契数列的第 n 项（n 从 0 开始）。"""
    if n < 0:
        raise ValueError("n 必须 >= 0")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

llm_multi = llm.bind_tools([query_stock, fibonacci])

resp = llm_multi.invoke("AAPL 的股价是多少？另外斐波那契数列第 20 项是多少？")
print("工具调用请求：", resp.tool_calls)

# %% [markdown]
# ## 6.7 工具调用的错误处理
#
# 如果工具执行抛异常，可以把错误信息作为 `ToolMessage` 回传给模型，让模型自己调整。

# %%
messages = [HumanMessage(content="查询一下代码 XYZ999 的股价"), resp := llm_multi.invoke("查询一下代码 XYZ999 的股价")]
print("模型请求：", resp.tool_calls)

# 执行工具并捕获异常
for tc in resp.tool_calls:
    try:
        result = str(query_stock.invoke(tc["args"]))
    except Exception as e:
        result = f"工具执行出错：{e}"
    messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))

final = llm_multi.invoke(messages)
print("模型面对错误的回答：", final.content)

# %% [markdown]
# ## 6.8 小结
#
# 本章掌握了：
# 1. ✅ `@tool` 装饰器定义工具（类型注解 + docstring 即 schema）
# 2. ✅ `bind_tools` 把工具暴露给模型
# 3. ✅ 工具调用循环：tool_calls -> 执行 -> ToolMessage -> 最终回答
# 4. ✅ 强制工具调用 `tool_choice`（需关闭思考模式）
# 5. ✅ `ToolNode` 自动执行工具
# 6. ✅ 自定义带状态/异常的工具与错误回传
#
# **下一章**将学习记忆与对话历史，让应用记住用户说过的话。
