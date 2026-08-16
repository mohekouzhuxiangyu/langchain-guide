# %% [markdown]
# # 第 1 章：环境搭建与 DeepSeek 模型接入
#
# 本教程参考 LangChain 官方教程（[中文站](https://www.langchain.com.cn/docs/tutorials/) 与 [英文站](https://docs.langchain.com/)）编写。
#
# 本章目标：
# - 安装 LangChain 及其相关依赖包
# - 配置 DeepSeek API Key 与环境变量
# - 完成第一次模型调用
# - 理解 LangChain 中的消息类型（Message）
# - 掌握 `invoke` / `stream` / `batch` 三种调用方式
# - 理解模型参数（temperature、max_tokens 等）
# - 了解 DeepSeek v4 的"思考模式"（reasoning）与 `reasoning_content`
#
# > **说明**：DeepSeek 是国内开源的大语言模型厂商，其 API 兼容 OpenAI 格式。LangChain 通过 `langchain-deepseek` 包提供原生集成（`ChatDeepSeek`）。

# %% [markdown]
# ## 1.1 安装依赖
#
# 在命令行中创建虚拟环境并安装依赖（本教程所有章节共用一套环境）：
#
# ```bash
# python3 -m venv .venv
# source .venv/bin/activate            # Windows: .venv\Scripts\activate
# pip install -U pip
# pip install langchain langchain-core langchain-deepseek \
#             langchain-openai langchain-community langchain-text-splitters \
#             langchain-chroma langchain-huggingface langgraph \
#             python-dotenv jupyterlab ipykernel
# ```
#
# 安装完成后，可以把环境注册到 Jupyter：
#
# ```bash
# python -m ipykernel install --user --name=langchain --display-name "Python (langchain)"
# ```

# %%
# 检查关键包是否安装成功
import importlib

for pkg in ["langchain", "langchain_core", "langchain_deepseek", "langgraph"]:
    m = importlib.import_module(pkg)
    print(f"✅ {pkg} 导入成功")

# %% [markdown]
# ## 1.2 配置 DeepSeek API Key
#
# 有两种方式：
# 1. 在项目根目录创建 `.env` 文件（推荐，本教程已为你创建好）：
#    ```
#    DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
#    DEEPSEEK_BASE_URL=https://api.deepseek.com
#    DEEPSEEK_MODEL=deepseek-v4-flash
#    ```
# 2. 或在命令行设置环境变量：`export DEEPSEEK_API_KEY="sk-..."`（Windows: `set DEEPSEEK_API_KEY=sk-...`）
#
# 我们用 `python-dotenv` 读取 `.env` 文件。注意：**API Key 属于敏感信息，切勿提交到 Git 仓库**（建议在 `.gitignore` 中加入 `.env`）。

# %%
from dotenv import load_dotenv
import os

# 兼容两种运行位置：从 notebooks/ 目录运行用 ../.env；从项目根目录运行用 .env
load_dotenv("../.env")
load_dotenv(".env")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")

assert DEEPSEEK_API_KEY, "未找到 DEEPSEEK_API_KEY，请检查 .env 文件配置！"
print("✅ API Key 已加载（前 8 位）：", DEEPSEEK_API_KEY[:8] + "****")
print("✅ Base URL：", DEEPSEEK_BASE_URL)
print("✅ 默认模型：", DEEPSEEK_MODEL)

# %% [markdown]
# ## 1.3 第一次调用 DeepSeek
#
# `ChatDeepSeek` 是 LangChain 中代表 DeepSeek 聊天模型的类，它实现了 LangChain 统一的 **Runnable 接口**，
# 我们可以用 `invoke` 等方法调用它。
#
# 参数说明：
# - `model`：模型名称。本教程默认使用 `deepseek-v4-flash`（快速、经济）；`deepseek-v4-pro` 是更强的推理模型
# - `temperature`：采样温度，0~2 之间，越高越有创造性
# - `max_tokens`：生成的最大 token 数（注意：思考模式下的推理 token 也会计入）

# %%
from langchain_deepseek import ChatDeepSeek

# 创建一个聊天模型实例
llm = ChatDeepSeek(
    model=DEEPSEEK_MODEL,
    temperature=0.7,
    api_key=DEEPSEEK_API_KEY,   # 不传则自动读取环境变量 DEEPSEEK_API_KEY
    base_url=DEEPSEEK_BASE_URL,
)

# 第一次调用！
resp = llm.invoke("你好！请用一句话介绍你自己")
print("类型：", type(resp).__name__)
print("回答：", resp.content)

# %% [markdown]
# `invoke` 返回的是一个 **`AIMessage`** 对象，其中 `content` 是模型生成的文本，`response_metadata` 里包含 token 用量等元信息。

# %%
print("== 响应元数据 ==")
for k, v in resp.response_metadata.items():
    if k == "token_usage":
        print(f"  token_usage: {v}")
    else:
        print(f"  {k}: {v}")

# %% [markdown]
# ## 1.4 消息类型（Message）
#
# 聊天模型接收和返回的都是**消息（Message）**。LangChain 中最常用的几种消息：
#
# | 消息类型 | 角色 | 说明 |
# | --- | --- | --- |
# | `SystemMessage` | system | 系统设定，约束模型的整体行为 |
# | `HumanMessage` | user | 用户的输入 |
# | `AIMessage` | assistant | 模型的回复 |
# | `ToolMessage` | tool | 工具返回的结果（第 6 章会用到） |
#
# 调用模型时，可以把一段**消息列表**传给 `invoke`，实现多轮对话。

# %%
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

messages = [
    SystemMessage(content="你是一位精通中文和英文的翻译专家，只输出翻译结果，不要多余解释。"),
    HumanMessage(content="请把下面这句话翻译成英文：今天天气真好，我们去公园散步吧。"),
]

resp = llm.invoke(messages)
print("模型回复：", resp.content)
print("消息类型：", type(resp).__name__)

# %% [markdown]
# 可以看到传入消息列表后，模型能遵循 SystemMessage 的设定工作。`AIMessage` 也可以作为历史消息回传，构成多轮对话：

# %%
messages_2 = [
    SystemMessage(content="你是一位简洁的问答助手。"),
    HumanMessage(content="1+1等于几？"),
    AIMessage(content="2"),
    HumanMessage(content="那 2+2 呢？"),
]
resp = llm.invoke(messages_2)
print("多轮对话回复：", resp.content)

# %% [markdown]
# ## 1.5 三种调用方式：invoke / stream / batch
#
# LangChain 的 Runnable 接口提供三种核心调用方法：
#
# - **`invoke(input)`**：输入一个请求，返回完整结果
# - **`stream(input)`**：流式返回，逐块（chunk）生成，适合打字机效果
# - **`batch([input1, input2, ...])`**：批量处理多个输入

# %%
# 流式调用：逐块打印，模拟"打字机"效果
print("【流式输出】")
for chunk in llm.stream("请用三句话介绍 LangChain 是什么"):
    print(chunk.content, end="", flush=True)
print("\n")

# %%
# 批量调用：一次处理多个输入
print("【批量调用】")
results = llm.batch([
    "用一句话介绍北京",
    "用一句话介绍上海",
    "用一句话介绍广州",
])
for i, r in enumerate(results, 1):
    print(f"第 {i} 个回答：{r.content}")

# %% [markdown]
# ## 1.6 模型参数：temperature 与 max_tokens
#
# - `temperature`：控制随机性。0 表示确定性输出（适合数学、抽取等任务），1.5 以上更有创造性
# - `max_tokens`：限制最大生成长度
# - `stop`：遇到指定字符串时停止生成
#
# 我们对比一下不同 temperature 的效果（用同一个问题测试多次）：

# %%
# 低温度：输出稳定
llm_cold = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0)
# 高温度：输出多样
llm_hot = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=1.8)

for name, m in [("temperature=0", llm_cold), ("temperature=1.8", llm_hot)]:
    r = m.invoke("请推荐一个周末放松的方式")
    print(f"【{name}】{r.content}")
    print("-" * 60)

# %%
# 限制最大长度（注意：思考模式下，推理 token 也会计入 max_tokens）
llm_short = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0, max_tokens=30)
r = llm_short.invoke("请详细描述一下大熊猫的生活习性")
print("回答：", repr(r.content))
print("回答长度（字符）：", len(r.content))

# %% [markdown]
# 上面的输出可能是空字符串——因为 `max_tokens=30` 的额度被**思考过程（reasoning）**消耗光了。
# 这正是 DeepSeek v4 思考模式的特点：`max_tokens` 同时限制推理 token 与回答 token。
# 解决办法：关闭思考模式，或用更大的 max_tokens。下面演示关闭思考模式后的效果：

# %%
llm_short2 = ChatDeepSeek(
    model=DEEPSEEK_MODEL, temperature=0, max_tokens=30,
    extra_body={"thinking": {"type": "disabled"}},
)
r = llm_short2.invoke("请详细描述一下大熊猫的生活习性")
print("回答：", r.content)
print("回答长度（字符）：", len(r.content))

# %% [markdown]
# ## 1.7 DeepSeek v4 的思考模式（Reasoning）
#
# DeepSeek v4 系列模型默认开启**思考模式**：模型在给出最终答案前会先进行内部推理。
# 推理内容通过响应中的 `reasoning_content` 字段返回（LangChain 中存放在 `additional_kwargs` 里）。
#
# 思考模式的利弊：
# - ✅ 数学、逻辑、复杂任务上的表现更好
# - ❌ 消耗更多 token、响应更慢
#
# 通过 `extra_body={"thinking": {"type": "disabled"}}` 可以关闭思考模式（后面章节做结构化输出、强制工具调用时可能需要）。

# %%
# 默认（思考模式开启）
r = llm.invoke("小明有 3 个苹果，又买了 5 个，然后吃掉了 2 个，还剩几个？")
print("回答：", r.content)
reasoning = r.additional_kwargs.get("reasoning_content")
print("思考过程（reasoning_content）：", reasoning)

# %%
# 关闭思考模式
llm_no_think = ChatDeepSeek(
    model=DEEPSEEK_MODEL,
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
)
r = llm_no_think.invoke("小明有 3 个苹果，又买了 5 个，然后吃掉了 2 个，还剩几个？")
print("回答：", r.content)
print("是否有思考过程：", r.additional_kwargs.get("reasoning_content"))

# %% [markdown]
# ## 1.8 切换到推理模型 deepseek-v4-pro
#
# `deepseek-v4-pro` 是 DeepSeek v4 系列中的**推理增强版**模型，适合复杂推理任务。
# 可以随时切换模型，LangChain 的调用代码完全不用变（这正是 LangChain 的"模型可互换"设计）。

# %%
# 使用推理模型（推理时间较长，耐心等待）
llm_pro = ChatDeepSeek(model="deepseek-v4-pro", temperature=0)

r = llm_pro.invoke("一个房间里有 100 盏灯，编号 1~100，初始全部关闭。第 i 个人经过时，把编号为 i 的倍数的灯开关按一次。100 个人全部经过后，哪些灯是亮着的？")
print("回答：", r.content[:500])

# %% [markdown]
# ## 1.9 小结
#
# 本章完成了：
# 1. ✅ 安装并验证了 LangChain 全家桶
# 2. ✅ 配置 DeepSeek API Key（`.env` 文件）
# 3. ✅ 第一次调用 `ChatDeepSeek`
# 4. ✅ 理解 SystemMessage / HumanMessage / AIMessage 等消息类型
# 5. ✅ 掌握 `invoke` / `stream` / `batch` 三种调用方式
# 6. ✅ 理解 temperature / max_tokens 参数
# 7. ✅ 了解 DeepSeek v4 思考模式与 `reasoning_content`
# 8. ✅ 切换推理模型 deepseek-v4-pro
#
# **下一章**我们将深入聊天模型的高级用法。
