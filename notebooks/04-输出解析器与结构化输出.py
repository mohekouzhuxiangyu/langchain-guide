# %% [markdown]
# # 第 4 章：输出解析器与结构化输出
#
# 官方文档参考：[LangChain 输出解析器](https://www.langchain.com.cn/docs/concepts/output_parsers/)。
#
# 本章目标：
# - 掌握最常用的 `StrOutputParser`
# - 掌握列表、JSON、Pydantic 等多种输出解析器
# - 学会 `with_structured_output` 一步获得结构化结果
# - 了解 DeepSeek v4 下结构化输出的注意事项（思考模式与 tool_choice）
#
# 为什么要结构化输出？因为"模型返回文本"无法直接用于程序逻辑——我们需要 JSON、对象、枚举等
# **程序可以直接消费**的数据结构。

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
# ## 4.1 StrOutputParser：字符串输出解析器
#
# 把 `AIMessage` 里的 `content` 提取成纯字符串，是最常用的解析器。

# %%
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage

parser = StrOutputParser()
print("解析 AIMessage ->", parser.invoke(AIMessage(content="你好，世界！")))

# 在链中使用
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([("user", "用一句话介绍{subject}")])
chain = prompt | llm | parser
result = chain.invoke({"subject": "LangChain"})
print("链的输出类型：", type(result).__name__)
print("输出内容：", result)

# %% [markdown]
# ## 4.2 CommaSeparatedListOutputParser：逗号分隔列表
#
# 让模型输出"逗号分隔"的内容，解析成 Python 列表。

# %%
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_core.prompts import PromptTemplate

list_parser = CommaSeparatedListOutputParser()

prompt = PromptTemplate.from_template(
    "列出{count}个{category}，用逗号分隔，不要编号。\n{format_instructions}",
    partial_variables={"format_instructions": list_parser.get_format_instructions()},
)
chain = prompt | llm | list_parser

items = chain.invoke({"count": "5", "category": "编程语言"})
print("解析结果：", items)
print("类型：", type(items).__name__, "| 数量：", len(items))

# %% [markdown]
# ## 4.3 JsonOutputParser：JSON 输出解析器
#
# 让模型输出 JSON，解析成 Python 字典。注意：模型输出里可能夹带 markdown 代码块
# （```json ... ```），`JsonOutputParser` 会自动处理。

# %%
from langchain_core.output_parsers import JsonOutputParser

json_parser = JsonOutputParser()

prompt = PromptTemplate.from_template(
    "请输出关于{subject}的 JSON 信息。\n{format_instructions}",
    partial_variables={"format_instructions": json_parser.get_format_instructions()},
)
chain = prompt | llm | json_parser

data = chain.invoke({"subject": "长城"})
print("解析结果：", data)
print("类型：", type(data).__name__)
print("访问字段：", data.get("name") or data)

# %% [markdown]
# ## 4.4 PydanticOutputParser：Pydantic 模型输出
#
# 最强大的方式：先用 `pydantic.BaseModel` 定义输出结构（字段名、类型、描述），
# 解析器会把模型输出直接转换成 Pydantic 对象，字段自动校验类型。

# %%
from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

# 定义输出结构
class Movie(BaseModel):
    title: str = Field(description="电影名称")
    director: str = Field(description="导演")
    year: int = Field(description="上映年份")
    rating: float = Field(description="豆瓣评分，保留一位小数")

pydantic_parser = PydanticOutputParser(pydantic_object=Movie)

prompt = PromptTemplate.from_template(
    "介绍一部你推荐的{genre}电影。\n{format_instructions}",
    partial_variables={"format_instructions": pydantic_parser.get_format_instructions()},
)
chain = prompt | llm | pydantic_parser

movie = chain.invoke({"genre": "科幻"})
print("解析结果：", movie)
print("类型：", type(movie).__name__)
print("直接访问属性：", movie.title, "|", movie.director, "|", movie.year, "|", movie.rating)

# %% [markdown]
# ## 4.5 with_structured_output：最简洁的结构化输出
#
# `model.with_structured_output(schema)` 是官方推荐的一步式方法：
# 内部自动选择合适的机制（函数调用/JSON 模式）把输出构造成指定结构。
# 支持三种 schema：Pydantic 类、TypedDict、JSON Schema 字典。
#
# > **DeepSeek v4 注意**：默认思考模式不支持强制 `tool_choice`，因此使用
# > `with_structured_output` 时需要关闭思考模式（`extra_body={"thinking": {"type": "disabled"}}`）。

# %%
# 方式 A：Pydantic 类
class Recipe(BaseModel):
    name: str = Field(description="菜名")
    ingredients: list[str] = Field(description="主要食材列表")
    steps: list[str] = Field(description="烹饪步骤列表")
    difficulty: str = Field(description="难度：简单/中等/困难")

llm_struct = ChatDeepSeek(
    model=DEEPSEEK_MODEL, temperature=0,
    extra_body={"thinking": {"type": "disabled"}},   # 关闭思考模式
)
structured_llm = llm_struct.with_structured_output(Recipe)

recipe = structured_llm.invoke("推荐一道家常菜并给出做法")
print("菜名：", recipe.name)
print("食材：", recipe.ingredients)
print("难度：", recipe.difficulty)
print("步骤：", recipe.steps)

# %%
# 方式 B：TypedDict（不需要 Pydantic）
from typing import TypedDict

class City(TypedDict):
    name: str
    population: int
    famous_landmark: str

city_llm = llm_struct.with_structured_output(City)
city = city_llm.invoke("介绍中国的一座一线城市")
print("结果：", city)
print("类型：", type(city).__name__)

# %% [markdown]
# ## 4.6 结构化输出实战：简历信息抽取
#
# 结合"第 3 章模板 + 第 4 章解析器"，实现一个真实的小工具：
# 从一段自由文本中抽取简历关键信息。

# %%
class Resume(BaseModel):
    name: str = Field(description="姓名")
    age: Optional[int] = Field(default=None, description="年龄，若未提及则为 null")
    skills: list[str] = Field(description="掌握的技能列表")
    years_of_experience: Optional[float] = Field(default=None, description="工作年限，若未提及则为 null")
    email: Optional[str] = Field(default=None, description="邮箱地址")

resume_llm = llm_struct.with_structured_output(Resume)

resume_text = """我叫王晓明，今年28岁，是一名后端工程师。
我精通 Python、Go 和 Kubernetes，有 4.5 年工作经验。
我的邮箱是 wangxm@example.com，希望找到一份远程工作。"""

resume = resume_llm.invoke(resume_text)
print("姓名：", resume.name)
print("年龄：", resume.age)
print("技能：", resume.skills)
print("工作年限：", resume.years_of_experience)
print("邮箱：", resume.email)

# %% [markdown]
# ## 4.7 小结
#
# 本章掌握了：
# 1. ✅ `StrOutputParser`：提取字符串
# 2. ✅ `CommaSeparatedListOutputParser`：逗号列表
# 3. ✅ `JsonOutputParser`：JSON -> 字典
# 4. ✅ `PydanticOutputParser`：自定义结构 + 类型校验
# 5. ✅ `with_structured_output`：一步结构化（Pydantic / TypedDict）
# 6. ✅ DeepSeek v4 注意事项：结构化输出需关闭思考模式
#
# **下一章**将学习链（Chains）与 LCEL，把提示词、模型、解析器组合成更复杂的应用。
