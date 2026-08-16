# %% [markdown]
# # 第 12 章：实战——文本分类与信息抽取
#
# 官方文档参考：[文本分类教程](https://www.langchain.com.cn/docs/tutorials/classification/) 与
# [信息抽取教程](https://www.langchain.com.cn/docs/tutorials/extraction/)。
#
# 本章目标：
# - 用结构化输出实现文本分类（标签分类 + 情感分析）
# - 掌握信息抽取的两种方式：Pydantic 定义 + 标签式抽取
# - 学会处理抽取任务中的歧义与引用（mention resolution）
# - 实战：从对话中抽取结构化数据
#
# 这两个任务是 RAG 之外最常用的 LLM 应用，官方教程将其作为独立教程，我们合并为一章。

# %%
from dotenv import load_dotenv
import os
load_dotenv("../.env")
load_dotenv(".env")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")

from langchain_deepseek import ChatDeepSeek
# 结构化输出需要关闭思考模式
llm = ChatDeepSeek(model=DEEPSEEK_MODEL, temperature=0,
                   extra_body={"thinking": {"type": "disabled"}},
                   api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
print("✅ 模型就绪")

# %% [markdown]
# ## 12.1 文本分类：标签分类
#
# 官方分类教程用"带标签示例的 Few-shot"方式。我们先用最直接的方式：
# 定义标签枚举，让模型输出结构化标签。枚举 + `with_structured_output` 会自动校验合法性。

# %%
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field

# 定义分类标签
class Category(str, Enum):
    TECH = "科技"
    SPORTS = "体育"
    FINANCE = "财经"
    ENTERTAINMENT = "娱乐"
    OTHER = "其他"

class ClassifiedText(BaseModel):
    category: Category = Field(description="文本所属分类")
    confidence: float = Field(description="置信度，0~1 之间")
    keywords: list[str] = Field(description="提取的关键词")

classifier = llm.with_structured_output(ClassifiedText)

texts = [
    "英伟达发布新一代 GPU 芯片，算力提升三倍",
    "国足在亚洲杯预选赛中 2:0 战胜对手",
    "央行宣布下调存款准备金率 0.5 个百分点",
    "这部新上映的电影口碑爆棚，票房破亿",
]
for t in texts:
    r = classifier.invoke(t)
    print(f"文本：{t[:20]}...")
    print(f"  -> 分类：{r.category} | 置信度：{r.confidence} | 关键词：{r.keywords}")

# %% [markdown]
# ## 12.2 文本分类：情感分析（Few-shot 方式）
#
# 官方分类教程推荐 Few-shot 方式：给出几个"输入->输出"示例，模型模仿输出格式。
# 这里结合结构化输出来做情感分析。

# %%
class Sentiment(BaseModel):
    sentiment: str = Field(description="情感倾向：正面/负面/中性")
    score: float = Field(description="情感强度，-1（极负面）到 1（极正面）")
    reason: str = Field(description="判断依据，一句话说明")

sentiment_llm = llm.with_structured_output(Sentiment)

reviews = [
    "这家餐厅的菜太好吃了，服务也特别周到，五星好评！",
    "等了一个小时才上菜，而且味道一般，不会再来了。",
    "价格还算公道，就是位置有点偏。",
]
for rv in reviews:
    r = sentiment_llm.invoke(rv)
    print(f"评论：{rv}")
    print(f"  -> {r.sentiment} (score={r.score}) 依据：{r.reason}")

# %% [markdown]
# ## 12.3 信息抽取：从简历中抽取结构化数据
#
# 信息抽取（Extraction）的目标：从非结构化文本中提取结构化信息。
# 关键设计：
# - 用 Pydantic 模型描述目标结构
# - 字段描述（Field description）越具体，抽取越准
# - 允许缺失字段用 `Optional` + 默认 None

# %%
class PersonalInfo(BaseModel):
    name: str = Field(description="人物的姓名")
    company: Optional[str] = Field(default=None, description="当前任职公司，若未提及则为 null")
    role: Optional[str] = Field(default=None, description="职位，若未提及则为 null")
    years_experience: Optional[float] = Field(default=None, description="工作年限，若未提及则为 null")
    location: Optional[str] = Field(default=None, description="所在城市，若未提及则为 null")

extractor = llm.with_structured_output(PersonalInfo)

bio = "大家好，我是张伟，在阿里巴巴担任高级算法工程师已经 5 年了，目前base在杭州。"
result = extractor.invoke(bio)
print("抽取结果：", result)

# %% [markdown]
# ## 12.4 信息抽取进阶：引用消解（Mention Resolution）
#
# 现实文本中大量使用指代（"他"、"该公司"、"此前提到的项目"）。
# 官方抽取教程强调：抽取前需要把**指代替换成实体**，否则抽出来的数据是断的。
# 处理方式：抽取时带上上下文，让模型理解指代。

# %%
class MeetingNote(BaseModel):
    company: Optional[str] = Field(default=None, description="会议中提到的公司名")
    project: Optional[str] = Field(default=None, description="项目名称")
    deadline: Optional[str] = Field(default=None, description="截止日期")
    owner: Optional[str] = Field(default=None, description="负责人姓名")

meeting_llm = llm.with_structured_output(MeetingNote)

# 含指代的文本
conversation = """张总：李强，上个月和腾讯合作的「星辰」项目进展怎么样？
李强：进展顺利，预计下周五前完成第一阶段的交付。
张总：好的，那就按这个时间节点推进。"""

r = meeting_llm.invoke(conversation)
print("抽取结果：", r)
print()
print("注意：模型把「腾讯」「星辰」「下周五」「李强」正确关联到了字段上。")

# %% [markdown]
# ## 12.5 批量抽取：从多段文本中抽取
#
# 现实场景往往需要批量处理（如从 100 份合同里抽关键条款）。
# 用 `batch` 并行调用，或用循环逐个处理。

# %%
class ContractItem(BaseModel):
    party_a: Optional[str] = Field(default=None, description="甲方名称")
    party_b: Optional[str] = Field(default=None, description="乙方名称")
    amount: Optional[float] = Field(default=None, description="合同金额（元）")
    duration: Optional[str] = Field(default=None, description="合同期限")

contract_llm = llm.with_structured_output(ContractItem)

contracts = [
    "甲方北京云图科技有限公司与乙方上海智算中心签署协议，项目金额 500000 元，期限一年。",
    "本协议由杭州西湖软件有限公司与深圳南山数据有限公司签订，总价 1200000 元，有效期至 2026 年底。",
]
results = contract_llm.batch(contracts)
for i, r in enumerate(results, 1):
    print(f"合同{i}: 甲方={r.party_a} | 乙方={r.party_b} | 金额={r.amount} | 期限={r.duration}")

# %% [markdown]
# ## 12.6 分类 + 抽取联合实战：客服工单自动处理
#
# 综合应用：把客户消息自动分类，并抽取关键信息，模拟"智能工单系统"。

# %%
class TicketCategory(str, Enum):
    BILLING = "账单问题"
    TECHNICAL = "技术问题"
    AFTER_SALES = "售后问题"
    OTHER = "其他咨询"

class Ticket(BaseModel):
    category: TicketCategory = Field(description="工单分类")
    priority: str = Field(description="优先级：高/中/低")
    user_id: Optional[str] = Field(default=None, description="客户编号")
    issue_summary: str = Field(description="问题摘要，一句话")

ticket_llm = llm.with_structured_output(Ticket)

messages = [
    "我的账号 2024-08-01 扣了两次会员费，请帮我退款，客户编号是 C10086",
    "App 一打开就闪退，已经重装三次了还是不行",
    "耳机用了两周右耳没声音了，怎么申请换新？",
]
for msg in messages:
    t = ticket_llm.invoke(msg)
    print(f"客户消息：{msg}")
    print(f"  -> [{t.category} | {t.priority}] {t.issue_summary} (用户:{t.user_id})")

# %% [markdown]
# ## 12.7 小结
#
# 本章掌握了：
# 1. ✅ 标签分类：Enum 枚举 + with_structured_output
# 2. ✅ 情感分析：结构化分数输出
# 3. ✅ 信息抽取：Pydantic 定义 + Optional 字段
# 4. ✅ 引用消解：带上下文抽取
# 5. ✅ 批量抽取：batch 并行
# 6. ✅ 综合实战：智能工单分类与抽取
#
# **下一章**将学习文本摘要与 SQL 问答两个官方实战教程。
