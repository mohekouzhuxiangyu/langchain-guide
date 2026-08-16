#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LangServe 部署示例：把第 1~5 章构建的翻译助手链部署为 REST API。

运行方式：
    pip install "langserve[all]"
    python serve.py

然后访问：
    http://localhost:8000/chain/playground/    # 可视化调试界面（游乐场）
    http://localhost:8000/docs                 # Swagger 文档
    http://localhost:8000/chain/invoke         # 调用接口（POST）

参考官方教程：https://www.langchain.com.cn/docs/tutorials/llm_chain/
"""
from dotenv import load_dotenv
load_dotenv()  # 读取项目根目录 .env

from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_deepseek import ChatDeepSeek
from langserve import add_routes

# 1) 提示词模板：翻译助手
system_template = "Translate the following into {language}:"
prompt_template = ChatPromptTemplate.from_messages([
    ("system", system_template),
    ("user", "{text}"),
])

# 2) 模型：DeepSeek（从环境变量读取 API Key）
model = ChatDeepSeek(model="deepseek-v4-flash", temperature=0.3)

# 3) 输出解析器
parser = StrOutputParser()

# 4) 链：模板 -> 模型 -> 解析器
chain = prompt_template | model | parser

# 5) FastAPI 应用
app = FastAPI(
    title="LangChain Server（DeepSeek 示例）",
    version="1.0",
    description="使用 LCEL 构建的翻译助手 API 服务",
)

# 6) 注册链路由
add_routes(app, chain, path="/chain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)
