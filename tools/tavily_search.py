# tools/tavily_search.py
from langchain_core.tools import tool
from tavily import TavilyClient
from typing import Literal, Optional
from dotenv import load_dotenv
import os
import sys

# 加载环境变量（确保 .env 中有 TAVILY_API_KEY）
PROJECT_ROOT = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# 初始化 Tavily 客户端
def _get_tavily_client() -> TavilyClient:
    return TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False
) -> str:
    """
    使用 Tavily 进行互联网搜索（支持通用/新闻/财经分类）

    Args:
        query: 搜索关键词（必填）
        max_results: 返回结果数量，默认5条
        topic: 搜索主题分类，可选 "general"(通用)、"news"(新闻)、"finance"(财经)
        include_raw_content: 是否包含原始网页内容，默认False（仅返回摘要）
    """
    try:
        # 调用 Tavily 搜索 API
        tavily_client = _get_tavily_client()
        search_results = tavily_client.search(
            query=query,
            max_results=max_results,
            topic=topic,
            include_raw_content=include_raw_content
        )

        # 格式化搜索结果
        formatted_results = []
        for idx, result in enumerate(search_results["results"], 1):
            formatted_results.append(
                f"\n【结果{idx}】\n标题：{result['title']}\n链接：{result['url']}\n摘要：{result['content']}"
            )

        if formatted_results:
            return f"✅ 搜索到关于「{query}」的结果：{''.join(formatted_results)}"
        else:
            return f"❌ 未找到关于「{query}」的相关信息"

    except Exception as e:
        return f"⚠️ 搜索出错：{str(e)}"
