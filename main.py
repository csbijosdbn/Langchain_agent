import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.chat_models import ChatTongyi
from langgraph.checkpoint.memory import InMemorySaver

from tools.weather import get_weather
from tools.calculator import calculator
from tools.translator import translate
from tools.tavily_search import internet_search

load_dotenv()

SYSTEM_PROMPT = """
你是小智，一个全能智能助手。

你可以帮助用户：
1. 查询天气
2. 数学计算
3. 文本翻译
4. 联网搜索最新信息

工作原则：
1. 先理解用户意图，再决定是否调用工具
2. 如果调用了工具，必须基于工具结果回答
3. 优先使用中文回答
4. 回答清晰、简洁、准确
"""


def create_assistant():
    llm = ChatTongyi(
        model="qwen-plus",
        temperature=0.7,
        dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY"),
        stream=True,
    )

    # 官方推荐的短期记忆：checkpointer + thread_id
    checkpointer = InMemorySaver()

    agent = create_agent(
        model=llm,
        tools=[get_weather, calculator, translate, internet_search],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
    return agent


def _extract_text(chunk) -> str:
    content = getattr(chunk, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif hasattr(item, "text") and item.text:
                parts.append(item.text)
        return "".join(parts)

    return ""


def stream_response(agent, user_input: str, config: dict) -> None:
    print("小智: ", end="", flush=True)
    has_output = False

    for chunk, metadata in agent.stream(
        {"messages": [{"role": "user", "content": user_input}]},
        config,
        stream_mode="messages",
    ):
        if metadata.get("langgraph_node") != "model":
            continue

        text = _extract_text(chunk)
        if text:
            print(text, end="", flush=True)
            has_output = True

    if not has_output:
        print("暂未获取到回复", end="", flush=True)

    print("\n")


def main():
    agent = create_assistant()

    print("=" * 50)
    print("      小智 - 带记忆管理的智能助手")
    print("=" * 50)
    print("输入 'quit' 退出\n")

    session_id = input("会话 ID（直接回车默认 main）: ").strip() or "main"

    # 同一个 thread_id 会自动继承历史消息
    config = {"configurable": {"thread_id": session_id}}

    while True:
        user_input = input("你: ").strip()

        if user_input.lower() in ["quit", "退出", "exit"]:
            print("再见！")
            break

        if not user_input:
            continue

        try:
            stream_response(agent, user_input, config)
        except Exception as e:
            print(f"\n出错了: {str(e)}\n")


if __name__ == "__main__":
    main()
