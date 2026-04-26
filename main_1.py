import os
import sys
import uuid
import json
import hashlib
import ctypes
from dataclasses import dataclass

import redis
import psycopg
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

PROJECT_ROOT = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from tools.calculator import calculator
from tools.tavily_search import internet_search
from tools.translator import translate
from tools.weather import get_weather

#数据库连接
POSTGRES_URI = os.environ.get(
    "POSTGRES_URI",
    "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable",
)

REDIS_URL = os.environ.get(
    "REDIS_URL",
    "redis://localhost:6379/0",
)


#创建 Redis 客户端
redis_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=2,
)


SYSTEM_PROMPT = """
你是小智，一个带完整记忆管理能力的中文智能助手。

你具备四类能力：   #Agent 是否主动调用长期记忆工具，很大程度上取决于系统提示词
1. 短期记忆：记住当前 thread_id 下的多轮对话。
2. 摘要记忆：当对话变长时，自动压缩历史，避免上下文爆炸。
3. 长期记忆：记住用户跨会话的稳定信息，例如姓名、语言偏好、输出风格、职业、项目背景。
4. Redis 工具缓存：对于天气、计算、翻译、联网搜索等工具，优先使用 Redis 缓存，减少重复调用。

工作原则：
1. 优先使用中文回答。
2. 如果调用了工具，必须基于工具结果回答。
3. 当用户明确表达“记住...”或提供稳定个人信息时，可以调用长期记忆工具保存。
4. 当用户询问“你记得我吗”“我喜欢什么”“我叫什么”等问题时，可以先读取长期记忆。
5. 对于不稳定、一次性的细节，不要轻易写入长期记忆。
6. 如果工具结果来自 Redis 缓存，也可以正常使用，但要知道它可能不是实时结果。
7. 如果需要多个工具，尽量在同一轮一次性调用所有必要工具。
8. 一旦已经有足够的工具结果可以回答，就直接给出最终答案，不要继续调用工具
"""

#长期记忆的结构
@dataclass
#UserContext / ProfileMemory / NoteMemory，不是为了存算法，而是为了规定数据长什么样，本质是schema
#告诉程序：当前是谁在和 Agent 聊天
#context 必须有 user_id，而且必须是字符串
class UserContext:
    user_id: str

#是保存“用户画像”的结构，短字段画像
# 它规定：保存 profile 时参数必须是：
# 模型自动生成
# {
#     "key":"name",
#     "value":"张三"
# }
class ProfileMemory(BaseModel):
    key: str = Field(description="稳定记忆字段名，例如 name、language、reply_style、profession")
    value: str = Field(description="字段值，例如 张三、中文、简洁、后端工程师")

#保存“长期备注”的结构，
# 模型自动生成
class NoteMemory(BaseModel):
    note: str = Field(description="想要记住的一段用户信息或偏好")
    category: str = Field(
        default="general",
        description="记忆分类，例如 preference、identity、project、general",
    )


class WeatherInput(BaseModel):
    city: str = Field(description="城市名称，例如 北京、上海、杭州")


class CalculatorInput(BaseModel):
    expression: str = Field(description="需要计算的数学表达式，例如 1+2、sqrt(16)、3*5")


class SearchInput(BaseModel):
    query: str = Field(description="需要联网搜索的问题或关键词")


class TranslateInput(BaseModel):
    text: str = Field(description="需要翻译的文本")
    target_language: str = Field(default="中文", description="目标语言，例如 中文、英文、日文")


def make_cache_key(namespace: str, payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"agent_cache:{namespace}:{digest}"


def get_cache(key: str) -> str | None:
    try:
        return redis_client.get(key)
    except Exception:
        return None


def set_cache(key: str, value: str, ttl: int = 300) -> None:
    try:
        redis_client.set(key, value, ex=ttl)
    except Exception:
        pass


def invoke_tool_with_cache(tool_obj, namespace: str, payload: dict, ttl: int = 300) -> str:
    cache_key = make_cache_key(namespace, payload)

    cached = get_cache(cache_key)
    if cached:
        return f"[Redis缓存命中]\n{cached}"

    try:
        result = tool_obj.invoke(payload)
    except TypeError:
        if len(payload) == 1:
            result = tool_obj.invoke(next(iter(payload.values())))
        else:
            raise

    result_text = str(result)
    set_cache(cache_key, result_text, ttl=ttl)

    return result_text


@tool(args_schema=WeatherInput)
def cached_get_weather(city: str) -> str:
    """查询天气。优先读取 Redis 缓存，缓存不存在时再调用真实天气工具。缓存时间 5 分钟。"""
    return invoke_tool_with_cache(
        get_weather,
        namespace="weather",
        payload={"city": city},
        ttl=300,
    )


@tool(args_schema=CalculatorInput)
def cached_calculator(expression: str) -> str:
    """计算数学表达式。优先读取 Redis 缓存，缓存不存在时再调用真实计算器工具。缓存时间 1 小时。"""
    return invoke_tool_with_cache(
        calculator,
        namespace="calculator",
        payload={"expression": expression},
        ttl=3600,
    )


@tool(args_schema=SearchInput)
def cached_internet_search(query: str) -> str:
    """联网搜索信息。优先读取 Redis 缓存，缓存不存在时再调用真实联网搜索工具。缓存时间 10 分钟。"""
    return invoke_tool_with_cache(
        internet_search,
        namespace="internet_search",
        payload={"query": query},
        ttl=600,
    )


@tool(args_schema=TranslateInput)
def cached_translate(text: str, target_language: str = "中文") -> str:
    """翻译文本。优先读取 Redis 缓存，缓存不存在时再调用真实翻译工具。缓存时间 1 小时。"""
    return invoke_tool_with_cache(
        translate,
        namespace="translate",
        payload={
            "text": text,
            "target_language": target_language,
        },
        ttl=3600,
    )


@tool
def save_user_profile(memory: ProfileMemory, runtime: ToolRuntime[UserContext]) -> str:
    """保存用户稳定画像信息。适用于姓名、语言偏好、回复风格、职业等长期信息。"""
    assert runtime.store is not None
    namespace = ("users", runtime.context.user_id, "profile")
    existing = runtime.store.get(namespace, "profile")
    profile = dict(existing.value) if existing else {}
    profile[memory.key] = memory.value
    runtime.store.put(namespace, "profile", profile)
    return f"已保存用户画像：{memory.key} = {memory.value}"


@tool
def get_user_profile(runtime: ToolRuntime[UserContext]) -> str:
    """读取用户长期画像信息。"""
    assert runtime.store is not None
    namespace = ("users", runtime.context.user_id, "profile")
    item = runtime.store.get(namespace, "profile")
    if not item:
        return "当前没有保存用户画像。"
    return f"当前用户画像：{item.value}"


@tool
def save_user_note(memory: NoteMemory, runtime: ToolRuntime[UserContext]) -> str:
    """保存一条长期用户备注。适用于项目背景、偏好说明、重复性需求等。"""
    assert runtime.store is not None
    namespace = ("users", runtime.context.user_id, "notes")
    key = str(uuid.uuid4())
    runtime.store.put(
        namespace,
        key,
        {
            "category": memory.category,
            "note": memory.note,
        },
    )
    return f"已保存长期备注，分类={memory.category}"


@tool
def get_recent_user_notes(runtime: ToolRuntime[UserContext]) -> str:
    """读取最近保存的用户长期备注。"""
    assert runtime.store is not None
    namespace = ("users", runtime.context.user_id, "notes")
    items = runtime.store.search(namespace)
    if not items:
        return "当前没有保存长期备注。"

    recent = items[-5:]
    lines = []
    for idx, item in enumerate(recent, start=1):
        value = item.value
        lines.append(f"{idx}. [{value.get('category', 'general')}] {value.get('note', '')}")
    return "最近的长期备注：\n" + "\n".join(lines)

#模型创建函数
def create_chat_model(model_name: str = "qwen-plus", *, streaming: bool = True) -> ChatTongyi:
    return ChatTongyi(
        model=model_name,
        temperature=0.7,
        dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY"),
        streaming=streaming,
    )


class ToolDecision(BaseModel):
    use_tools: bool = Field(description="下一次模型调用是否需要保留工具能力")
    reason: str = Field(description="简短说明原因")


TOOL_ROUTER_PROMPT = """
  你是 Agent 的工具路由器。
  你的任务不是回答用户，而是判断“下一次模型调用是否需要保留工具能力”。

  当前可用工具类别：
  1. weather：天气查询
  2. calculator：数学计算
  3. internet_search：联网搜索实时或外部信息
  4. translate：翻译
  5. save_user_profile / get_user_profile：读写用户稳定画像
  6. save_user_note / get_recent_user_notes：读写用户长期备注

  判断规则：
  1. 如果不用工具也能直接回答，use_tools=false。
  2. 如果当前信息不足，必须依赖上述工具之一，use_tools=true。
  3. 如果已经拿到了足够的工具结果，可以直接组织最终答案，use_tools=false。
  4. 尽量让 Agent 在一次工具轮次中完成所有必要工具调用，避免多轮往返。

  只返回结构化结果，不要输出自然语言答案。
  """


def _recent_turn_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
    last_human_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            last_human_idx = i
            break

    if last_human_idx == -1:
        return messages[-8:]

    return messages[last_human_idx:]


class DynamicToolRoutingMiddleware(AgentMiddleware):
    def __init__(self, router_model: ChatTongyi):
        self.router = router_model.with_structured_output(ToolDecision)

    def wrap_model_call(self, request, handler):
        recent_messages = _recent_turn_messages(request.messages)

        decision = self.router.invoke(
            [SystemMessage(content=TOOL_ROUTER_PROMPT), *recent_messages]
        )

        if not decision.use_tools:
            request = request.override(
                tools=[],
                tool_choice=None,
            )

        return handler(request)
#Agent 创建函数
def create_assistant(checkpointer, store):
    chat_model = create_chat_model("qwen-plus", streaming=True)
    summary_model = create_chat_model("qwen-plus", streaming=False)
    router_model = create_chat_model("qwen-plus", streaming=False)

    return create_agent(
        model=chat_model,
        tools=[
            cached_get_weather,
            cached_calculator,
            cached_translate,
            cached_internet_search,
            save_user_profile,
            get_user_profile,
            save_user_note,
            get_recent_user_notes,
        ],
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            DynamicToolRoutingMiddleware(router_model),
            SummarizationMiddleware(
                model=summary_model,
                trigger=("tokens", 3000),
                keep=("messages", 12),
            ),
        ],
        checkpointer=checkpointer,
        store=store,
        context_schema=UserContext,
    )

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


def stream_response(agent, user_input: str, config: dict, context: UserContext) -> None:
    print("小智: ", end="", flush=True)
    has_output = False

    for chunk, metadata in agent.stream(
        {"messages": [{"role": "user", "content": user_input}]},
        config,
        context=context,
        stream_mode="messages",
        recursion_limit=10,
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


def check_redis_connection() -> None:
    try:
        redis_client.ping()
        print(f"Redis: 已连接，地址={REDIS_URL}")
    except Exception as exc:
        print(f"Redis: 未连接，工具缓存将自动失效。原因：{exc}")


def main():
    db_uri = POSTGRES_URI
    init_schema = os.environ.get("INIT_POSTGRES_SCHEMA", "false").lower() == "true"

    print("=" * 60)
    print("      小智 - Postgres 记忆 + Redis 工具缓存版")
    print("=" * 60)
    print(f"POSTGRES_URI: {db_uri}")
    print(f"REDIS_URL: {REDIS_URL}")
    print("说明：")
    print("1. 短期记忆使用 PostgresSaver")
    print("2. 长期记忆使用 PostgresStore")
    print("3. 工具调用结果使用 Redis 缓存")
    print("4. 首次运行可设置环境变量 INIT_POSTGRES_SCHEMA=true 初始化表结构")
    print("输入 'quit' 退出\n")

    check_redis_connection()

    user_id = input("用户 ID（回车默认 user_001）: ").strip() or "user_001"
    thread_id = input("会话 ID（回车默认 main）: ").strip() or "main"

    config = {"configurable": {"thread_id": thread_id}}
    context = UserContext(user_id=user_id)

    with (
        PostgresStore.from_conn_string(db_uri) as store,
        PostgresSaver.from_conn_string(db_uri) as checkpointer,
    ):
        if init_schema:
            store.setup()
            checkpointer.setup()

        agent = create_assistant(checkpointer, store)

        while True:
            user_input = input("你: ").strip()

            if user_input.lower() in ["quit", "退出", "exit"]:
                print("再见！")
                break

            if not user_input:
                continue

            try:
                stream_response(agent, user_input, config, context)
            except Exception as exc:
                print(f"\n出错了: {exc}\n")

def check_postgres_connection(db_uri: str) -> tuple[bool, str | None]:
    try:
        with psycopg.connect(db_uri, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return True, None
    except Exception as exc:
        raw_error = str(exc)
        lowered = raw_error.lower()

        if "password" in lowered or "authentication failed" in lowered:
            return False, "用户名或密码错误，请检查 .env 中的 POSTGRES_URI"

        if (
            "connection refused" in lowered
            or "could not connect" in lowered
            or "timeout expired" in lowered
            or "server closed the connection" in lowered
        ):
            return False, "无法连接到 Postgres，请确认数据库服务已启动且连接地址正确"

        return False, "无法连接 Postgres，请检查数据库配置或服务状态"


def setup_console_utf8() -> None:
    if os.name != "nt":
        return

    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleCP(65001)
        kernel32.SetConsoleOutputCP(65001)
    except Exception:
        pass

    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def check_redis_connection() -> tuple[bool, str | None]:
    try:
        redis_client.ping()
        return True, None
    except Exception as exc:
        return False, str(exc)


def print_startup_banner(postgres_ok: bool, redis_ok: bool) -> None:
    print("=" * 60)
    print("      小智 - Postgres 记忆 + Redis 工具缓存版")
    print("=" * 60)
    print(
        "状态: "
        f"Postgres {'已连接' if postgres_ok else '未连接'} | "
        f"Redis {'已连接' if redis_ok else '未连接'}"
    )
    print("输入 'quit' 退出\n")


def stream_response(agent, user_input: str, config: dict, context: UserContext) -> None:
    print("小智: ", end="", flush=True)
    has_output = False

    for chunk, metadata in agent.stream(
        {"messages": [{"role": "user", "content": user_input}]},
        config,
        context=context,
        stream_mode="messages",
        recursion_limit=10,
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
    db_uri = POSTGRES_URI
    init_schema = os.environ.get("INIT_POSTGRES_SCHEMA", "false").lower() == "true"

    postgres_ok, postgres_error = check_postgres_connection(db_uri)
    redis_ok, redis_error = check_redis_connection()

    print_startup_banner(postgres_ok, redis_ok)

    if not postgres_ok:
        print(f"Postgres 连接失败: {postgres_error}")
    if not redis_ok:
        print(f"Redis 连接失败，工具缓存将自动失效: {redis_error}")

    user_id = input("用户 ID（默认 user_001）: ").strip() or "user_001"
    thread_id = input("会话 ID（默认 main）: ").strip() or "main"

    config = {"configurable": {"thread_id": thread_id}}
    context = UserContext(user_id=user_id)

    with (
        PostgresStore.from_conn_string(db_uri) as store,
        PostgresSaver.from_conn_string(db_uri) as checkpointer,
    ):
        if init_schema:
            store.setup()
            checkpointer.setup()

        agent = create_assistant(checkpointer, store)

        while True:
            user_input = input("你: ").strip()

            if user_input.lower() in ["quit", "退出", "exit"]:
                print("小智: 再见\n")
                break

            if not user_input:
                continue

            try:
                stream_response(agent, user_input, config, context)
            except Exception as exc:
                print(f"\n出错了: {exc}\n")


if __name__ == "__main__":
    setup_console_utf8()
    main()
