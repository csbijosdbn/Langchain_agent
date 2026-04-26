import os
import sys
import uuid
import json
import hashlib
from dataclasses import dataclass

import redis
from aiohttp import payload
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_community.chat_models import ChatTongyi
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore


PROJECT_ROOT = r"G:\langchain__learn\project1"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools.calculator import calculator
from tools.tavily_search import internet_search
from tools.translator import translate
from tools.weather import get_weather


load_dotenv()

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
"""

#长期记忆的结构
@dataclass
#告诉程序：当前是谁在和 Agent 聊天
class UserContext:
    user_id: str

#是保存“用户画像”的结构，短字段画像
class ProfileMemory(BaseModel):
    key: str = Field(description="稳定记忆字段名，例如 name、language、reply_style、profession")
    value: str = Field(description="字段值，例如 张三、中文、简洁、后端工程师")

#保存“长期备注”的结构，长文本备注
class NoteMemory(BaseModel):
    note: str = Field(description="想要记住的一段用户信息或偏好")
    category: str = Field(
        default="general",
        description="记忆分类，例如 preference、identity、project、general",
    )


class WeatherInput(BaseModel):
    #意思是模型调用天气工具时，应该传：{"city": "北京"}，这样可以减少模型乱传参数导致的错误
    city: str = Field(description="城市名称，例如 北京、上海、杭州")


class CalculatorInput(BaseModel):
    expression: str = Field(description="需要计算的数学表达式，例如 1+2、sqrt(16)、3*5")


class SearchInput(BaseModel):
    query: str = Field(description="需要联网搜索的问题或关键词")


class TranslateInput(BaseModel):
    text: str = Field(description="需要翻译的文本")
    target_language: str = Field(default="中文", description="目标语言，例如 中文、英文、日文")

#Redis 存数据必须是：key -> value
# Redis 工具缓存系统的核心三件套：
# 1. 生成唯一缓存键（key）
# 2. 从 Redis 读取缓存
# 3. 把结果写入 Redis，并设置过期时间
# 用户请求：北京天气
# ↓
# make_cache_key()：生成唯一key
# ↓
# get_cache()：去 Redis 查有没有这个 key
# ↓
# 有：直接返回缓存：  没有：调用真实工具
# ↓
# set_cache()：把结果存进去

#payload是“用户问题内容”，一次工具调用的数据包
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

#Redis 缓存的核心函数:
# 1. 根据工具名和参数生成 cache_key
# 2. 先去 Redis 查有没有缓存
# 3. 如果有，直接返回缓存结果
# 4. 如果没有，真正调用工具
# 5. 把工具结果写入 Redis
# 6. 返回工具结果

#所有工具共用的缓存执行引擎
#tool_obj决定哪个工具执行这次任务
#namespace：决定缓存属于哪一类，eg:namespace = "weather",不同工具输入可能一样，但意义不同,agent_cache:weather:xxxx
#payload：这次工具调用的输入数据包，生成key，调用tool
def invoke_tool_with_cache(tool_obj, namespace: str, payload: dict, ttl: int = 300) -> str:
   #第1步：生成缓存 key   生成agent_cache:weather:xxxxxx
    cache_key = make_cache_key(namespace, payload)
   #第2步：查 Redis
    cached = get_cache(cache_key)
    #如果命中
    if cached:
        return f"[Redis缓存命中]\n{cached}"
#如果没有：
    try:
        result = tool_obj.invoke(payload)
    except TypeError:
        if len(payload) == 1:#是否只有一个参数
            #这里才真正调用天气工具
            result = tool_obj.invoke(next(iter(payload.values())))
        else:
            raise

    result_text = str(result)
    set_cache(cache_key, result_text, ttl=ttl)

    return result_text

#带缓存的工具
# 用户问天气
# ↓
# Agent 调用 cached_get_weather
# ↓
# 先查 Redis
# ↓
# Redis 没有，再调用 get_weather
# ↓
# 结果写入 Redis
@tool(args_schema=WeatherInput)
def cached_get_weather(city: str) -> str:
    """查询天气。优先读取 Redis 缓存，缓存不存在时再调用真实天气工具。缓存时间 5 分钟。"""
    return invoke_tool_with_cache(
        get_weather,
        namespace="weather",
        payload={"city": city},
        ttl=300,#缓存清楚时间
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

#前边的是外部能力工具（查天气、算数学）
#接下来是 Agent 的长期记忆系统（Long-Term Memory Layer）

@tool  #当用户说：我叫张三，模型就会自动调用这个函数。
# memory: ProfileMemory 是什么：memory.key = "name"    memory.value = "张三"
#当 Agent 调用这个 tool 时，LangGraph 会自动塞进一个运行时对象：runtime
#runtime 是 Agent 当前运行时上下文，长期记忆，当前 checkpoint 系统
#可以理解成：当前会话运行环境

#为什么 profile 和 notes 必须分开（非常关键）
# Profile：用户画像   结构稳定：   姓名 语言 职业， 适合覆盖
#Notes：用户经历   内容扩展   项目背景  临时偏好 近期任务 适合追加。
#识别到runtime，系统自动注入了记忆

#长期记忆其实分成两层：第一层：Profile（画像型记忆）：覆盖，第二层：Note（备注型记忆），追加

#runtime：LangGraph 自动注入，用于让工具访问系统，tool在执行时系统会自动构造：runtime = ToolRuntime(...)，里面塞：当前用户，当前数据库，当前 checkpoint


def save_user_profile(memory: ProfileMemory, runtime: ToolRuntime[UserContext]) -> str:
    """保存用户稳定画像信息。适用于姓名、语言偏好、回复风格、职业等长期信息。"""
    #在执行前确认：当前运行环境里确实挂载了长期记忆数据库
    assert runtime.store is not None

    #构造数据库路径，构造数据库路径  eg:("users", "user_001", "profile")
    namespace = ("users", runtime.context.user_id, "profile")   #多用户隔离天然成立
    #先去数据库看看：有没有旧画像。
    existing = runtime.store.get(namespace, "profile")
    #{"name":"张三"},如果没有就新建空字典
    profile = dict(existing.value) if existing else {}

    #这一句完成更新，覆盖
    profile[memory.key] = memory.value

    #写回数据库
    runtime.store.put(namespace, "profile", profile)
    return f"已保存用户画像：{memory.key} = {memory.value}"

#get_user_profile 是“读取身份卡”，它不新增数据只是查询。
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
#读取记忆，save_user_note是另一种记忆
def save_user_note(memory: NoteMemory, runtime: ToolRuntime[UserContext]) -> str:
    """保存一条长期用户备注。适用于项目背景、偏好说明、重复性需求等。"""
    assert runtime.store is not None
    namespace = ("users", runtime.context.user_id, "notes")
    #notes 要允许无限增加，否则会覆盖
    key = str(uuid.uuid4())
    runtime.store.put(
        namespace,
        key,
        {
            "category": memory.category, #preference，project  ，identity分类方便以后搜索
            "note": memory.note,    #note是具体的内容
        },
    )
    return f"已保存长期备注，分类={memory.category}"


#它每次生成一个新 key，每次保存都是新增一条，不会覆盖
@tool
#取出note，
def get_recent_user_notes(runtime: ToolRuntime[UserContext]) -> str:
    """读取最近保存的用户长期备注。"""
    assert runtime.store is not None
    namespace = ("users", runtime.context.user_id, "notes")
    items = runtime.store.search(namespace)
    if not items:
        return "当前没有保存长期备注。"

#只取最近5条，否则上下文爆炸
    recent = items[-5:]
    lines = []
    for idx, item in enumerate(recent, start=1):
        value = item.value
        lines.append(f"{idx}. [{value.get('category', 'general')}] {value.get('note', '')}")
    return "最近的长期备注：\n" + "\n".join(lines)

#模型创建
def create_chat_model(model_name: str = "qwen-plus") -> ChatTongyi:
    return ChatTongyi(
        model=model_name,
        temperature=0.7,
        dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY"),
        stream=True,
    )



#agent创建
def create_assistant(checkpointer, store):
    chat_model = create_chat_model("qwen-plus")#负责聊天
    summary_model = create_chat_model("qwen-plus")#负责摘要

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
            SummarizationMiddleware(
                model=summary_model,
# 当对话 tokens 到 3000 左右时，自动总结历史
# 保留最近12条消息免上下文无限变长
                trigger=("tokens", 3000),
                keep=("messages", 12),
            )
        ],
        checkpointer=checkpointer,   #对应PostgresSaver，保存短期对话，例如thread_id = main，那么这个 thread 下的对话会保存在 Postgres 的 checkpoint 表里
        store=store,                 #对应PostgresStore，作用是给工具提供长期存储能力
        context_schema=UserContext,#告诉 Agent：runtime.context 里有 user_id
    )

#把模型流式返回的 chunk 统一提取成纯文本字符串，服务下边的stream_response函数，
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
        if metadata.get("langgraph_node") != "model":#表示只打印模型节点输出，不打印工具节点中间信息
            continue

        text = _extract_text(chunk)
        if text:
            print(text, end="", flush=True)
            has_output = True

    if not has_output:
        print("暂未获取到回复", end="", flush=True)

    print("\n")


#Redis 连接检测
def check_redis_connection() -> None:
    try:
        #这个函数启动时执行：
        redis_client.ping()
        print(f"Redis: 已连接，地址={REDIS_URL}")
    except Exception as exc:
        print(f"Redis: 未连接，工具缓存将自动失效。原因：{exc}")

# 1. 读取 POSTGRES_URI
# 2. 读取 INIT_POSTGRES_SCHEMA
# 3. 打印启动信息
# 4. 检查 Redis 是否连接
# 5. 输入 user_id
# 6. 输入 thread_id
# 7. 创建 UserContext
# 8. 连接 PostgresStore 和 PostgresSaver
# 9. 必要时初始化数据库表
# 10. 创建 Agent
# 11. 进入 while True 聊天循环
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
#检查 Redis 是否连接
    check_redis_connection()
#输入用户id
    user_id = input("用户 ID（回车默认 user_001）: ").strip() or "user_001"
    thread_id = input("会话 ID（回车默认 main）: ").strip() or "main"

    config = {"configurable": {"thread_id": thread_id}}
    context = UserContext(user_id=user_id)
#创建长期存储和短期存储
    with (
        PostgresStore.from_conn_string(db_uri) as store,
        PostgresSaver.from_conn_string(db_uri) as checkpointer,
    ):
        if init_schema:
            store.setup()
            checkpointer.setup()
#创立agent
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

if __name__ == "__main__":
    main()
# 第一层：thread_id 短期记忆
# 由 PostgresSaver 管理
# 保存在 checkpoints 等表里
#
# 第二层：摘要记忆
# 由 SummarizationMiddleware 管理
# 当上下文过长时自动压缩
#
# 第三层：user_id 长期记忆
# 由 PostgresStore 管理
# 保存在 store 表里

# 再加一层，redis不是记忆，
# Redis：只是工具结果缓存，减少调用次数
