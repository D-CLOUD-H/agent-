from dotenv import load_dotenv
import os
import json
import asyncio
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, SystemMessage
from tools import (
    get_current_weather,
    search_knowledge_base,
    get_last_rag_context,
    reset_tool_call_guards,
    set_rag_step_queue,
    calculator,
    get_current_datetime,
    code_interpreter,
    file_read,
    reset_tool_call_log,
    get_tool_call_log,
    set_tool_call_queue,
)
from datetime import datetime
from cache import cache
from database import SessionLocal
from models import User, ChatSession, ChatMessage

# LangSmith 追踪集成
try:
    from langsmith import traceable as _langsmith_traceable
except ImportError:
    _langsmith_traceable = None

load_dotenv()

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")

class ConversationStorage:
    """对话存储（PostgreSQL + Redis）。"""

    @staticmethod
    def _messages_cache_key(user_id: str, session_id: str) -> str:
        return f"chat_messages:{user_id}:{session_id}"

    @staticmethod
    def _sessions_cache_key(user_id: str) -> str:
        return f"chat_sessions:{user_id}"

    @staticmethod
    def _to_langchain_messages(records: list[dict]) -> list:
        messages = []
        for msg_data in records:
            msg_type = msg_data.get("type")
            content = msg_data.get("content", "")
            if msg_type == "human":
                messages.append(HumanMessage(content=content))
            elif msg_type == "ai":
                messages.append(AIMessage(content=content))
            elif msg_type == "system":
                messages.append(SystemMessage(content=content))
        return messages

    def save(self, user_id: str, session_id: str, messages: list, metadata: dict = None, extra_message_data: list = None):
        """保存对话"""
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return

            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                session = ChatSession(user_id=user.id, session_id=session_id, metadata_json=metadata or {})
                db.add(session)
                db.flush()
            else:
                session.metadata_json = metadata or {}

            db.query(ChatMessage).filter(ChatMessage.session_ref_id == session.id).delete(synchronize_session=False)

            serialized = []
            now = datetime.utcnow()
            for idx, msg in enumerate(messages):
                rag_trace = None
                if extra_message_data and idx < len(extra_message_data):
                    extra = extra_message_data[idx] or {}
                    rag_trace = extra.get("rag_trace")

                db.add(
                    ChatMessage(
                        session_ref_id=session.id,
                        message_type=msg.type,
                        content=str(msg.content),
                        timestamp=now,
                        rag_trace=rag_trace,
                    )
                )
                serialized.append(
                    {
                        "type": msg.type,
                        "content": str(msg.content),
                        "timestamp": now.isoformat(),
                        "rag_trace": rag_trace,
                    }
                )

            session.updated_at = now
            db.commit()

            cache.set_json(self._messages_cache_key(user_id, session_id), serialized)
            cache.delete(self._sessions_cache_key(user_id))
        finally:
            db.close()

    def load(self, user_id: str, session_id: str) -> list:
        """加载对话"""
        cached = cache.get_json(self._messages_cache_key(user_id, session_id))
        if cached is not None:
            return self._to_langchain_messages(cached)

        records = self.get_session_messages(user_id, session_id)
        cache.set_json(self._messages_cache_key(user_id, session_id), records)
        return self._to_langchain_messages(records)

    def list_sessions(self, user_id: str) -> list:
        """列出用户的所有会话"""
        return [item["session_id"] for item in self.list_session_infos(user_id)]

    def list_session_infos(self, user_id: str) -> list[dict]:
        cached = cache.get_json(self._sessions_cache_key(user_id))
        if cached is not None:
            return cached

        db = SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return []

            sessions = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id)
                #按照更新时间递减排序
                .order_by(ChatSession.updated_at.desc())
                .all()
            )
            result = []
            for s in sessions:
                count = db.query(ChatMessage).filter(ChatMessage.session_ref_id == s.id).count()
                result.append(
                    {
                        "session_id": s.session_id,
                        "updated_at": s.updated_at.isoformat(),
                        "message_count": count,
                    }
                )
            cache.set_json(self._sessions_cache_key(user_id), result)
            return result
        finally:
            db.close()

    def get_session_messages(self, user_id: str, session_id: str) -> list[dict]:
        cached = cache.get_json(self._messages_cache_key(user_id, session_id))
        if cached is not None:
            return cached

        db = SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return []
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return []

            rows = (
                db.query(ChatMessage)
                .filter(ChatMessage.session_ref_id == session.id)
                .order_by(ChatMessage.id.asc())
                .all()
            )
            result = [
                {
                    "type": row.message_type,
                    "content": row.content,
                    "timestamp": row.timestamp.isoformat(),
                    "rag_trace": row.rag_trace,
                }
                for row in rows
            ]
            cache.set_json(self._messages_cache_key(user_id, session_id), result)
            return result
        finally:
            db.close()

    def delete_session(self, user_id: str, session_id: str) -> bool:
        """删除指定用户的会话，返回是否删除成功"""
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.username == user_id).first()
            if not user:
                return False
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return False

            db.delete(session)
            db.commit()
            cache.delete(self._messages_cache_key(user_id, session_id))
            cache.delete(self._sessions_cache_key(user_id))
            return True
        finally:
            db.close()



def create_agent_instance():
    model = init_chat_model(
        model=MODEL,
        model_provider="openai",
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0.3,
        stream_usage=True,
    )

    agent = create_agent(
        model=model,
        tools=[
            search_knowledge_base,
            calculator,
            get_current_datetime,
            code_interpreter,
            file_read,
            get_current_weather,
        ],
        system_prompt=(
            "你是一个聪明的助手，善于使用工具解决问题。\n\n"
            "可用工具列表及使用策略：\n"
            "1. search_knowledge_base：文档/知识类问题必用。用于检索知识库中的文档内容，"
            "支持混合检索（稠密向量 + 稀疏向量），能找到相关法律条款、合同规定等。\n"
            "2. calculator：数学计算问题使用。包括加减乘除、百分比换算、违约金计算等，"
            "支持 sum、range、sqrt、sin、cos、log 等常见数学函数。\n"
            "3. get_current_datetime：时间日期问题使用。获取当前日期、时间、星期等信息。\n"
            "4. code_interpreter：数据分析、统计计算使用。可执行 Python 代码进行数据处理、"
            "统计分析、复杂建模等。\n"
            "5. file_read：读取文本文件使用。用于读取项目 data 目录下的配置文件、日志或数据文件。\n"
            "6. get_current_weather：天气查询使用。获取指定城市的实时天气或天气预报。\n\n"
            "工具使用规则：\n"
            "- 每轮对话（每个用户问题）中，每个工具最多调用一次，总共最多调用2个不同的工具。\n"
            "- 选择最合适的工具解决问题，不要随意调用无关工具。\n"
            "- 一旦调用了任何工具并收到结果，必须立即给出最终答案，不得再次调用任何工具。\n"
            "- 如果工具返回的结果不足以回答问题，诚实说明。\n"
            "- 不要编造信息，所有回答都应基于工具返回的结果或你的训练知识。\n\n"
            "回答风格：\n"
            "- 回答应清晰、有条理。\n"
            "- 对于复杂问题，可以先说明解题思路，再给出答案。\n"
            "- 如果使用了工具，简要说明使用了什么工具以及结果。"
        ),
    )
    return agent, model


agent, model = create_agent_instance()

storage = ConversationStorage()

def summarize_old_messages(model, messages: list) -> str:
    """将旧消息总结为摘要"""
    # 提取旧对话
    old_conversation = "\n".join([
        f"{'用户' if msg.type == 'human' else 'AI'}: {msg.content}"
        for msg in messages
    ])

    # 生成摘要
    summary_prompt = f"""请总结以下对话的关键信息：

{old_conversation}
总结（包含用户信息、重要事实、待办事项）："""

    summary = model.invoke(summary_prompt).content
    return summary


def _traceable_optional(name: str, kind: str = "chain"):
    """可选的 LangSmith traceable 装饰器"""
    if _langsmith_traceable and os.getenv("LANGSMITH_API_KEY"):
        return _langsmith_traceable(name=name, kind=kind)
    def _noop(func):
        return func
    return _noop


@_traceable_optional(name="chat_with_agent", kind="chain")
def chat_with_agent(user_text: str, user_id: str = "default_user", session_id: str = "default_session", context: list = None):
    """使用 Agent 处理用户消息并返回响应

    Args:
        user_text: 用户消息
        user_id: 用户ID
        session_id: 会话ID
        context: 上下文信息列表（如文件内容），格式: [{"role": "system", "content": "..."}]
    """
    messages = storage.load(user_id, session_id)

    # 清理可能残留的 RAG 上下文和工具调用日志，避免跨请求污染
    get_last_rag_context(clear=True)
    reset_tool_call_guards()
    reset_tool_call_log()
    
    # 如果有上下文（如文件内容），合并到用户消息中
    if context and isinstance(context, list):
        context_text = ""
        for ctx_msg in context:
            if isinstance(ctx_msg, dict) and ctx_msg.get("role") == "system":
                context_text += ctx_msg.get("content", "")
        if context_text:
            user_text = f"{context_text}\n\n用户问题：{user_text}"
            print(f"[Context] 合并文件内容到用户消息，总长度: {len(user_text)}")

    if len(messages) > 50:
        summary = summarize_old_messages(model, messages[:40])

        messages = [
            SystemMessage(content=f"之前的对话摘要：\n{summary}")
        ] + messages[40:]

    messages.append(HumanMessage(content=user_text))
    result = agent.invoke(
        {"messages": messages},
        config={"recursion_limit": 8},#最大递归次数为8次，防止卡死
    )

    response_content = ""
    if isinstance(result, dict):
        if "output" in result:
            response_content = result["output"]
        elif "messages" in result and result["messages"]:
            msg = result["messages"][-1]
            response_content = getattr(msg, "content", str(msg))
        else:
            #报错信息 例如：{"unknown_key": "value"}
            response_content = str(result)
            #result = AIMessage(content="你好！")
    elif hasattr(result, "content"):
        response_content = result.content
    else:
        response_content = str(result)
    
    messages.append(AIMessage(content=response_content))

    rag_context = get_last_rag_context(clear=True)
    rag_trace = rag_context.get("rag_trace") if rag_context else None
    
    tool_call_log = get_tool_call_log(clear=True)

    extra_message_data = [None] * (len(messages) - 1) + [{
        "rag_trace": rag_trace,
        "tool_calls": tool_call_log,
    }]
    storage.save(user_id, session_id, messages, extra_message_data=extra_message_data)

    try:
        from backend.agent.memory_bridge import MemoryBridge
        bridge = MemoryBridge()
        bridge.store_memory(
            user_id=user_id,
            content=user_text,
            memory_type="semantic",
            importance=0.5,
            source="conversation",
        )
        bridge.record_experience(
            user_id=user_id,
            task_type="knowledge",
            task=user_text,
            success=True,
            result=response_content[:500],
            tools_used=[tc.get("name", "") for tc in tool_call_log] if tool_call_log else [],
        )
    except Exception as e:
        print(f"[Memory] 保存长期记忆失败: {e}")

    return {
        "response": response_content,
        "rag_trace": rag_trace,
        "tool_calls": tool_call_log,
    }


@_traceable_optional(name="chat_with_agent_stream", kind="chain")
async def chat_with_agent_stream(user_text: str, user_id: str = "default_user", session_id: str = "default_session", context: list = None):
    """使用 Agent 处理用户消息并流式返回响应。
    
    架构：使用统一输出队列 + 后台任务，确保 RAG 检索步骤和工具调用在执行期间实时推送，
    而非等待工具完成后才显示。

    Args:
        user_text: 用户消息
        user_id: 用户ID
        session_id: 会话ID
        context: 上下文信息列表（如文件内容），格式: [{"role": "system", "content": "..."}]
    """
    messages = storage.load(user_id, session_id)

    # 清理可能残留的 RAG 上下文和工具调用日志
    get_last_rag_context(clear=True)
    reset_tool_call_guards()
    reset_tool_call_log()

    # 统一输出队列：所有事件（content / rag_step / tool_call）都汇入这里
    output_queue = asyncio.Queue()

    class _RagStepProxy:
        """代理对象：将 emit_rag_step 的原始 step dict 包装后放入统一输出队列。"""
        def put_nowait(self, step):
            output_queue.put_nowait({"type": "rag_step", "step": step})

    class _ToolCallProxy:
        """代理对象：将工具调用事件放入统一输出队列。"""
        def put_nowait(self, event):
            output_queue.put_nowait(event)

    set_rag_step_queue(_RagStepProxy())
    set_tool_call_queue(_ToolCallProxy())

    # 如果有上下文（如文件内容），合并到用户消息中
    if context and isinstance(context, list):
        context_text = ""
        for ctx_msg in context:
            if isinstance(ctx_msg, dict) and ctx_msg.get("role") == "system":
                context_text += ctx_msg.get("content", "")
        if context_text:
            user_text = f"{context_text}\n\n用户问题：{user_text}"
            print(f"[Context] 合并文件内容到用户消息，总长度: {len(user_text)}")

    print(f"[Debug] 准备调用 agent.astream，消息数量: {len(messages)}")
    print(f"[Debug] 消息类型: {[type(m).__name__ for m in messages[:3]]}...")

    if len(messages) > 50:
        summary = summarize_old_messages(model, messages[:40])
        messages = [
            SystemMessage(content=f"之前的对话摘要：\n{summary}")
        ] + messages[40:]

    messages.append(HumanMessage(content=user_text))

    full_response = ""

    async def _agent_worker():
        """后台任务：运行 agent 并将内容 chunk 推入输出队列。"""
        nonlocal full_response #声明该局部变量和外部的嵌套函数的局部变量相同
        try:
            async for msg, metadata in agent.astream(
                {"messages": messages},
                stream_mode="messages",
                config={"recursion_limit": 8},
            ):
                if not isinstance(msg, AIMessageChunk):
                    continue
                if getattr(msg, "tool_call_chunks", None):
                    continue

                content = ""
                if isinstance(msg.content, str):
                    content = msg.content
                elif isinstance(msg.content, list):
                    for block in msg.content:
                        if isinstance(block, str):
                            content += block
                            #如果说类型为文本，再去读取文本的内容
                        elif isinstance(block, dict) and block.get("type") == "text":
                            content += block.get("text", "")

                if content:
                    full_response += content
                    await output_queue.put({"type": "content", "content": content})
        except Exception as e:
            await output_queue.put({"type": "error", "content": str(e)})
        finally:
            # 哨兵：通知主循环 agent 已完成
            await output_queue.put(None)

    # 启动后台任务
    agent_task = asyncio.create_task(_agent_worker())

    try:
        # 主循环：持续从统一队列取事件并 yield SSE
        # RAG 步骤在工具执行期间通过 call_soon_threadsafe 实时入队，不需要等 agent 产出 chunk
        while True:
            event = await output_queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event)}\n\n"
    except GeneratorExit:
        # 客户端断开连接（AbortController）时，FastAPI 会向此生成器抛出 GeneratorExit
        # 我们必须在此处取消后台任务
        agent_task.cancel()
        try:
            await agent_task
        except asyncio.CancelledError:
            pass  # 任务已成功取消
        raise  # 重新抛出 GeneratorExit 以便 FastAPI 正确处理关闭
    finally:
        # 正常结束或异常退出时清理
        set_rag_step_queue(None)
        set_tool_call_queue(None)
        if not agent_task.done():
             agent_task.cancel()

    # 获取 RAG trace 和工具调用日志
    rag_context = get_last_rag_context(clear=True)
    rag_trace = rag_context.get("rag_trace") if rag_context else None
    tool_call_log = get_tool_call_log(clear=True)

    # 发送 trace 信息
    if rag_trace:
        yield f"data: {json.dumps({'type': 'trace', 'rag_trace': rag_trace})}\n\n"
    
    # 发送结束信号
    yield "data: [DONE]\n\n"

    # 保存对话
    messages.append(AIMessage(content=full_response))
    extra_message_data = [None] * (len(messages) - 1) + [{
        "rag_trace": rag_trace,
        "tool_calls": tool_call_log,
    }]
    storage.save(user_id, session_id, messages, extra_message_data=extra_message_data)

    try:
        from backend.agent.memory_bridge import MemoryBridge
        bridge = MemoryBridge()
        bridge.store_memory(
            user_id=user_id,
            content=user_text,
            memory_type="semantic",
            importance=0.5,
            source="conversation",
        )
        bridge.record_experience(
            user_id=user_id,
            task_type="knowledge",
            task=user_text,
            success=True,
            result=full_response[:500],
            tools_used=[tc.get("name", "") for tc in tool_call_log] if tool_call_log else [],
        )
    except Exception as e:
        print(f"[Memory] 保存长期记忆失败: {e}")
