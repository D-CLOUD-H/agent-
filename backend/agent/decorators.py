"""
Agent 装饰器模块
================

提供用于 Agent 执行时的通用装饰器，实现记忆自动管理、追踪自动记录等横切关注点。

核心装饰器：
1. with_memory: 记忆自动管理装饰器
   - 自动保存用户/助手消息到短期记忆
   - 自动加载历史上下文和相似经验
   - 自动记录执行经验到长期记忆（情景记忆）
   - 支持参数化配置（上下文窗口大小、是否自动保存等）
   - 兼容 FastAPI Request 对象和 Pydantic 模型

使用示例：
    from backend.agent.decorators import with_memory
    
    # 基础用法（适配 ChatRequest Pydantic 模型）
    @router.post("/chat")
    @with_memory()
    async def chat_api(request: ChatRequest, context: list = None):
        response = await agent.process(context)
        return {"response": response}
    
    # 自定义上下文窗口
    @router.post("/chat")
    @with_memory(context_window=20, auto_save=True)
    async def chat_api(request: ChatRequest, context: list = None):
        response = await agent.process(context)
        return {"response": response}
    
    # 使用 FastAPI Request 对象
    @router.post("/chat")
    @with_memory()
    async def chat_api(request: Request):
        # request.state 中包含 user_id, session_id
        response = await agent.process()
        return {"response": response}
"""

import logging
import uuid
from functools import wraps
from typing import Callable, Optional, Dict, Any, List

from fastapi import Request
from pydantic import BaseModel

from backend.agent.memory_bridge import MemoryBridge

logger = logging.getLogger(__name__)

# 全局 MemoryBridge 实例（延迟初始化）
_bridge_instance: Optional[MemoryBridge] = None


def get_memory_bridge() -> MemoryBridge:
    """获取全局 MemoryBridge 实例（延迟初始化）"""
    global _bridge_instance
    if _bridge_instance is None:
        _bridge_instance = MemoryBridge()
    return _bridge_instance


def set_memory_bridge(bridge: MemoryBridge):
    """设置全局 MemoryBridge 实例（用于测试或自定义配置）"""
    global _bridge_instance
    _bridge_instance = bridge


def _extract_request_info_from_request(request: Request) -> Dict[str, Any]:
    """
    从 FastAPI Request 对象中提取用户信息
    
    支持从多个位置提取（按优先级）：
    1. request.state（推荐，中间件注入）
    2. request.headers（HTTP 头）
    3. request.query_params（查询参数）
    """
    request_info = {
        "user_id": None,
        "session_id": None,
        "message": None,
        "source": "fastapi_request",
    }
    
    # 优先从 state 获取（由中间件注入）
    if hasattr(request, "state"):
        state = request.state
        if hasattr(state, "user_id"):
            request_info["user_id"] = state.user_id
        if hasattr(state, "session_id"):
            request_info["session_id"] = state.session_id
        if hasattr(state, "message"):
            request_info["message"] = state.message
    
    # 其次从 headers 获取
    if not request_info["user_id"]:
        request_info["user_id"] = request.headers.get("X-User-ID")
    if not request_info["session_id"]:
        request_info["session_id"] = request.headers.get("X-Session-ID")
    
    # 从 query_params 获取（GET 请求）
    if not request_info["user_id"]:
        request_info["user_id"] = request.query_params.get("user_id")
    if not request_info["session_id"]:
        request_info["session_id"] = request.query_params.get("session_id")
    if not request_info["message"]:
        request_info["message"] = request.query_params.get("message")
    
    return request_info


def _extract_request_info_from_model(model: BaseModel) -> Dict[str, Any]:
    """
    从 Pydantic 模型中提取用户信息
    
    智能识别常见字段名：
    - user_id, uid, user, username
    - session_id, sid, conversation_id
    - message, query, input, prompt, text
    """
    request_info = {
        "user_id": None,
        "session_id": None,
        "message": None,
        "source": "pydantic_model",
    }
    
    # 用户ID候选字段
    user_id_fields = ["user_id", "uid", "user", "userid", "username"]
    # 会话ID候选字段
    session_id_fields = ["session_id", "sid", "conversation_id", "thread_id", "session"]
    # 消息候选字段
    message_fields = ["message", "query", "input", "prompt", "text", "content", "user_message"]
    
    # 从模型字段中查找
    model_data = model.model_dump()
    for field_name, field_value in model_data.items():
        field_lower = field_name.lower()
        
        if not request_info["user_id"] and field_lower in user_id_fields:
            request_info["user_id"] = str(field_value) if field_value else None
        elif not request_info["session_id"] and field_lower in session_id_fields:
            request_info["session_id"] = str(field_value) if field_value else None
        elif not request_info["message"] and field_lower in message_fields:
            request_info["message"] = str(field_value) if field_value else None
    
    return request_info


def _extract_request_info(args: tuple, kwargs: dict) -> Dict[str, Any]:
    """
    从函数参数中提取用户信息（核心提取逻辑）
    
    优先级：
    1. FastAPI Request 对象（从 args 或 kwargs 中查找）
    2. Pydantic 模型（从 args 或 kwargs 中查找）
    3. 单独的 user_id, session_id, message 参数
    """
    request_info = {
        "user_id": None,
        "session_id": None,
        "message": None,
        "source": "unknown",
    }
    
    # 合并所有参数
    all_params = {}
    for key, value in kwargs.items():
        all_params[key] = value
    for i, value in enumerate(args):
        all_params[f"arg_{i}"] = value
    
    # 遍历所有参数，按优先级提取
    for param_name, param_value in all_params.items():
        # 1. 检查是否是 FastAPI Request 对象
        if isinstance(param_value, Request):
            info = _extract_request_info_from_request(param_value)
            request_info.update({k: v for k, v in info.items() if v is not None})
            logger.debug("Extracted info from FastAPI Request")
            break
        
        # 2. 检查是否是 Pydantic 模型
        if isinstance(param_value, BaseModel):
            info = _extract_request_info_from_model(param_value)
            request_info.update({k: v for k, v in info.items() if v is not None})
            logger.debug(f"Extracted info from Pydantic model ({param_name})")
            break
        
        # 3. 检查是否是单独的 ID 参数
        param_lower = str(param_name).lower()
        if param_lower in ["user_id", "uid", "user"] and not request_info["user_id"]:
            request_info["user_id"] = str(param_value)
        elif param_lower in ["session_id", "sid", "conversation_id"] and not request_info["session_id"]:
            request_info["session_id"] = str(param_value)
        elif param_lower in ["message", "query", "input", "prompt"] and not request_info["message"]:
            request_info["message"] = str(param_value)
    
    # 生成默认 session_id
    if not request_info["session_id"]:
        if request_info["user_id"]:
            request_info["session_id"] = f"session_{request_info['user_id']}"
        else:
            request_info["session_id"] = f"session_{uuid.uuid4().hex[:8]}"
    
    # 设置默认 user_id
    if not request_info["user_id"]:
        request_info["user_id"] = "anonymous_user"
    
    return request_info


def _extract_response_from_result(result: Any) -> Optional[str]:
    """
    从函数返回结果中提取助手回复内容
    
    支持的返回格式：
    1. {"response": "..."}
    2. {"message": "..."}
    3. {"result": "..."}
    4. 纯字符串
    """
    if result is None:
        return None
    
    if isinstance(result, str):
        return result
    
    if isinstance(result, dict):
        response_fields = [
            "response", "message", "result", "reply",
            "content", "answer", "text", "output",
        ]
        for field in response_fields:
            if field in result and result[field]:
                return str(result[field])
    
    return None


def _extract_metadata_from_result(result: Any) -> Dict[str, Any]:
    """
    从函数返回结果中提取元数据
    
    提取 task_type, tools_used, lesson 等信息用于记录经验
    """
    metadata = {
        "task_type": "chat",
        "tools_used": [],
        "lesson": "",
    }
    
    if isinstance(result, dict):
        # 提取 task_type
        if "task_type" in result:
            metadata["task_type"] = result["task_type"]
        elif "type" in result:
            metadata["task_type"] = result["type"]
        
        # 提取 tools_used
        if "tools_used" in result:
            metadata["tools_used"] = result["tools_used"]
        elif "tools" in result:
            metadata["tools_used"] = result["tools"]
        elif "used_tools" in result:
            metadata["tools_used"] = result["used_tools"]
        
        # 提取 lesson
        if "lesson" in result:
            metadata["lesson"] = result["lesson"]
        elif "experience" in result:
            metadata["lesson"] = result["experience"]
        elif "tip" in result:
            metadata["lesson"] = result["tip"]
        
        # 从 metadata 子字段提取
        if "metadata" in result and isinstance(result["metadata"], dict):
            sub = result["metadata"]
            if "task_type" in sub:
                metadata["task_type"] = sub["task_type"]
            if "tools_used" in sub:
                metadata["tools_used"] = sub["tools_used"]
            if "lesson" in sub:
                metadata["lesson"] = sub["lesson"]
    
    return metadata


def with_memory(
    context_window: int = 10,
    auto_save: bool = True,
    store_experience: bool = True,
    memory_bridge: Optional[MemoryBridge] = None,
    inject_context: bool = True,
    extract_response: bool = True,
    search_similar: bool = True,
):
    """
    记忆自动管理装饰器
    
    自动处理记忆的保存、加载和记录，无需在业务代码中手动调用记忆API。
    
    Args:
        context_window: 上下文窗口大小（加载最近N条消息）
        auto_save: 是否自动保存用户/助手消息到短期记忆
        store_experience: 是否自动记录执行经验到长期记忆
        memory_bridge: 自定义 MemoryBridge 实例（可选，用于测试）
        inject_context: 是否自动将 context 注入到函数参数
        extract_response: 是否自动从结果中提取回复内容保存
        search_similar: 是否自动搜索相似历史经验
    
    Returns:
        装饰器函数
    """
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            """包装函数，自动处理记忆逻辑"""
            bridge = memory_bridge or get_memory_bridge()
            
            # ========== 1. 提取请求信息 ==========
            request_info = _extract_request_info(args, kwargs)
            user_id = request_info.get("user_id", "anonymous_user")
            session_id = request_info.get("session_id", f"session_{uuid.uuid4().hex[:8]}")
            user_message = request_info.get("message", "")
            info_source = request_info.get("source", "unknown")
            
            logger.info(
                f"[with_memory] Processing {func.__name__}: "
                f"user={user_id}, session={session_id}, "
                f"message_length={len(user_message)}, source={info_source}"
            )
            
            # ========== 2. 保存用户消息到短期记忆 ==========
            if auto_save and user_message:
                try:
                    bridge.add_chat_message(
                        session_id=session_id,
                        role="user",
                        content=user_message,
                        metadata={
                            "decorator": "with_memory",
                            "function": func.__name__,
                            "source": info_source,
                        },
                    )
                    logger.debug("User message saved")
                except Exception as e:
                    logger.warning(f"Failed to save user message: {e}")
            
            # ========== 3. 加载历史上下文 ==========
            context = []
            try:
                context = bridge.get_chat_context(
                    session_id=session_id,
                    max_messages=context_window,
                )
                logger.debug(f"Loaded {len(context)} context messages")
            except Exception as e:
                logger.warning(f"Failed to load context: {e}")
            
            # ========== 4. 搜索相似经验 ==========
            similar_experiences = []
            if search_similar and user_message:
                try:
                    similar_experiences = bridge.search_similar_experiences(
                        task=user_message,
                        user_id=user_id,
                        limit=3,
                    )
                    if similar_experiences:
                        logger.debug(f"Found {len(similar_experiences)} similar experiences")
                except Exception as e:
                    logger.debug(f"Failed to search experiences: {e}")
            
            # ========== 5. 注入 context 到函数参数 ==========
            if inject_context:
                kwargs["context"] = context
                kwargs["_experiences"] = similar_experiences
                kwargs["_memory_user_id"] = user_id
                kwargs["_memory_session_id"] = session_id
            
            # ========== 6. 记录追踪（开始） ==========
            try:
                bridge.log_trace(
                    "with_memory_start",
                    level="debug",
                    data={
                        "function": func.__name__,
                        "user_id": user_id,
                        "session_id": session_id,
                        "context_loaded": len(context),
                        "experiences_found": len(similar_experiences),
                        "message_length": len(user_message),
                    },
                )
            except Exception:
                pass
            
            # ========== 7. 执行原函数 ==========
            execution_success = False
            execution_result = None
            try:
                execution_result = await func(*args, **kwargs)
                execution_success = True
            except Exception as e:
                # 执行失败时记录经验
                if store_experience:
                    try:
                        bridge.record_experience(
                            user_id=user_id,
                            task_type="unknown",
                            task=user_message[:500],
                            success=False,
                            result=f"Error: {type(e).__name__}: {str(e)[:100]}",
                            lesson="执行异常，需检查错误原因",
                            metadata={
                                "error_type": type(e).__name__,
                                "function": func.__name__,
                            },
                        )
                        logger.info(f"Failure experience recorded for {user_id}")
                    except Exception as ex:
                        logger.error(f"Failed to record failure experience: {ex}")
                
                # 记录追踪
                try:
                    bridge.log_trace(
                        "with_memory_error",
                        level="error",
                        data={
                            "function": func.__name__,
                            "user_id": user_id,
                            "error_type": type(e).__name__,
                            "error_message": str(e)[:100],
                        },
                    )
                except Exception:
                    pass
                
                raise
            
            # ========== 8. 保存助手回复到短期记忆 ==========
            if auto_save and extract_response and execution_result:
                try:
                    assistant_message = _extract_response_from_result(execution_result)
                    if assistant_message:
                        bridge.add_chat_message(
                            session_id=session_id,
                            role="assistant",
                            content=assistant_message,
                            metadata={
                                "decorator": "with_memory",
                                "function": func.__name__,
                                "success": execution_success,
                            },
                        )
                        logger.debug("Assistant message saved")
                except Exception as e:
                    logger.warning(f"Failed to save assistant message: {e}")
            
            # ========== 9. 记录执行经验到长期记忆 ==========
            if store_experience and user_message and execution_result:
                try:
                    result_meta = _extract_metadata_from_result(execution_result)
                    task_type = result_meta["task_type"]
                    tools_used = result_meta["tools_used"]
                    lesson = result_meta["lesson"]
                    
                    bridge.record_experience(
                        user_id=user_id,
                        task_type=task_type,
                        task=user_message[:500],
                        success=execution_success,
                        result=str(execution_result)[:300],
                        lesson=lesson,
                        tools_used=tools_used,
                        metadata={
                            "function": func.__name__,
                            "session_id": session_id,
                            "source": info_source,
                        },
                    )
                    logger.info(f"Experience recorded for {user_id} (type={task_type})")
                except Exception as e:
                    logger.warning(f"Failed to record experience: {e}")
            
            # ========== 10. 记录追踪（完成） ==========
            try:
                bridge.log_trace(
                    "with_memory_complete",
                    level="info",
                    data={
                        "function": func.__name__,
                        "user_id": user_id,
                        "session_id": session_id,
                        "success": execution_success,
                        "auto_save": auto_save,
                        "store_experience": store_experience,
                    },
                )
            except Exception:
                pass
            
            # ========== 11. 添加记忆元数据到响应 ==========
            if isinstance(execution_result, dict):
                execution_result["_memory_info"] = {
                    "session_id": session_id,
                    "user_id": user_id,
                    "context_used": len(context),
                    "experiences_found": len(similar_experiences),
                }
            
            return execution_result
        
        return wrapper
    return decorator


def with_context(context_window: int = 10):
    """
    上下文加载装饰器（轻量级版本）
    
    只加载历史上下文，不保存消息。适用于只读查询场景。
    """
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            bridge = get_memory_bridge()
            request_info = _extract_request_info(args, kwargs)
            session_id = request_info.get("session_id", "default_session")
            
            context = bridge.get_chat_context(
                session_id=session_id,
                max_messages=context_window,
            )
            
            kwargs["context"] = context
            return await func(*args, **kwargs)
        
        return wrapper
    return decorator


def with_memory_stats():
    """
    记忆统计装饰器
    
    在响应中添加记忆相关的统计信息，用于调试和监控。
    """
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            result = await func(*args, **kwargs)
            
            if isinstance(result, dict):
                bridge = get_memory_bridge()
                result["_memory_stats"] = bridge.get_stats()
            
            return result
        
        return wrapper
    return decorator


def create_memory_bridge(**kwargs) -> MemoryBridge:
    """创建 MemoryBridge 实例（工厂函数）"""
    return MemoryBridge(**kwargs)
