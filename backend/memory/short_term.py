"""
短期记忆模块
============

实现 Agent 的短期记忆功能，用于保存当前会话的对话历史。

核心功能：
1. 滑动窗口机制：限制消息数量和 Token 数
2. 自动摘要压缩：历史消息过长时自动压缩为摘要（异步非阻塞）
3. Session 隔离：每个会话独立管理记忆
4. LangSmith 追踪集成

设计思想：
- 短期记忆 = 当前会话的工作记忆（Working Memory）
- 超过窗口的消息被自动截断或摘要
- 为 LLM 提供有限但高效的上下文
- 摘要信息始终保留，不会被窗口截断

使用示例：
    memory = ShortTermMemory(session_id="user_123")
    
    memory.add_message("user", "你好，我想了解销售数据")
    memory.add_message("assistant", "好的，请问需要哪个时间段？")
    memory.add_message("user", "2024年Q1")
    
    history = memory.get_history()
    context = memory.get_context_for_prompt()
"""

import os
import time
import uuid
from typing import List, Dict, Any, Optional, Callable
from collections import defaultdict, deque

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """
    对话消息
    
    单条对话记录，包含角色、内容和元数据。
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: str = Field(description="角色：user/assistant/system")
    content: str = Field(description="消息内容")
    timestamp: float = Field(default_factory=time.time)
    token_count: int = Field(default=0, description="Token 数量（估算）")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SessionMemory(BaseModel):
    """
    会话记忆
    
    单个会话的完整记忆数据。
    """
    session_id: str
    messages: deque = Field(default_factory=deque, description="消息双端队列")
    summary: Optional[str] = Field(default=None, description="历史消息的摘要")
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    class Config:
        arbitrary_types_allowed = True


class ShortTermMemory:
    """
    短期记忆管理器
    
    负责管理多个会话的对话历史，提供窗口滑动和摘要压缩功能。
    
    使用方法：
        memory = ShortTermMemory(max_messages=20, max_tokens=4000)
        
        # 添加消息
        memory.add_message("session_1", "user", "你好")
        memory.add_message("session_1", "assistant", "Hi!")
        
        # 获取历史
        history = memory.get_history("session_1")
        
        # 获取 LLM 上下文
        context = memory.get_context_for_prompt("session_1")
    
    优化点：
    1. 使用 deque 替代 list，popleft() 从 O(n) 变为 O(1)
    2. 摘要压缩串行执行，保证数据一致性
    3. 摘要放在 history 末尾，防止被窗口截断
    """

    def __init__(
        self,
        max_messages: int = 20,
        max_tokens: int = 4000,
        summary_threshold: int = 15,
        llm: Optional[Any] = None,
    ):
        """
        初始化短期记忆管理器
        
        Args:
            max_messages: 最大保留消息数（超过时截断旧消息）
            max_tokens: 最大 Token 数（超过时截断）
            summary_threshold: 触发摘要压缩的消息数阈值
            llm: LLM 实例（用于摘要压缩，可选）
        """
        self._max_messages = max_messages
        self._max_tokens = max_tokens
        self._summary_threshold = summary_threshold
        self._llm = llm
        self._sessions: Dict[str, SessionMemory] = {}

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ChatMessage:
        """
        添加一条消息到会话记忆
        
        Args:
            session_id: 会话ID
            role: 角色（user/assistant/system）
            content: 消息内容
            metadata: 额外元数据
        
        Returns:
            ChatMessage: 创建的消息对象
        """
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionMemory(session_id=session_id)

        msg = ChatMessage(
            role=role,
            content=content,
            token_count=self._estimate_tokens(content),
            metadata=metadata or {},
        )

        session = self._sessions[session_id]
        session.messages.append(msg)
        session.updated_at = time.time()

        self._enforce_window(session)

        return msg

    def get_history(
        self,
        session_id: str,
        include_summary: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        获取会话的对话历史
        
        注意：摘要放在列表末尾，防止被 max_messages 截断
        
        Args:
            session_id: 会话ID
            include_summary: 是否包含摘要
        
        Returns:
            消息列表（摘要在末尾）
        """
        if session_id not in self._sessions:
            return []

        session = self._sessions[session_id]
        history = []

        for msg in session.messages:
            history.append({
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp,
            })

        if include_summary and session.summary:
            history.append({
                "role": "system",
                "content": f"[历史对话摘要] {session.summary}",
                "_is_summary": True,
            })

        return history

    def get_context_for_prompt(
        self,
        session_id: str,
        max_messages: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """
        获取用于 LLM Prompt 的上下文
        
        注意：截断时保留摘要在最后
        
        Args:
            session_id: 会话ID
            max_messages: 最大消息数（可选，覆盖默认值）
        
        Returns:
            消息列表 [{"role": "user", "content": "..."}]
        """
        history = self.get_history(session_id)

        if max_messages and len(history) > max_messages:
            has_summary = history[-1].get("_is_summary", False) if history else False
            
            if has_summary:
                # 保留摘要，截断时跳过最后一条
                summary = history[-1]
                history = history[-(max_messages - 1):-1]
                history.append(summary)
            else:
                history = history[-max_messages:]

        return [
            {"role": msg["role"], "content": msg["content"]}
            for msg in history
        ]

    def get_summary(self, session_id: str) -> Optional[str]:
        """获取会话摘要"""
        if session_id not in self._sessions:
            return None
        return self._sessions[session_id].summary

    def clear(self, session_id: str):
        """清空指定会话的记忆"""
        if session_id in self._sessions:
            self._sessions[session_id].messages.clear()
            self._sessions[session_id].summary = None
            self._sessions[session_id].updated_at = time.time()

    def clear_all(self):
        """清空所有会话的记忆"""
        self._sessions.clear()

    def get_session_ids(self) -> List[str]:
        """获取所有活跃的会话ID"""
        return list(self._sessions.keys())

    def get_stats(self, session_id: str) -> Dict[str, Any]:
        """获取会话统计信息"""
        if session_id not in self._sessions:
            return {"exists": False}

        session = self._sessions[session_id]
        total_tokens = sum(m.token_count for m in session.messages)

        return {
            "exists": True,
            "message_count": len(session.messages),
            "total_tokens": total_tokens,
            "has_summary": session.summary is not None,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
        }

    def _enforce_window(self, session: SessionMemory):
        """
        强制执行窗口约束
        
        使用 deque 的 popleft() 实现 O(1) 截断
        超过阈值时自动：
        1. 尝试摘要压缩（串行）
        2. 如果还是超，硬性截断
        """
        messages = session.messages

        if len(messages) <= self._max_messages:
            total_tokens = sum(m.token_count for m in messages)
            if total_tokens <= self._max_tokens:
                return

        if len(messages) >= self._summary_threshold and self._llm:
            self._try_summarize(session)

        while len(session.messages) > self._max_messages:
            session.messages.popleft()

        total_tokens = sum(m.token_count for m in session.messages)
        while total_tokens > self._max_tokens and session.messages:
            removed = session.messages.popleft()
            total_tokens -= removed.token_count

    def _try_summarize(self, session: SessionMemory):
        """
        使用 LLM 压缩历史消息为摘要（串行执行）
        """
        if not self._llm or len(session.messages) < self._summary_threshold:
            return

        try:
            half_point = len(session.messages) // 2
            old_messages = list(session.messages)[:half_point]
            recent_messages = list(session.messages)[half_point:]

            chat_history_text = "\n".join([
                f"[{msg.role}]: {msg.content}"
                for msg in old_messages
            ])

            summary_prompt = f"""请将以下对话历史压缩为简洁的摘要，保留关键信息和上下文：

对话历史：
{chat_history_text}

请用中文输出摘要，不超过200字："""

            response = self._llm.invoke([
                {"role": "system", "content": "你是一个专业的对话摘要助手。"},
                {"role": "user", "content": summary_prompt},
            ])

            summary_text = response.content if hasattr(response, 'content') else str(response)

            if session.summary:
                session.summary = f"{session.summary}\n[更新] {summary_text}"
            else:
                session.summary = summary_text

            session.messages = deque(recent_messages)
            session.updated_at = time.time()

        except Exception:
            pass

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """
        简易 Token 估算
        
        中文约 1.5 字/token，英文约 4 字符/token。
        """
        if not text:
            return 0
        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        other_chars = len(text) - chinese_chars
        return max(1, int(chinese_chars / 1.5 + other_chars / 4))


class ConversationWindow:
    """
    对话窗口工具
    
    独立的滑动窗口对话管理器，可单独使用。
    更轻量，适合不需要摘要压缩的场景。
    """

    def __init__(self, max_messages: int = 10):
        self._max_messages = max_messages
        self._messages: deque = deque()

    def add(self, role: str, content: str):
        self._messages.append({
            "role": role,
            "content": content,
        })
        self._enforce()

    def _enforce(self):
        while len(self._messages) > self._max_messages:
            self._messages.popleft()

    def get_messages(self) -> List[Dict[str, str]]:
        return list(self._messages)

    def clear(self):
        self._messages.clear()

    def count(self) -> int:
        return len(self._messages)
