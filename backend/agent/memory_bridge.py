"""
记忆桥接层 (MemoryBridge)
========================

本模块作为 Agent 与记忆/状态系统之间的统一适配层，
负责打通各记忆子系统，实现上下文共享。

对接的子系统：
1. 短期记忆 (ShortTermMemory)：对话历史、会话上下文
2. 长期记忆 (VectorLongTermMemory)：向量化的长期记忆
   - 语义记忆 (semantic)：事实、概念、偏好
   - 情景记忆 (episodic)：成功案例、失败经验、执行轨迹
   - 程序记忆 (procedural)：技能、操作流程
   - 支持向量语义检索 + 关键词检索的混合检索
3. 状态持久化 (TaskStateManager)：任务执行状态、断点恢复
4. 追踪系统 (Tracer)：执行轨迹、链路追踪

设计原则：
- 统一接口：Agent只需与MemoryBridge交互
- 非侵入式：不修改现有memory模块
- 自动持久化：重要操作自动保存
- 延迟初始化：各子系统按需加载

使用示例：
    from backend.agent.memory_bridge import MemoryBridge
    
    bridge = MemoryBridge()
    
    # 保存对话消息
    bridge.add_chat_message(session_id="s1", role="user", content="你好")
    
    # 保存成功经验（情景记忆，向量化存储）
    bridge.record_experience(
        user_id="u1",
        task_type="analysis",
        task="分析销售数据",
        success=True,
        lesson="使用统计学工具分析趋势效果好"
    )
    
    # 检索相似经验（语义检索）
    experiences = bridge.search_similar_experiences("分析数据趋势")
    
    # 保存任务状态
    bridge.save_task_state(task_id="t1", state_data={...})
"""

import os
import time
import uuid
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Literal

logger = logging.getLogger(__name__)

# 项目根目录（用于解析相对路径）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class MemoryBridge:
    """
    记忆桥接层
    
    统一管理短期记忆、长期记忆、状态持久化和追踪系统。
    为 Agent 提供简洁的记忆操作接口。
    """
    
    # 记忆类型常量
    MEMORY_SEMANTIC = "semantic"      # 语义记忆：事实、概念、偏好
    MEMORY_EPISODIC = "episodic"      # 情景记忆：经验、案例、轨迹
    MEMORY_PROCEDURAL = "procedural"  # 程序记忆：技能、操作流程
    
    # 情景记忆事件类型
    EVENT_TASK_SUCCESS = "task_success"
    EVENT_TASK_FAILURE = "task_failure"
    EVENT_TOOL_CALL = "tool_call"
    EVENT_USER_FEEDBACK = "user_feedback"
    
    def __init__(
        self,
        short_term_memory=None,
        long_term_memory=None,
        task_state_manager=None,
        storage_dir: str = "./data/memory",
    ):
        """
        初始化记忆桥接层
        
        Args:
            short_term_memory: 短期记忆实例（可选，延迟初始化）
            long_term_memory: 长期记忆实例（可选，延迟初始化）
            task_state_manager: 状态管理器实例（可选，延迟初始化）
            storage_dir: 数据存储目录
        """
        # 转换为绝对路径
        storage = Path(storage_dir)
        if not storage.is_absolute():
            storage = _PROJECT_ROOT / storage
        self._storage_dir = str(storage.resolve())
        os.makedirs(self._storage_dir, exist_ok=True)
        
        logger.info(f"[MemoryBridge] 初始化，存储目录: {self._storage_dir}")
        
        # 子系统实例（延迟初始化）
        self._short_term = short_term_memory
        self._long_term = long_term_memory
        self._state_manager = task_state_manager
        self._tracer = None
        
        # 统计信息
        self._stats = {
            "messages_saved": 0,
            "memories_stored": 0,
            "experiences_recorded": 0,
            "states_saved": 0,
        }
    
    # ============================================================
    # 子系统初始化（延迟加载）
    # ============================================================
    
    def _ensure_short_term(self):
        """确保短期记忆已初始化"""
        if self._short_term is None:
            try:
                from backend.memory.short_term import ShortTermMemory
                self._short_term = ShortTermMemory()
                logger.info("[MemoryBridge] 短期记忆初始化成功")
            except ImportError as e:
                logger.warning(f"[MemoryBridge] 短期记忆初始化失败: {e}")
            except Exception as e:
                logger.error(f"[MemoryBridge] 短期记忆初始化异常: {e}")
        return self._short_term
    
    def _ensure_long_term(self):
        """确保长期记忆已初始化（使用 VectorLongTermMemory）"""
        if self._long_term is None:
            try:
                from backend.memory.long_term_vector import VectorLongTermMemory
                storage_path = os.path.join(self._storage_dir, "vector_memory.json")
                logger.info(f"[MemoryBridge] 初始化长期记忆，存储路径: {storage_path}")
                self._long_term = VectorLongTermMemory(
                    collection_name="agent_memories",
                    storage_path=storage_path,
                )
                logger.info("[MemoryBridge] 长期记忆初始化成功")
            except ImportError as e:
                logger.warning(f"[MemoryBridge] 长期记忆导入失败: {e}")
            except Exception as e:
                logger.error(f"[MemoryBridge] 长期记忆初始化异常: {e}")
        return self._long_term
    
    def _ensure_state_manager(self):
        """确保状态管理器已初始化"""
        if self._state_manager is None:
            try:
                from backend.memory.state_manager import TaskStateManager
                storage_path = os.path.join(self._storage_dir, "task_states.json")
                self._state_manager = TaskStateManager(
                    storage_path=storage_path,
                    auto_save=True,
                )
                logger.info("[MemoryBridge] 状态管理器初始化成功")
            except ImportError as e:
                logger.warning(f"[MemoryBridge] 状态管理器初始化失败: {e}")
            except Exception as e:
                logger.error(f"[MemoryBridge] 状态管理器初始化异常: {e}")
        return self._state_manager
    
    def _ensure_tracer(self):
        """确保追踪系统已初始化"""
        if self._tracer is None:
            try:
                from backend.observability.tracer import tracer
                self._tracer = tracer
                logger.info("[MemoryBridge] 追踪系统初始化成功")
            except ImportError as e:
                logger.warning(f"[MemoryBridge] 追踪系统初始化失败: {e}")
            except Exception as e:
                logger.error(f"[MemoryBridge] 追踪系统初始化异常: {e}")
        return self._tracer
    
    # ============================================================
    # 1. 短期记忆对接
    # ============================================================
    
    def add_chat_message(
        self,
        session_id: str,
        role: Literal["user", "assistant", "system"],
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        添加对话消息到短期记忆
        
        Args:
            session_id: 会话ID
            role: 角色
            content: 消息内容
            metadata: 额外元数据
        
        Returns:
            保存的消息对象
        """
        stm = self._ensure_short_term()
        if not stm:
            return {"error": "短期记忆未初始化"}
        
        msg = stm.add_message(
            session_id=session_id,
            role=role,
            content=content,
            metadata=metadata,
        )
        
        self._stats["messages_saved"] += 1
        
        # 记录追踪
        tracer = self._ensure_tracer()
        if tracer:
            tracer.log(
                "chat_message_saved",
                level="debug",
                data={"session_id": session_id, "role": role},
            )
        
        return {
            "role": msg.role,
            "content": msg.content,
            "timestamp": msg.timestamp,
        }
    
    def get_chat_history(
        self,
        session_id: str,
        last_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        获取对话历史
        
        Args:
            session_id: 会话ID
            last_n: 只获取最近N条消息
        
        Returns:
            消息历史列表
        """
        stm = self._ensure_short_term()
        if not stm:
            return []
        
        history = stm.get_history(session_id=session_id)
        
        if last_n and len(history) > last_n:
            history = history[-last_n:]
        
        return history
    
    def get_chat_context(
        self,
        session_id: str,
        max_messages: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        获取最近的对话上下文（用于Agent执行）
        
        Args:
            session_id: 会话ID
            max_messages: 最大消息数
        
        Returns:
            上下文消息列表
        """
        return self.get_chat_history(session_id=session_id, last_n=max_messages)
    
    def clear_chat_history(self, session_id: str):
        """
        清除对话历史
        
        Args:
            session_id: 会话ID
        """
        stm = self._ensure_short_term()
        if stm:
            stm.clear_session(session_id=session_id)
    
    # ============================================================
    # 2. 长期记忆对接（含情景记忆）
    # ============================================================
    
    def store_memory(
        self,
        user_id: str,
        content: str,
        memory_type: Literal["semantic", "episodic", "procedural"] = "semantic",
        importance: float = 0.5,
        keywords: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        source: str = "agent",
    ) -> Dict[str, Any]:
        """
        存储长期记忆（语义/情景/程序）
        
        Args:
            user_id: 用户ID
            content: 记忆内容
            memory_type: 记忆类型
            importance: 重要性评分(0-1)
            keywords: 关键词列表
            tags: 标签列表
            source: 来源
        
        Returns:
            存储的记忆信息
        """
        ltm = self._ensure_long_term()
        if not ltm:
            return {"error": "长期记忆未初始化"}
        
        item = ltm.store(
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance=importance,
            keywords=keywords,
            tags=tags,
            source=source,
        )
        
        self._stats["memories_stored"] += 1
        
        # 记录追踪
        tracer = self._ensure_tracer()
        if tracer:
            tracer.log(
                "memory_stored",
                level="info",
                data={
                    "user_id": user_id,
                    "memory_type": memory_type,
                    "importance": importance,
                },
            )
        
        return {
            "id": item.id,
            "user_id": user_id,
            "memory_type": memory_type,
            "content": content[:100],
            "importance": importance,
            "created_at": item.created_at,
        }
    
    def store_semantic_memory(
        self,
        user_id: str,
        content: str,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        存储语义记忆（事实、概念、偏好）
        """
        return self.store_memory(
            user_id=user_id,
            content=content,
            memory_type=self.MEMORY_SEMANTIC,
            **kwargs,
        )
    
    def record_experience(
        self,
        user_id: str,
        task_type: str,
        task: str,
        success: bool,
        result: Optional[str] = None,
        lesson: Optional[str] = None,
        tools_used: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        记录情景记忆（成功/失败经验）
        
        将Agent的执行经验存为情景记忆，供后续Agent检索相似经验。
        使用 VectorLongTermMemory 的向量化存储，支持语义检索。
        
        Args:
            user_id: 用户ID
            task_type: 任务类型（knowledge/analysis/document）
            task: 具体任务描述
            success: 是否成功
            result: 执行结果
            lesson: 经验教训
            tools_used: 使用的工具列表
            metadata: 额外元数据（存储为tags）
        
        Returns:
            存储的经验信息
        """
        # 构建语义丰富的记忆内容（用于向量化存储）
        status_text = "成功" if success else "失败"
        tools_text = "、".join(tools_used) if tools_used else "无"
        content_text = (
            f"Agent执行{status_text}的经验记录："
            f"任务类型为{task_type}，"
            f"具体任务是{task[:100]}，"
            f"执行结果为{result or '无'}，"
            f"使用的工具包括{tools_text}，"
            f"经验教训是{lesson or '无'}"
        )
        
        # 提取关键词
        keywords = [task_type, status_text]
        if tools_used:
            keywords.extend(tools_used)
        
        # 构建标签（用于后续过滤和检索）
        tags = [
            "agent_experience",
            task_type,
            status_text,
        ]
        if tools_used:
            tags.extend([f"tool_{t}" for t in tools_used])
        if metadata:
            tags.extend(metadata.get("tags", []))
        
        # 存储为情景记忆（向量化）
        result_info = self.store_memory(
            user_id=user_id,
            content=content_text,
            memory_type=self.MEMORY_EPISODIC,
            importance=0.8 if success else 0.5,
            keywords=keywords,
            tags=tags,
            source="agent_execution",
        )
        
        self._stats["experiences_recorded"] += 1
        
        # 记录追踪
        tracer = self._ensure_tracer()
        if tracer:
            tracer.log(
                "experience_recorded",
                level="info",
                data={
                    "user_id": user_id,
                    "task_type": task_type,
                    "success": success,
                    "tools_used": tools_used,
                    "memory_id": result_info.get("id"),
                },
            )
        
        return result_info
    
    def retrieve_memories(
        self,
        query: str,
        user_id: Optional[str] = None,
        memory_types: Optional[List[str]] = None,
        top_k: int = 5,
        use_vector: bool = True,
        use_keyword: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        检索长期记忆（支持向量语义检索+关键词检索）
        
        使用 VectorLongTermMemory 的混合检索能力。
        
        Args:
            query: 查询文本
            user_id: 用户ID（可选）
            memory_types: 记忆类型过滤（如 ["semantic", "episodic"]）
            top_k: 返回前K条结果
            use_vector: 是否使用向量语义检索
            use_keyword: 是否使用关键词检索
        
        Returns:
            相关记忆列表
        """
        ltm = self._ensure_long_term()
        if not ltm:
            return []
        
        # 构建类型映射
        type_mapping = {
            "semantic": "semantic",
            "episodic": "episodic",
            "procedural": "procedural",
        }
        
        # 转换记忆类型
        internal_types = None
        if memory_types:
            internal_types = [type_mapping.get(t, t) for t in memory_types]
        
        # 使用混合检索
        memories = ltm.retrieve(
            query=query,
            user_id=user_id,
            top_k=top_k,
            memory_types=internal_types,
            use_vector=use_vector,
            use_keyword=use_keyword,
        )
        
        # 格式化输出
        result = []
        for mem in memories:
            result.append({
                "id": mem.get("id", ""),
                "content": mem.get("content", ""),
                "memory_type": mem.get("memory_type", ""),
                "importance": mem.get("importance", 0),
                "keywords": mem.get("keywords", []),
                "score": mem.get("score", 0),
                "retrieval_method": mem.get("retrieval_method", ""),
                "user_id": mem.get("user_id", ""),
            })
        
        return result
    
    def search_similar_experiences(
        self,
        task: str,
        user_id: Optional[str] = None,
        task_type: Optional[str] = None,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        检索相似的历史经验
        
        供Agent在执行任务前参考过往经验。
        
        Args:
            task: 当前任务描述
            user_id: 用户ID（可选）
            task_type: 任务类型过滤
            limit: 返回数量
        
        Returns:
            相似经验列表
        """
        # 搜索情景记忆
        memories = self.retrieve_memories(
            query=task,
            user_id=user_id,
            memory_types=[self.MEMORY_EPISODIC],
            top_k=limit,
        )
        
        # 过滤任务类型
        if task_type:
            memories = [
                m for m in memories
                if task_type in m.get("content", "").lower()
            ]
        
        # 格式化经验输出
        experiences = []
        for mem in memories:
            experiences.append({
                "id": mem["id"],
                "content": mem["content"],
                "importance": mem["importance"],
                "score": mem["score"],
            })
        
        return experiences
    
    def get_user_profile(self, user_id: str) -> Dict[str, Any]:
        """
        获取用户画像（从向量化记忆中提取）
        
        使用 VectorLongTermMemory 的 get_all 方法。
        
        Args:
            user_id: 用户ID
        
        Returns:
            用户画像信息
        """
        ltm = self._ensure_long_term()
        if not ltm:
            logger.warning(f"[MemoryBridge] 长期记忆未初始化，无法获取用户 {user_id} 的画像")
            return {
                "user_id": user_id,
                "total_memories": 0,
                "semantic_memories": [],
                "episodic_memories": [],
                "procedural_memories": [],
                "has_vector_memory": False,
            }
        
        # 获取用户的所有记忆
        all_memories = ltm.get_all(user_id=user_id)
        logger.info(f"[MemoryBridge] 用户 {user_id} 的记忆数量: {len(all_memories)}")
        
        # 分类整理
        semantic_memories = []
        episodic_memories = []
        
        for mem in all_memories:
            memory_type = mem.get("memory_type", "")
            content = mem.get("content", "")
            
            if memory_type == "semantic":
                semantic_memories.append({
                    "content": content,
                    "importance": mem.get("importance", 0),
                    "keywords": mem.get("keywords", []),
                })
            elif memory_type == "episodic":
                episodic_memories.append({
                    "content": content,
                    "importance": mem.get("importance", 0),
                    "keywords": mem.get("keywords", []),
                })
        
        return {
            "user_id": user_id,
            "total_memories": len(all_memories),
            "semantic_memories": semantic_memories[:10],  # 最近10条语义记忆
            "episodic_memories": episodic_memories[:5],  # 最近5条情景记忆
            "has_vector_memory": True,  # 标记使用向量化存储
        }
    
    # ============================================================
    # 3. 状态持久化对接
    # ============================================================
    
    def save_task_state(
        self,
        task_id: str,
        state_data: Dict[str, Any],
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        保存任务执行状态
        
        支持断点恢复。
        
        Args:
            task_id: 任务ID
            state_data: 状态数据
            force: 是否强制保存
        
        Returns:
            保存的状态信息
        """
        sm = self._ensure_state_manager()
        if not sm:
            return {"error": "状态管理器未初始化"}
        
        task_state = sm.save_state(
            task_id=task_id,
            state_data=state_data,
            force=force,
        )
        
        self._stats["states_saved"] += 1
        
        # 记录追踪
        tracer = self._ensure_tracer()
        if tracer:
            tracer.log(
                "task_state_saved",
                level="debug",
                data={"task_id": task_id, "force": force},
            )
        
        return {
            "task_id": task_state.task_id,
            "updated_at": task_state.updated_at,
            "last_checkpoint": task_state.last_checkpoint,
        }
    
    def load_task_state(
        self,
        task_id: str,
        version: int = -1,
    ) -> Optional[Dict[str, Any]]:
        """
        加载任务状态（用于断点恢复）
        
        Args:
            task_id: 任务ID
            version: 版本号（-1表示最新）
        
        Returns:
            任务状态或None
        """
        sm = self._ensure_state_manager()
        if not sm:
            return None
        
        sm.reload()
        
        task_state = sm.load_state(task_id=task_id, version=version)
        
        if task_state:
            return task_state.model_dump()
        
        return None
    
    def get_task_history(self, task_id: str) -> List[Dict[str, Any]]:
        """
        获取任务状态历史
        
        Args:
            task_id: 任务ID
        
        Returns:
            状态历史列表
        """
        sm = self._ensure_state_manager()
        if not sm:
            return []
        
        return sm.get_state_history(task_id=task_id)
    
    def list_tasks(
        self,
        limit: int = 20,
        status_filter: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        列出最近的任务（按更新时间倒序）
        
        Args:
            limit: 返回条数上限
            status_filter: 状态过滤（可选）
            user_id: 用户ID过滤（可选）
        
        Returns:
            任务列表
        """
        sm = self._ensure_state_manager()
        if not sm:
            return []
        
        tasks = sm.list_tasks(status_filter=status_filter, user_id=user_id)
        return tasks[:limit]
    
    def delete_task_state(self, task_id: str):
        """
        删除任务状态
        
        Args:
            task_id: 任务ID
        """
        sm = self._ensure_state_manager()
        if sm:
            sm.delete_states(task_id=task_id)
    
    # ============================================================
    # 4. 追踪系统对接
    # ============================================================
    
    def start_trace(
        self,
        name: str,
        **kwargs,
    ) -> Optional[Any]:
        """
        开始追踪跨度
        
        Args:
            name: 追踪名称
            **kwargs: 额外参数
        
        Returns:
            追踪跨度对象
        """
        tracer = self._ensure_tracer()
        if not tracer:
            return None
        
        return tracer.start_span(name, **kwargs)
    
    def end_trace(
        self,
        span: Any,
        result: Optional[Any] = None,
    ):
        """
        结束追踪跨度
        
        Args:
            span: 追踪跨度
            result: 执行结果
        """
        if span:
            span.complete(result)
    
    def log_trace(
        self,
        message: str,
        level: str = "info",
        data: Optional[Dict[str, Any]] = None,
    ):
        """
        记录追踪日志
        
        Args:
            message: 日志消息
            level: 日志级别
            data: 日志数据
        """
        tracer = self._ensure_tracer()
        if tracer:
            tracer.log(message, level=level, data=data)
    
    # ============================================================
    # 便捷方法：Agent完整执行流程
    # ============================================================
    
    def on_agent_start(
        self,
        session_id: str,
        user_id: str,
        agent_name: str,
        task: str,
    ) -> Dict[str, Any]:
        """
        Agent开始执行时调用（初始化上下文）
        
        Args:
            session_id: 会话ID
            user_id: 用户ID
            agent_name: Agent名称
            task: 任务描述
        
        Returns:
            执行上下文信息
        """
        # 获取对话历史
        context = self.get_chat_context(session_id=session_id)
        
        # 获取相似经验
        experiences = self.search_similar_experiences(
            task=task,
            user_id=user_id,
            limit=3,
        )
        
        # 获取用户画像
        user_profile = self.get_user_profile(user_id=user_id)
        
        # 记录追踪
        tracer = self._ensure_tracer()
        if tracer:
            tracer.log(
                "agent_start",
                level="info",
                data={
                    "agent": agent_name,
                    "task": task[:100],
                    "context_messages": len(context),
                    "experiences_found": len(experiences),
                },
            )
        
        return {
            "session_id": session_id,
            "user_id": user_id,
            "context": context,
            "experiences": experiences,
            "user_profile": user_profile,
        }
    
    def on_agent_complete(
        self,
        session_id: str,
        user_id: str,
        agent_name: str,
        task: str,
        success: bool,
        result: str,
        task_type: str = "unknown",
        tools_used: Optional[List[str]] = None,
        lesson: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Agent完成执行时调用（保存结果和经验）
        
        Args:
            session_id: 会话ID
            user_id: 用户ID
            agent_name: Agent名称
            task: 任务描述
            success: 是否成功
            result: 执行结果
            task_type: 任务类型
            tools_used: 使用的工具
            lesson: 经验教训
        
        Returns:
            保存结果
        """
        # 保存对话消息
        self.add_chat_message(
            session_id=session_id,
            role="assistant",
            content=result,
            metadata={
                "agent": agent_name,
                "success": success,
                "task_type": task_type,
            },
        )
        
        # 记录经验（情景记忆）
        experience_info = self.record_experience(
            user_id=user_id,
            task_type=task_type,
            task=task,
            success=success,
            result=result,
            lesson=lesson,
            tools_used=tools_used,
            metadata={
                "agent": agent_name,
                "session_id": session_id,
            },
        )
        
        # 记录追踪
        tracer = self._ensure_tracer()
        if tracer:
            tracer.log(
                "agent_complete",
                level="info",
                data={
                    "agent": agent_name,
                    "success": success,
                    "task_type": task_type,
                    "tools_used": tools_used,
                },
            )
        
        return {
            "experience_saved": True,
            "experience_id": experience_info.get("id"),
            "message_saved": True,
        }
    
    # ============================================================
    # 统计与管理
    # ============================================================
    
    def get_stats(self) -> Dict[str, Any]:
        """获取桥接层统计信息"""
        return {
            **self._stats,
            "storage_dir": self._storage_dir,
            "subsystems": {
                "short_term": self._short_term is not None,
                "long_term": self._long_term is not None,
                "state_manager": self._state_manager is not None,
                "tracer": self._tracer is not None,
            },
        }
    
    def clear_all(self, user_id: Optional[str] = None):
        """
        清除所有记忆
        
        Args:
            user_id: 用户ID（可选，只清除指定用户）
        """
        # 清除长期记忆（向量化）
        ltm = self._ensure_long_term()
        if ltm:
            if user_id:
                ltm.clear_user(user_id)
            else:
                for uid in list(ltm._metadata.keys()):
                    ltm.clear_user(uid)
        
        # 清除短期记忆
        stm = self._ensure_short_term()
        if stm:
            if user_id:
                stm.clear(session_id=user_id)
            else:
                stm.clear_all()
        
        # 清除状态持久化
        sm = self._ensure_state_manager()
        if sm:
            if user_id:
                sm.delete_task(task_id=user_id)
            else:
                sm.clear_all_states()
        
        # 重置统计
        self._stats = {
            "messages_saved": 0,
            "memories_stored": 0,
            "experiences_recorded": 0,
            "states_saved": 0,
        }
    
    def __repr__(self) -> str:
        return (
            f"<MemoryBridge "
            f"messages={self._stats['messages_saved']}, "
            f"memories={self._stats['memories_stored']}, "
            f"experiences={self._stats['experiences_recorded']}>"
        )
