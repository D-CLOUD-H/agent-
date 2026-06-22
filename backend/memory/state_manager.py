"""
状态持久化模块
==============

实现 Agent 任务状态的持久化存储，支持断点续传功能。

核心功能：
1. 任务状态保存：每步执行后自动保存状态快照
2. 任务状态加载：从持久化存储加载任务状态
3. 断点恢复：从中断点继续执行任务
4. 任务管理：列出、删除、清理历史任务

与追踪系统的区别：
- 追踪系统：记录"发生了什么"（事件日志流）
- 状态持久化：记录"现在在哪"（完整状态快照）

使用示例：
    manager = TaskStateManager(storage_path="task_states.json")
    
    # 保存任务状态
    manager.save_state("task_123", agent_state)
    
    # 加载任务状态
    state = manager.load_state("task_123")
    
    # 恢复任务执行
    agent = PlanExecuteAgent(state_manager=manager)
    result = await agent.resume("task_123")
"""

import os
import json
import time
import uuid
import hashlib
from typing import List, Dict, Any, Optional, Literal
from collections import defaultdict
from datetime import datetime, timedelta

from pydantic import BaseModel, Field


class TaskState(BaseModel):
    """
    任务状态数据模型
    
    完整保存 Agent 任务的当前状态，用于断点恢复。
    """
    task_id: str = Field(description="任务唯一ID")
    user_id: str = Field(default="anonymous", description="用户ID")
    goal: str = Field(description="任务目标")
    status: Literal[
        "pending", "planning", "executing", "reflecting",
        "paused", "completed", "failed", "resumed"
    ] = Field(default="pending", description="任务状态")
    
    # === 执行进度 ===
    current_step: int = Field(default=0, description="当前执行到第几步")
    total_steps: int = Field(default=0, description="总步骤数")
    iteration: int = Field(default=0, description="当前迭代次数")
    max_iterations: int = Field(default=10, description="最大迭代次数")
    
    # === 执行统计 ===
    duration: float = Field(default=0.0, description="执行时长（秒）")
    total_tokens: int = Field(default=0, description="总 token 使用量")
    
    # === 计划与子任务 ===
    plan: List[Dict[str, Any]] = Field(default_factory=list, description="执行计划")
    completed_steps: List[Dict[str, Any]] = Field(default_factory=list, description="已完成的步骤")
    pending_steps: List[Dict[str, Any]] = Field(default_factory=list, description="待执行的步骤")
    failed_steps: List[Dict[str, Any]] = Field(default_factory=list, description="失败的步骤")
    
    # === 执行结果 ===
    results: Dict[str, Any] = Field(default_factory=dict, description="各步骤执行结果")
    tool_calls_history: List[Dict[str, Any]] = Field(default_factory=list, description="工具调用历史")
    
    # === 对话上下文 ===
    context: List[Dict[str, Any]] = Field(default_factory=list, description="对话历史")
    reflections: List[Dict[str, Any]] = Field(default_factory=list, description="反思记录")
    
    # === 追踪信息 ===
    trace: List[Dict[str, Any]] = Field(default_factory=list, description="执行轨迹")
    
    # === 最终输出 ===
    final_response: Optional[str] = Field(default=None, description="最终响应")
    
    # === 时间戳 ===
    created_at: float = Field(default_factory=time.time, description="任务创建时间")
    updated_at: float = Field(default_factory=time.time, description="最后更新时间")
    last_checkpoint: float = Field(default_factory=time.time, description="最后检查点时间")
    
    # === 错误信息 ===
    error_message: Optional[str] = Field(default=None, description="错误信息")
    stack_trace: Optional[str] = Field(default=None, description="错误堆栈")
    
    # === 配置 ===
    metadata: Dict[str, Any] = Field(default_factory=dict, description="额外元数据")
    
    # === Agent 信息 ===
    agent_name: Optional[str] = Field(default=None, description="执行 Agent 名称")
    agent_used: Optional[str] = Field(default=None, description="使用的 Agent")


class TaskStateManager:
    """
    任务状态管理器
    
    负责持久化和恢复 Agent 任务状态。
    
    存储模式：
    1. 内存模式（默认）：运行时存储，进程结束丢失
    2. 文件模式：JSON 文件持久化，支持断点恢复
    """

    def __init__(
        self,
        storage_path: Optional[str] = None,
        auto_save: bool = True,
        save_interval: float = 5.0,
        max_states_per_task: int = 10,
        default_expiry_days: Optional[int] = 30,
    ):
        """
        初始化任务状态管理器
        
        Args:
            storage_path: JSON 文件路径（可选）
            auto_save: 是否自动保存检查点
            save_interval: 自动保存间隔（秒）
            max_states_per_task: 每个任务最多保存的状态数
            default_expiry_days: 默认过期天数
        """
        self._storage_path = storage_path
        self._auto_save = auto_save
        self._save_interval = save_interval
        self._max_states_per_task = max_states_per_task
        self._default_expiry_days = default_expiry_days
        
        self._states: Dict[str, List[TaskState]] = defaultdict(list)
        self._current_states: Dict[str, TaskState] = {}
        self._last_save_time: Dict[str, float] = {}
        
        if storage_path and os.path.exists(storage_path):
            self._load_from_file()

    def save_state(
        self,
        task_id: str,
        state_data: Dict[str, Any],
        force: bool = False,
    ) -> TaskState:
        """
        保存任务状态（创建新的状态快照）
        
        Args:
            task_id: 任务ID
            state_data: 状态数据字典（可以是增量更新）
            force: 是否强制保存（忽略间隔限制）
        
        Returns:
            保存的 TaskState 对象
        """
        now = time.time()
        
        if not force and self._auto_save:
            last_save = self._last_save_time.get(task_id, 0)
            if now - last_save < self._save_interval:
                return self._current_states.get(task_id)
        
        existing_state = self._current_states.get(task_id)
        
        if existing_state:
            merged_data = existing_state.model_dump()
            merged_data.update(state_data)
            merged_data["updated_at"] = now
            merged_data["last_checkpoint"] = now
        else:
            merged_data = {
                "task_id": task_id,
                "updated_at": now,
                "last_checkpoint": now,
                **state_data,
            }
        
        task_state = TaskState(**merged_data)
        
        self._current_states[task_id] = task_state
        
        if task_id not in self._states:
            self._states[task_id] = []
        
        self._states[task_id].append(task_state)
        
        if len(self._states[task_id]) > self._max_states_per_task:
            self._states[task_id] = self._states[task_id][-self._max_states_per_task:]
        
        self._last_save_time[task_id] = now
        self._save_to_file()
        
        return task_state

    def load_state(self, task_id: str, version: int = -1) -> Optional[TaskState]:
        """
        加载任务状态
        
        Args:
            task_id: 任务ID
            version: 版本号（-1 表示最新版本）
        
        Returns:
            TaskState 对象或 None
        """
        states = self._states.get(task_id, [])
        if not states:
            if task_id in self._current_states and version == -1:       #如果任务不存在，返回当前的版本
                return self._current_states[task_id]
            return None
        
        if version == -1 or version >= len(states):     #如果超出预期获得最新版本
            return states[-1]
        
        if version < 0:
            version = max(0, len(states) + version)     #负责可能的回退版本
        
        return states[version]

    def get_latest_state(self, task_id: str) -> Optional[TaskState]:
        """获取任务的最新状态"""
        return self.load_state(task_id, version=-1)

    def get_all_versions(self, task_id: str) -> List[TaskState]:
        """获取任务的所有版本状态"""
        return self._states.get(task_id, [])

    def list_tasks(
        self,
        status_filter: Optional[str] = None,
        user_id: Optional[str] = None,
        include_expired: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        列出所有任务
        
        Args:
            status_filter: 状态过滤
            user_id: 用户ID过滤
            include_expired: 是否包含过期任务
        
        Returns:
            任务列表
        """
        self.reload()
        
        tasks = []
        
        for task_id, states in self._states.items():
            if not states:
                continue
            
            latest = states[-1]
            
            if status_filter and latest.status != status_filter:
                continue
            
            if user_id and latest.user_id != user_id:
                continue
            
            if not include_expired and self._is_expired(latest):
                continue
            
            tasks.append({
                "task_id": task_id,
                "user_id": latest.user_id,
                "goal": latest.goal,
                "status": latest.status,
                "current_step": latest.current_step,
                "total_steps": latest.total_steps,
                "updated_at": latest.updated_at,
                "version_count": len(states),
            })
        
        tasks.sort(key=lambda x: x["updated_at"], reverse=True)
        return tasks

    def delete_task(self, task_id: str, keep_latest: bool = False) -> bool:
        """
        删除任务状态
        
        Args:
            task_id: 任务ID
            keep_latest: 是否保留最新状态
        
        Returns:
            是否删除成功
        """
        if task_id not in self._states:                         #当前状态索引当中存在一个状态，但是它还暂时没有被存放到状态列表中（可能的异常）
            return False
        
        if keep_latest and self._states[task_id]:
            self._states[task_id] = [self._states[task_id][-1]]
        else:
            del self._states[task_id]
        
        if task_id in self._current_states:
            del self._current_states[task_id]
        
        if task_id in self._last_save_time:
            del self._last_save_time[task_id]
        
        self._save_to_file()
        return True

    def clear_completed(self, keep_latest: bool = False) -> int:
        """
        清理已完成的任务
        
        Args:
            keep_latest: 是否保留最新状态快照（用于历史查看）
        
        Returns:
            清理的任务数量
        """
        cleaned = 0
        for task_id in list(self._states.keys()):           #防止在遍历过程中删除任务时，字典大小变化导致的异常
            if self._states[task_id]:
                latest = self._states[task_id][-1]
                if latest.status in ["completed", "failed"]:
                    self.delete_task(task_id, keep_latest=keep_latest)
                    cleaned += 1
        return cleaned

    def cleanup_expired(self) -> int:
        """清理过期任务，返回清理数量"""
        cleaned = 0
        for task_id in list(self._states.keys()):
            if self._states[task_id]:
                latest = self._states[task_id][-1]
                if self._is_expired(latest):
                    self.delete_task(task_id)
                    cleaned += 1
        return cleaned

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        all_states = []
        for states in self._states.values():
            all_states.extend(states)
        
        active_states = []
        for states in self._states.values():
            if states:
                active_states.append(states[-1])
        
        status_counts = defaultdict(int)
        for state in active_states:
            status_counts[state.status] += 1
        
        return {
            "total_tasks": len(self._states),
            "total_states": len(all_states),
            "active_tasks": len(active_states),
            "by_status": dict(status_counts),
            "users": len(set(s.user_id for s in active_states)),
            "storage_used": self._estimate_storage_size(),
        }

    def create_task(
        self,
        goal: str,
        user_id: str = "anonymous",
        max_iterations: int = 10,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TaskState:
        """
        创建新任务
        
        Args:
            goal: 任务目标
            user_id: 用户ID
            max_iterations: 最大迭代次数
            metadata: 额外元数据
        
        Returns:
            初始 TaskState
        """
        task_id = str(uuid.uuid4())
        
        state = TaskState(
            task_id=task_id,
            user_id=user_id,
            goal=goal,
            status="pending",
            max_iterations=max_iterations,
            metadata=metadata or {},
        )
        
        self._states[task_id] = [state]
        self._current_states[task_id] = state
        self._save_to_file()
        
        return state

    def update_task_status(
        self,
        task_id: str,
        status: str,
        current_step: Optional[int] = None,
        final_response: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> Optional[TaskState]:
        """
        更新任务状态
        
        Args:
            task_id: 任务ID
            status: 新状态
            current_step: 当前步骤
            final_response: 最终响应
            error_message: 错误信息
        
        Returns:
            更新后的 TaskState
        """
        state = self.get_latest_state(task_id)
        if not state:
            return None
        
        update_data = {
            "status": status,
        }
        
        if current_step is not None:
            update_data["current_step"] = current_step
        
        if final_response is not None:
            update_data["final_response"] = final_response
        
        if error_message is not None:
            update_data["error_message"] = error_message
        
        return self.save_state(task_id, update_data, force=True)

    def append_step_result(
        self,
        task_id: str,
        step_id: str,
        result: str,
        success: bool = True,
    ) -> Optional[TaskState]:
        """
        追加步骤执行结果
        
        Args:
            task_id: 任务ID
            step_id: 步骤ID
            result: 执行结果
            success: 是否成功
        
        Returns:
            更新后的 TaskState
        """
        state = self.get_latest_state(task_id)
        if not state:
            return None
        
        completed_steps = state.completed_steps.copy()      #复制完成的步骤列表，避免直接修改原列表
        completed_steps.append({
            "step_id": step_id,
            "result": result,
            "success": success,
            "timestamp": time.time(),
        })
        
        results = state.results.copy()     
        results[step_id] = result
        
        status = state.status
        if not success:
            failed_steps = state.failed_steps.copy()
            failed_steps.append({"step_id": step_id, "error": result})
            status = "failed"
            update_data = {
                "completed_steps": completed_steps,
                "results": results,
                "failed_steps": failed_steps,
                "status": status,
            }
        else:
            update_data = {
                "completed_steps": completed_steps,
                "results": results,
            }
        
        return self.save_state(task_id, update_data, force=True)

    def append_tool_call(
        self,
        task_id: str,
        tool_name: str,
        args: Dict[str, Any],
        result: Any,
        duration_ms: Optional[float] = None,
    ) -> Optional[TaskState]:
        """
        追加工具调用记录
        
        Args:
            task_id: 任务ID
            tool_name: 工具名称
            args: 工具参数
            result: 工具结果
            duration_ms: 执行时长
        
        Returns:
            更新后的 TaskState
        """
        state = self.get_latest_state(task_id)
        if not state:
            return None
        
        tool_calls = state.tool_calls_history.copy()
        tool_calls.append({
            "tool_name": tool_name,
            "args": args,
            "result": result,
            "duration_ms": duration_ms,
            "timestamp": time.time(),
        })
        
        return self.save_state(
            task_id,
            {"tool_calls_history": tool_calls},
            force=True,
        )

    def append_trace_event(
        self,
        task_id: str,
        trace_event: Dict[str, Any],
    ) -> Optional[TaskState]:
        """
        追加追踪事件
        
        Args:
            task_id: 任务ID
            trace_event: 追踪事件
        
        Returns:
            更新后的 TaskState
        """
        state = self.get_latest_state(task_id)
        if not state:
            return None
        
        trace = state.trace.copy()
        trace.append({
            **trace_event,
            "timestamp": time.time(),
        })
        
        return self.save_state(
            task_id,
            {"trace": trace},
            force=True,
        )

    def _is_expired(self, state: TaskState) -> bool:
        """检查任务是否过期"""
        if not self._default_expiry_days:
            return False
        
        expiry_time = state.updated_at + (self._default_expiry_days * 86400)
        return time.time() > expiry_time

    def _estimate_storage_size(self) -> int:
        """估算存储大小（字节）"""
        total_size = 0
        for states in self._states.values():
            for state in states:
                total_size += len(state.model_dump_json().encode())
        return total_size

    def _save_to_file(self):
        """保存到 JSON 文件"""
        if not self._storage_path:
            return
        
        try:
            data = {
                task_id: [state.model_dump() for state in states]
                for task_id, states in self._states.items()
            }
            
            os.makedirs(os.path.dirname(self._storage_path) or ".", exist_ok=True)
            
            with open(self._storage_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                
        except Exception:
            pass

    def _load_from_file(self):
        """从 JSON 文件加载"""
        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for task_id, states_data in data.items():
                self._states[task_id] = [
                    TaskState(**state_data) for state_data in states_data
                ]
                
                if self._states[task_id]:
                    self._current_states[task_id] = self._states[task_id][-1]
                    self._last_save_time[task_id] = self._states[task_id][-1].updated_at
                    
        except Exception:
            pass

    def reload(self):
        """
        从文件重新加载所有状态（解决多实例同步问题）
        
        当存在多个 TaskStateManager 实例时（如 API 层的单例和
        Agent 执行时创建的实例），此方法用于从共享文件重新同步最新状态。
        """
        if not self._storage_path or not os.path.exists(self._storage_path):
            return
        
        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for task_id, states_data in data.items():
                self._states[task_id] = [
                    TaskState(**state_data) for state_data in states_data
                ]
                
                if self._states[task_id]:
                    self._current_states[task_id] = self._states[task_id][-1]
                    self._last_save_time[task_id] = self._states[task_id][-1].updated_at
        except Exception:
            pass
