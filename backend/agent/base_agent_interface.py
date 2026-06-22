"""
统一Agent接口 (BaseExpertAgent)
================================

本模块仅定义所有专家Agent必须遵循的统一接口规范。
具体的追踪、状态管理等功能委托给现有系统实现。

设计原则：
1. 轻量：只定义接口规范，不实现具体功能
2. 非侵入式：不修改原有Agent代码，仅通过适配器包装
3. 单一职责：基类只负责接口定义，不包含业务逻辑

核心方法（强制实现）：
- can_handle(task: str) -> bool: 判断是否能处理指定任务
- execute(task_data: Dict) -> Dict: 执行任务的统一入口
- get_info() -> Dict: 获取Agent的能力和状态信息

数据结构（辅助工具）：
- TaskData: 统一输入数据结构
- ResultData: 统一输出数据结构

使用示例：
    # 适配器模式包装现有Agent
    class KnowledgeReActAgent(BaseExpertAgent):
        def __init__(self, ...):
            self._agent = existing_agent  # 现有agent代码
        
        def can_handle(self, task: str) -> bool:
            return any(kw in task for kw in ["知识", "问答"])
        
        async def execute(self, task_data: Dict) -> Dict:
            result = await self._agent.chat(task_data["description"])
            return ResultData.create(success=True, result=result)
        
        def get_info(self) -> Dict:
            return {"name": "knowledge_agent", "capabilities": ["知识问答"]}
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, AsyncIterator
from enum import Enum


class AgentStatus(str, Enum):
    """Agent状态枚举（用于类型提示，具体状态管理委托给现有系统）"""
    IDLE = "idle"
    BUSY = "busy"
    ERROR = "error"
    OFFLINE = "offline"


class TaskPriority(str, Enum):
    """任务优先级枚举"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskData:
    """
    统一输入数据结构
    
    所有Agent的execute方法都接收此结构。
    具体的上下文管理委托给现有记忆系统。
    """
    
    @staticmethod
    def create(
        description: str,
        task_id: Optional[str] = None,
        context: Optional[List[Dict[str, Any]]] = None,
        user_id: str = "anonymous",
        session_id: Optional[str] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        创建任务数据
        
        Args:
            description: 任务描述（必填）
            task_id: 任务唯一ID（可选，自动生成）
            context: 上下文信息（可选）
            user_id: 用户ID
            session_id: 会话ID（用于跨Agent上下文共享）
            priority: 任务优先级
            metadata: 额外元数据
        
        Returns:
            统一格式的任务数据字典
        """
        import uuid
        
        return {
            "task_id": task_id or str(uuid.uuid4()),
            "description": description,
            "context": context or [],
            "user_id": user_id,
            "session_id": session_id,
            "priority": priority.value,
            "metadata": metadata or {},
        }


class ResultData:
    """
    统一输出数据结构
    
    所有Agent的execute方法都返回此结构。
    追踪功能委托给现有tracers.py。
    """
    
    @staticmethod
    def create(
        success: bool,
        result: str = "",
        error: Optional[str] = None,
        trace: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        创建执行结果（统一格式）
        
        Args:
            success: 是否成功
            result: 执行结果文本
            error: 错误信息（失败时必填）
            trace: 执行轨迹（由现有追踪系统生成）
            metadata: 额外数据（成功和失败都返回）
        
        Returns:
            统一格式的执行结果
        """
        return {
            "success": success,
            "result": result,
            "error": error,
            "trace": trace or [],
            "metadata": metadata or {},
        }
    
    @staticmethod
    def create_success(
        result: str,
        trace: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """创建成功结果的便捷方法"""
        return ResultData.create(
            success=True,
            result=result,
            trace=trace,
            metadata=metadata,
        )
    
    @staticmethod
    def create_failure(
        error: str,
        result: Optional[str] = None,
        trace: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """创建失败结果的便捷方法"""
        return ResultData.create(
            success=False,
            result=result or "",
            error=error,
            trace=trace,
            metadata=metadata,
        )
    
    @staticmethod
    def create_stream_event(event_type: str, **kwargs) -> Dict[str, Any]:
        """
        创建流式响应事件（通用方法）
        
        Args:
            event_type: 事件类型（start/content/end/error）
            **kwargs: 事件特定参数
        
        Returns:
            流式事件字典
        """
        return {"type": event_type, **kwargs}


class BaseExpertAgent(ABC):
    """
    统一专家Agent抽象基类（轻量级接口定义）
    
    只定义接口规范，不包含追踪、状态管理等实现。
    具体功能委托给现有系统：
    - 追踪 -> backend/observability/tracers.py
    - 状态 -> backend/state.py, backend/memory/state_manager.py
    - 记忆 -> backend/memory/short_term.py, long_term.py
    
    强制实现的3个核心方法：
    1. can_handle(task: str) -> bool: 判断是否能处理任务
    2. execute(task_data: Dict) -> Dict: 执行任务
    3. get_info() -> Dict: 获取Agent信息
    
    使用方式（适配器模式）：
        class MyAgentAdapter(BaseExpertAgent):
            def __init__(self, existing_agent):
                self._agent = existing_agent  # 包装现有Agent
            
            def can_handle(self, task: str) -> bool:
                return "关键字" in task
            
            async def execute(self, task_data: Dict) -> Dict:
                # 调用现有Agent，返回统一格式结果
                result = await self._agent.process(task_data["description"])
                return ResultData.create_success(result=result)
            
            def get_info(self) -> Dict:
                return {"name": "my_agent", "capabilities": ["..."]}
    """
    
    @abstractmethod
    def can_handle(self, task: str) -> bool:
        """
        判断当前Agent是否能处理指定任务
        
        Args:
            task: 任务描述文本
        
        Returns:
            bool: 是否能处理该任务
        
        实现建议：
        - 基于能力关键词匹配
        - 基于任务类型/复杂度判断
        - 结合历史执行成功率
        """
        pass
    
    @abstractmethod
    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行任务
        
        Args:
            task_data: 统一格式的任务数据（TaskData.create创建）
        
        Returns:
            Dict[str, Any]: 统一格式的执行结果（ResultData.create创建）
        
        注意：
        - 追踪功能委托给现有tracers.py
        - 状态更新委托给现有state.py
        - 记忆管理委托给现有memory模块
        """
        pass
    
    @abstractmethod
    def get_info(self) -> Dict[str, Any]:
        """
        获取Agent的能力和状态信息
        
        Returns:
            Dict[str, Any]: Agent信息，建议包含：
                - name: Agent名称
                - capabilities: 能力列表
                - description: 功能描述
                - status: 当前状态（可选，建议用AgentStatus枚举）
        """
        pass
    
    async def execute_stream(
        self, 
        task_data: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        流式执行任务（可选重写）
        
        默认实现：调用execute方法，包装为流式响应。
        具体流式输出逻辑由各Agent根据自身需求实现。
        
        Args:
            task_data: 任务数据
        
        Yields:
            Dict[str, Any]: 流式事件（ResultData.create_stream_event创建）
        """
        task_id = task_data.get("task_id", "unknown")
        
        yield ResultData.create_stream_event("start", task_id=task_id)
        
        try:
            result = await self.execute(task_data)
            
            if result.get("success"):
                result_content = result.get("result", "")
                chunk_size = 100
                for i in range(0, len(result_content), chunk_size):
                    yield ResultData.create_stream_event(
                        "content", 
                        content=result_content[i:i + chunk_size]
                    )
            
            yield ResultData.create_stream_event("end", data=result)
            
        except Exception as e:
            yield ResultData.create_stream_event("error", error=str(e))
