"""
KnowledgeReActAgent 适配器
==========================

本适配器将 agent.py 的 ReAct 模式 Agent 包装为符合统一接口的专家Agent。

设计原则：
1. 非侵入式：不修改 agent.py 的任何代码
2. 适配器模式：包装现有功能，实现统一接口
3. 保留特性：保留原有的流式输出、RAG检索、工具日志等功能
4. 统一追踪：集成 Tracer 系统，从追踪中提取用户可读摘要

使用示例：
    from backend.agent.adapters import KnowledgeReActAgent
    
    agent = KnowledgeReActAgent()
    result = await agent.execute(TaskData.create(description="什么是RAG?"))
    print(result["result"])
"""

import sys
import os
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from typing import Dict, List, Any, Optional, AsyncIterator

from ..base_agent_interface import BaseExpertAgent, TaskData, ResultData


class KnowledgeReActAgent(BaseExpertAgent):
    """
    知识库问答 Agent（ReAct 模式适配器）
    
    包装 agent.py 的核心功能，提供统一的调用接口。
    适用于知识问答、RAG检索、术语解释等场景。
    
    能力：
    - 知识库检索（RAG混合检索）
    - 数学计算
    - 天气查询
    - 代码解释器
    - 文件读取
    """
    
    # 能处理的任务关键词
    _KNOWLEDGE_KEYWORDS = [
        "知识", "问答", "RAG", "检索", "文档", "条款",
        "什么是", "是什么", "如何", "怎么", "为什么",
        "解释", "说明", "介绍", "查询", "搜索",
        "法律", "合同", "规则", "规定", "政策",
    ]
    
    _CALCULATION_KEYWORDS = [
        "计算", "换算", "百分比", "违约金", "金额",
        "统计", "求和", "平均", "最大", "最小",
    ]
    
    _WEATHER_KEYWORDS = [
        "天气", "温度", "气温", "下雨", "下雪",
        " forecast", "weather", "气温",
    ]
    
    def __init__(self):
        """
        初始化适配器
        
        延迟导入 agent.py 的组件，避免启动时加载所有依赖。
        """
        self._agent = None
        self._model = None
        self._storage = None
        self._initialized = False
        self._status = "idle"
        self._execution_count = 0
        self._success_count = 0
        self._total_duration = 0.0
    
    def _ensure_initialized(self) -> bool:
        """
        确保底层 Agent 已初始化
        
        Returns:
            bool: 是否已初始化
        """
        if self._initialized:
            return True
        
        try:
            from backend.react_agent import agent, model, storage
            
            self._agent = agent
            self._model = model
            self._storage = storage
            self._initialized = True
            return True
        except ImportError as e:
            print(f"KnowledgeReActAgent 初始化失败: {e}")
            return False
        except Exception as e:
            print(f"KnowledgeReActAgent 初始化异常: {e}")
            return False
    
    def can_handle(self, task: str) -> bool:
        """
        判断是否能处理指定任务
        
        Args:
            task: 任务描述文本
        
        Returns:
            bool: 是否能处理（关键词匹配）
        """
        task_lower = task.lower()
        
        # 检查知识类关键词
        if any(kw in task_lower for kw in self._KNOWLEDGE_KEYWORDS):
            return True
        
        # 检查计算类关键词
        if any(kw in task_lower for kw in self._CALCULATION_KEYWORDS):
            return True
        
        # 检查天气类关键词
        if any(kw in task_lower for kw in self._WEATHER_KEYWORDS):
            return True
        
        # 默认返回 False，让其他 Agent 处理
        return False
    
    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行知识问答任务
        
        Args:
            task_data: 统一格式的任务数据
        
        Returns:
            Dict: 统一格式的执行结果
        """
        if not self._ensure_initialized():
            return ResultData.create_failure(
                error="Agent 未初始化，请检查依赖是否安装",
                result="",
                metadata={},
            )
        
        self._status = "busy"
        start_time = time.time()
        description = task_data.get("description", "")
        user_id = task_data.get("user_id", "default_user")
        session_id = task_data.get("session_id", "default_session")
        context = task_data.get("context", [])
        task_id = task_data.get("task_id") or session_id or f"task_{int(time.time() * 1000)}"
        
        self._save_task_state(task_id, user_id, description, "executing", 0, 0, None)
        
        try:
            from backend.observability.tracer import tracer, LogType
            
            with tracer.trace("knowledge_agent_execute", agent_name="knowledge_react_agent") as span:
                tracer.log(
                    "task_started",
                    level="info",
                    log_type=LogType.TASK_STARTED.value,
                    data={"task": description, "user_id": user_id},
                )
                
                from backend.react_agent import chat_with_agent
                import asyncio
                
                result = await asyncio.to_thread(
                    chat_with_agent,
                    user_text=description,
                    user_id=user_id,
                    session_id=session_id,
                    context=context,
                )
                
                tool_calls = result.get("tool_calls", [])
                if tool_calls:
                    tracer.log(
                        "tool_calls",
                        level="info",
                        log_type=LogType.TOOL_CALL.value,
                        data={"tools_used": [tc.get("name", "") for tc in tool_calls]},
                    )
                
                tracer.log(
                    "task_completed",
                    level="info",
                    log_type=LogType.TASK_COMPLETED.value,
                )
                span.complete(result)
                
                self._save_task_state(task_id, user_id, description, "completed", 1, 1, 0)
                self._status = "idle"
                self._execution_count += 1
                self._success_count += 1
                self._total_duration += time.time() - start_time
                
                trace_summary = self._extract_trace_summary(span)
                
                self._execution_count += 1
                self._success_count += 1
                self._total_duration += time.time() - start_time
                self._status = "idle"
                
                return ResultData.create_success(
                    result=result.get("response", ""),
                    trace=trace_summary,
                    metadata={
                        "rag_trace": result.get("rag_trace"),
                        "tool_calls": tool_calls,
                        "agent_type": "react",
                        "trace_id": span.trace_id,
                    },
                )
            
        except Exception as e:
            from backend.observability.tracer import tracer
            
            tracer.log(
                "execution_error",
                level="error",
                log_type=LogType.AGENT_ERROR.value,
                data={"error": str(e)},
            )
            
            self._execution_count += 1
            self._total_duration += time.time() - start_time
            self._status = "idle"
            
            return ResultData.create_failure(
                error=f"执行失败: {str(e)}",
                result="",
                metadata={
                    "agent_type": "react",
                    "error_detail": str(e),
                },
            )
    
    def _save_task_state(self, task_id, user_id, goal, status, current_step, total_steps, progress):
        try:
            from backend.agent.memory_bridge import MemoryBridge
            bridge = MemoryBridge()
            bridge.save_task_state(
                task_id=task_id,
                state_data={
                    "goal": goal,
                    "status": status,
                    "user_id": user_id,
                    "current_step": current_step,
                    "total_steps": total_steps,
                    "progress": progress,
                    "agent_name": "knowledge_react_agent",
                },
            )
        except Exception as e:
            print(f"[Memory] 保存任务状态失败: {e}")
    
    def _extract_trace_summary(self, span) -> List[Dict[str, Any]]:
        """
        从 Tracer 跨度中提取用户可读的执行摘要
        
        Args:
            span: Tracer 跨度对象
        
        Returns:
            List[Dict]: 用户可读的执行摘要列表
        """
        summary = []
        for entry in span.entries:
            log_type = entry.log_type
            
            # 只提取关键步骤
            if log_type in [
                "task_started",
                "tool_call",
                "tool_result",
                "task_completed",
                "agent_error",
            ]:
                summary.append({
                    "step": log_type,
                    "message": entry.message,
                    "data": entry.data,
                })
        
        return summary
    
    async def execute_stream(
        self, 
        task_data: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        流式执行知识问答任务
        
        Args:
            task_data: 统一格式的任务数据
        
        Yields:
            Dict: 流式事件
        """
        if not self._ensure_initialized():
            yield ResultData.create_stream_event(
                "error", 
                error="Agent 未初始化"
            )
            return
        
        description = task_data.get("description", "")
        user_id = task_data.get("user_id", "default_user")
        session_id = task_data.get("session_id", "default_session")
        context = task_data.get("context", [])
        
        # 集成 Tracer 系统
        from backend.observability.tracer import tracer, LogType
        
        span = tracer.start_span("knowledge_agent_stream", agent_name="knowledge_react_agent")
        tracer.log(
            "task_started",
            level="info",
            log_type=LogType.TASK_STARTED.value,
            data={"task": description, "has_context": bool(context)},
        )
        
        yield ResultData.create_stream_event(
            "start", 
            task_id=task_data.get("task_id", "unknown")
        )
        
        try:
            from backend.react_agent import chat_with_agent_stream
            
            async for event in chat_with_agent_stream(
                user_text=description,
                user_id=user_id,
                session_id=session_id,
                context=context,
            ):
                # 解析 SSE 格式的事件
                if event.startswith("data: "):
                    data_str = event[6:]  # 移除 "data: " 前缀
                    if data_str == "[DONE]":
                        yield ResultData.create_stream_event("end")
                    else:
                        try:
                            import json
                            data = json.loads(data_str)
                            event_type = data.get("type", "unknown")
                            
                            # 记录到 Tracer
                            tracer.log(
                                f"stream_{event_type}",
                                level="debug",
                                log_type=LogType.LLM_RESPONSE.value,
                                data=data,
                            )
                            
                            if event_type == "content":
                                yield ResultData.create_stream_event(
                                    "content",
                                    content=data.get("content", ""),
                                )
                            elif event_type == "rag_step":
                                yield ResultData.create_stream_event(
                                    "rag_step",
                                    step=data.get("step"),
                                )
                            elif event_type == "tool_call":
                                yield ResultData.create_stream_event(
                                    "tool_call",
                                    call=data,
                                )
                            elif event_type == "trace":
                                yield ResultData.create_stream_event(
                                    "trace",
                                    rag_trace=data.get("rag_trace"),
                                )
                            elif event_type == "error":
                                yield ResultData.create_stream_event(
                                    "error",
                                    error=data.get("content", "未知错误"),
                                )
                        except json.JSONDecodeError:
                            # 非 JSON 格式，可能是普通文本
                            yield ResultData.create_stream_event(
                                "content",
                                content=data_str,
                            )
            
            tracer.log(
                "task_completed",
                level="info",
                log_type=LogType.TASK_COMPLETED.value,
            )
            span.complete()
            yield ResultData.create_stream_event("end")
            
        except Exception as e:
            tracer.fail_span(e)
            yield ResultData.create_stream_event(
                "error",
                error=str(e),
            )
    
    def get_info(self) -> Dict[str, Any]:
        """
        获取 Agent 信息（包含动态状态）
        
        Returns:
            Dict: Agent 信息，包含名称、能力、状态、统计等
        """
        success_rate = self._success_count / self._execution_count if self._execution_count > 0 else 1.0
        avg_duration = self._total_duration / self._execution_count if self._execution_count > 0 else 0.0
        return {
            "name": "knowledge_react_agent",
            "task_type": "knowledge_react_agent",
            "capabilities": [
                "知识库问答",
                "RAG检索",
                "术语解释",
                "法律/合同查询",
                "数学计算",
                "天气查询",
            ],
            "description": "基于ReAct模式的知识库问答Agent，支持RAG混合检索",
            "status": self._status,
            "execution_count": self._execution_count,
            "success_rate": success_rate,
            "avg_duration": avg_duration,
        }
    
    def __repr__(self) -> str:
        return "<KnowledgeReActAgent (ReAct模式知识库问答Agent)>"
