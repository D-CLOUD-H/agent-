"""
子任务执行器
============

本模块实现了 Agent 的子任务执行功能，负责：
1. 根据子任务描述选择合适的工具
2. 执行工具调用并收集结果
3. 处理执行过程中的错误

设计思想：
- 策略模式：支持不同的执行策略（工具调用/直接回答）
- 模板方法模式：定义执行的基本流程
- 责任链模式：支持多工具的链式调用

核心流程：
  子任务 → LLM选择工具 → 执行工具 → 收集结果 → 返回
"""

import time
import asyncio
import os
from typing import List, Optional, Dict, Any, Callable
from datetime import datetime

from pydantic import BaseModel, Field

# LangSmith 追踪支持
try:
    from langsmith import traceable as _langsmith_traceable
    _langsmith_available = True
except ImportError:
    _langsmith_available = False

def _traceable_optional(name: str, kind: str = "chain"):
    if _langsmith_available and os.getenv("LANGSMITH_API_KEY"):
        return _langsmith_traceable(name=name, kind=kind)
    def _noop(func):
        return func
    return _noop


class ExecutionResult(BaseModel):
    """
    子任务执行结果
    
    包含执行状态、结果内容、工具调用记录等。
    """
    task_id: str = Field(description="子任务ID")
    success: bool = Field(description="是否执行成功")
    result: str = Field(default="", description="执行结果文本")
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list, description="工具调用记录")
    error: Optional[str] = Field(default=None, description="错误信息（如果失败）")
    duration_ms: int = Field(default=0, description="执行耗时（毫秒）")
    execution_trace: List[Dict[str, Any]] = Field(default_factory=list, description="执行过程追踪")


class SubTaskExecutor:
    """
    子任务执行器
    
    核心职责：
    1. 接收子任务并执行
    2. 选择和调用合适的工具
    3. 收集执行结果
    4. 处理执行异常
    
    使用方法：
        executor = SubTaskExecutor(llm=my_llm, tools=my_tools)
        result = await executor.execute_sub_task(sub_task, context)
    """
    
    def __init__(self, llm=None, tools: List = None, max_tool_calls: int = 3):
        """
        初始化执行器
        
        Args:
            llm: LLM 实例
            tools: 可用的工具列表（LangChain tools）
            max_tool_calls: 单个子任务最多调用工具次数
        """
        self._llm = llm
        self._tools = tools or []
        self._max_tool_calls = max_tool_calls
        
        if self._llm and self._tools:
            self._executor_llm = self._llm.bind_tools(self._tools)
        else:
            self._executor_llm = None
    
    async def execute_sub_task(
        self,
        sub_task: Dict[str, Any],
        context: List[Dict[str, Any]] = None,
        goal: str = "",
    ) -> ExecutionResult:
        """
        执行单个子任务
        
        Args:
            sub_task: 子任务信息（包含 id, description, tool_suggestions 等）
            context: 对话上下文
            goal: 整体目标
        
        Returns:
            ExecutionResult: 执行结果
        """
        start_time = time.time()
        task_id = sub_task.get("id", "unknown")
        execution_trace = []
        
        execute_prompt = self._build_execute_prompt(sub_task, context or [], goal)
        
        @_traceable_optional(name=f"execute_subtask_{task_id}", kind="chain")
        async def _execute() -> ExecutionResult:
            try:
                messages = [{"role": "user", "content": execute_prompt}]
                
                tool_calls_record = []
                
                if self._executor_llm and self._tools:
                    response = await self._executor_llm.ainvoke(messages)
                    
                    execution_trace.append({
                        "step": "initial_response",
                        "content": response.content if hasattr(response, 'content') else str(response),
                        "has_tool_calls": bool(getattr(response, 'tool_calls', None)),
                    })
                    
                    if hasattr(response, 'tool_calls') and response.tool_calls:
                        tool_result = await self._execute_tool_calls(
                            response.tool_calls,
                            messages,
                            execution_trace,
                            tool_calls_record,
                        )
                        
                        final_response = await self._executor_llm.ainvoke(messages)
                        result_text = final_response.content if hasattr(final_response, 'content') else str(final_response)
                    else:
                        result_text = response.content if hasattr(response, 'content') else str(response)
                else:
                    if self._llm:
                        response = await self._llm.ainvoke(messages)
                        result_text = response.content if hasattr(response, 'content') else str(response)
                    else:
                        result_text = f"[模拟执行] 已完成任务：{sub_task.get('description', '')}"
                
                duration = int((time.time() - start_time) * 1000)
                
                return ExecutionResult(
                    task_id=task_id,
                    success=True,
                    result=result_text,
                    tool_calls=tool_calls_record,
                    duration_ms=duration,
                    execution_trace=execution_trace,
                )
                
            except Exception as e:
                duration = int((time.time() - start_time) * 1000)
                return ExecutionResult(
                    task_id=task_id,
                    success=False,
                    result="",
                    tool_calls=[],
                    error=str(e),
                    duration_ms=duration,
                    execution_trace=execution_trace,
                )
        
        return await _execute()
    
    async def _execute_tool_calls(
        self,
        tool_calls: List[Dict],
        messages: List[Dict[str, Any]],
        execution_trace: List[Dict[str, Any]],
        tool_calls_record: List[Dict[str, Any]],
    ) -> str:
        """
        执行工具调用
        
        Args:
            tool_calls: LLM 返回的工具调用列表
            messages: 当前消息列表
            execution_trace: 执行轨迹（用于追加记录）
            tool_calls_record: 工具调用记录（用于追加记录）
        
        Returns:
            最后一个工具的结果
        """
        from langchain_core.tools import Tool
        
        tool_map = {tool.name: tool for tool in self._tools if isinstance(tool, Tool)}
        
        last_result = ""
        
        for tool_call in tool_calls:
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("args", {})
            
            execution_trace.append({
                "step": "tool_call",
                "tool_name": tool_name,
                "tool_args": tool_args,
            })
            
            # 查找并执行工具
            if tool_name in tool_map:
                tool = tool_map[tool_name]
                try:
                    # 调用工具
                    if asyncio.iscoroutinefunction(tool.func):
                        tool_result = await tool.func(**tool_args)
                    else:
                        tool_result = tool.func(**tool_args)
                    
                    last_result = str(tool_result)
                    
                    # 记录工具调用
                    tool_calls_record.append({
                        "tool_name": tool_name,
                        "args": tool_args,
                        "result": last_result[:500],
                        "timestamp": datetime.now().isoformat(),
                    })
                    
                    execution_trace.append({
                        "step": "tool_result",
                        "tool_name": tool_name,
                        "result": last_result[:200],
                    })
                    
                    # 将工具结果添加到消息中
                    messages.append({
                        "role": "tool",
                        "content": last_result,
                        "tool_call_id": tool_call.get("id", ""),
                        "name": tool_name,
                    })
                    
                except Exception as e:
                    error_msg = f"工具 {tool_name} 执行失败: {str(e)}"
                    tool_calls_record.append({
                        "tool_name": tool_name,
                        "args": tool_args,
                        "error": error_msg,
                        "timestamp": datetime.now().isoformat(),
                    })
                    messages.append({
                        "role": "tool",
                        "content": error_msg,
                        "tool_call_id": tool_call.get("id", ""),
                        "name": tool_name,
                    })
            else:
                # 工具不存在
                error_msg = f"工具 {tool_name} 不存在"
                tool_calls_record.append({
                    "tool_name": tool_name,
                    "args": tool_args,
                    "error": error_msg,
                })
                messages.append({
                    "role": "tool",
                    "content": error_msg,
                    "tool_call_id": tool_call.get("id", ""),
                    "name": tool_name,
                })
        
        return last_result
    
    def _build_execute_prompt(
        self,
        sub_task: Dict[str, Any],
        context: List[Dict[str, Any]],
        goal: str,
    ) -> str:
        """
        构建子任务执行 Prompt
        
        将子任务信息和上下文整合为完整的执行指令。
        """
        context_str = ""
        if context:
            recent = context[-3:]  # 取最近3条消息
            for msg in recent:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role in ("user", "assistant"):
                    context_str += f"[{role}]: {content[:100]}\n"
        
        task_description = sub_task.get("description", "")
        task_id = sub_task.get("id", "")
        tool_suggestions = sub_task.get("tool_suggestions", [])
        expected_output = sub_task.get("expected_output", "")
        
        return f"""请执行以下子任务。

## 整体目标
{goal}

## 当前子任务
任务ID: {task_id}
任务描述: {task_description}
期望输出: {expected_output}

## 建议使用的工具
{', '.join(tool_suggestions) if tool_suggestions else '可自由选择合适的工具'}

## 对话上下文
{context_str}

## 要求
1. 仔细分析任务要求
2. 选择最合适的工具来执行
3. 如果需要多个工具，可以依次调用
4. 返回清晰、完整的执行结果"""


class SequentialExecutor:
    """
    顺序执行器
    
    按顺序执行计划中的所有子任务。
    """
    
    def __init__(self, executor: SubTaskExecutor):
        self._executor = executor
    
    async def execute_plan(
        self,
        plan: List[Dict[str, Any]],
        context: List[Dict[str, Any]] = None,
        goal: str = "",
    ) -> List[ExecutionResult]:
        """
        顺序执行所有子任务
        
        Args:
            plan: 子任务列表
            context: 对话上下文
            goal: 整体目标
        
        Returns:
            所有子任务的执行结果列表
        """
        results = []
        
        for sub_task in plan:
            result = await self._executor.execute_sub_task(
                sub_task=sub_task,
                context=context or [],
                goal=goal,
            )
            results.append(result)
            
            # 如果执行失败，停止后续任务
            if not result.success:
                break
        
        return results


class ParallelExecutor:
    """
    并行执行器（扩展用）
    
    支持并行执行无依赖的子任务。
    当前为简化实现，实际使用顺序执行。
    """
    
    def __init__(self, executor: SubTaskExecutor):
        self._executor = executor
        self._fallback = SequentialExecutor(executor)
    
    async def execute_plan(
        self,
        plan: List[Dict[str, Any]],
        context: List[Dict[str, Any]] = None,
        goal: str = "",
    ) -> List[ExecutionResult]:
        """
        执行计划（当前使用顺序执行）
        """
        return await self._fallback.execute_plan(plan, context, goal)
