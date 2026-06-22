"""
任务规划引擎
============

本模块实现了 Agent 的任务规划功能，基于 Plan-and-Execute 架构。

核心思想：
1. 将复杂的用户目标拆解为可执行的子任务序列
2. 使用 Pydantic 强制 LLM 输出结构化的计划
3. 支持基于上下文的动态规划

设计模式：
- 策略模式：不同的规划策略（简单/复杂）
- 工厂模式：根据任务复杂度选择规划器
- 模板方法模式：定义规划的基本流程

示例：
    >>> planner = TaskPlanner(llm=my_llm, tools=my_tools)
    >>> plan = await planner.plan("分析Q3销售数据并生成报告", context)
    >>> for sub_task in plan.sub_tasks:
    ...     print(sub_task.description)
"""

import os
import json
from typing import List, Optional, Dict, Any

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from pydantic import BaseModel, Field

# LangSmith 追踪支持
try:
    from langsmith import traceable as _langsmith_traceable
    _langsmith_available = True
except ImportError:
    _langsmith_available = False

def _traceable_optional(name: str, kind: str = "chain"):
    """可选的 LangSmith traceable 装饰器"""
    if _langsmith_available and os.getenv("LANGSMITH_API_KEY"):
        return _langsmith_traceable(name=name, kind=kind)
    def _noop(func):
        return func
    return _noop


class SubTaskPlan(BaseModel):
    """
    子任务计划
    
    表示一个可独立执行的任务单元。
    """
    id: str = Field(description="子任务ID，如 'task_1', 'task_2'")
    description: str = Field(description="子任务的详细描述，明确要做什么")
    reason: str = Field(description="为什么需要这个子任务，与整体目标的关系")
    expected_output: str = Field(description="期望的输出结果，用于后续反思验证")
    tool_suggestions: List[str] = Field(
        default_factory=list,
        description="建议使用的工具列表"
    )


class Plan(BaseModel):
    """
    执行计划
    
    包含完整的子任务序列和整体策略。
    """
    sub_tasks: List[SubTaskPlan] = Field(
        description="子任务列表，按执行顺序排列"
    )
    overall_strategy: str = Field(
        description="整体执行策略，说明各子任务如何协同工作"
    )
    success_criteria: List[str] = Field(
        description="成功标准，用于后续反思验证"
    )


class TaskPlanner:
    """
    任务规划引擎
    
    核心职责：
    1. 将用户目标拆解为子任务
    2. 生成结构化的执行计划
    3. 验证计划的合理性
    
    使用方法：
    1. 初始化时传入 LLM 实例和可用工具列表
    2. 调用 plan() 方法生成计划
    3. 调用 replan() 方法动态调整计划
    """
    
    def __init__(self, llm=None, model_name: str = None, base_url: str = None, api_key: str = None):
        """
        初始化规划器
        
        Args:
            llm: LLM 实例（可选，若不传则根据配置创建）
            model_name: 模型名称
            base_url: API 基础 URL
            api_key: API Key
        """
        if llm:
            self._llm = llm
        else:
            api_key = api_key or os.getenv("ARK_API_KEY") or os.getenv("API_KEY")
            model_name = model_name or os.getenv("MODEL", "gpt-4o")
            base_url = base_url or os.getenv("BASE_URL")
            
            if not api_key:
                raise ValueError("必须提供 llm 实例或配置 API Key")
            
            self._llm = init_chat_model(
                model=model_name,
                model_provider="openai",
                api_key=api_key,
                base_url=base_url,
                temperature=0.1,  # 规划需要确定性，使用低温度
                stream_usage=True,
            )
    
    async def plan(
        self,
        goal: str,
        context: Optional[List[Dict[str, Any]]] = None,
        completed_tasks: Optional[List[str]] = None,
    ) -> Plan:
        """
        根据用户目标生成执行计划
        
        Args:
            goal: 用户的自然语言目标
            context: 对话上下文（历史消息）
            completed_tasks: 已完成的任务描述（用于增量规划）
        
        Returns:
            Plan: 结构化的执行计划
        
        Raises:
            ValueError: 当无法生成有效计划时
        """
        planning_prompt = self._build_planning_prompt(
            goal=goal,
            context=context or [],
            completed_tasks=completed_tasks or [],
        )
        
        @_traceable_optional(name="plan", kind="chain")
        async def _do_plan() -> Plan:
            try:
                response = await self._llm.with_structured_output(Plan).ainvoke(
                    [{"role": "user", "content": planning_prompt}]
                )
                self._validate_plan(response)
                return response
            except Exception:
                return await self._fallback_plan(goal, context, completed_tasks)
        
        return await _do_plan()
    
    async def replan(
        self,
        goal: str,
        current_plan: Plan,
        execution_results: Dict[str, str],
        failed_task_id: Optional[str] = None,
    ) -> Plan:
        """
        根据执行结果重新规划
        
        当某个子任务失败或需要调整时，调用此方法重新规划。
        
        Args:
            goal: 原始目标
            current_plan: 当前执行计划
            execution_results: 已执行任务的结果
            failed_task_id: 失败的任务ID（可选）
        
        Returns:
            Plan: 调整后的执行计划
        """
        replan_prompt = self._build_replan_prompt(
            goal=goal,
            current_plan=current_plan,
            execution_results=execution_results,
            failed_task_id=failed_task_id,
        )
        
        @_traceable_optional(name="replan", kind="chain")
        async def _do_replan() -> Plan:
            try:
                response = await self._llm.with_structured_output(Plan).ainvoke(
                    [{"role": "user", "content": replan_prompt}]
                )
                self._validate_plan(response)
                return response
            except Exception:
                remaining = [
                    task for task in current_plan.sub_tasks
                    if task.id != failed_task_id and task.id not in self._get_completed_ids(execution_results)
                ]
                return Plan(
                    sub_tasks=remaining,
                    overall_strategy=f"调整计划：移除失败任务 {failed_task_id}",
                    success_criteria=current_plan.success_criteria,
                )
        
        return await _do_replan()
    
    def _build_planning_prompt(
        self,
        goal: str,
        context: List[Dict[str, Any]],
        completed_tasks: List[str],
    ) -> str:
        """
        构建规划 Prompt
        
        使用 System Message 明确要求 LLM 输出结构化计划。
        """
        context_str = ""
        if context:
            recent_context = context[-5:]  # 取最近5条消息
            context_str = "\n\n对话上下文：\n"
            for msg in recent_context:
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
                context_str += f"[{role}]: {content}\n"
        
        completed_str = ""
        if completed_tasks:
            completed_str = f"\n\n已完成的任务：\n" + "\n".join([f"- {t}" for t in completed_tasks])
        
        return f"""你是一个专业的任务规划器。请将用户的目标拆解为一系列可执行的子任务。

## 用户目标
{goal}
{context_str}
{completed_str}

## 规划要求
1. 每个子任务必须是具体、可执行的，不能太笼统
2. 子任务之间应有逻辑顺序
3. 每个子任务的描述应包含具体的操作内容
4. 建议使用的工具应基于任务性质（如搜索、计算、分析等）
5. 整体策略应说明各子任务如何协同完成目标

## 输出格式
请严格按照以下JSON格式输出：
{{
  "sub_tasks": [
    {{
      "id": "task_1",
      "description": "具体的子任务描述",
      "reason": "为什么需要这个任务",
      "expected_output": "期望的输出结果",
      "tool_suggestions": ["工具名1", "工具名2"]
    }}
  ],
  "overall_strategy": "整体执行策略说明",
  "success_criteria": ["成功标准1", "成功标准2"]
}}"""
    
    def _build_replan_prompt(
        self,
        goal: str,
        current_plan: Plan,
        execution_results: Dict[str, str],
        failed_task_id: Optional[str],
    ) -> str:
        """构建重规划 Prompt"""
        results_str = ""
        for task_id, result in execution_results.items():
            status = "✅ 完成" if not task_id == failed_task_id else "❌ 失败"
            results_str += f"\n{status} {task_id}: {result[:100]}"
        
        current_plan_str = "\n".join([
            f"- {task.id}: {task.description}"
            for task in current_plan.sub_tasks
        ])
        
        return f"""你是一个专业的任务规划器。请根据执行结果调整计划。

## 用户目标
{goal}

## 当前计划
{current_plan_str}

## 执行结果
{results_str}

## 规划要求
1. 移除已完成的任务
2. 针对失败的任务，重新规划替代方案
3. 保留未执行的有效任务
4. 可根据中间结果调整后续任务的描述

请输出调整后的完整计划。"""
    
    async def _fallback_plan(
        self,
        goal: str,
        context: List[Dict[str, Any]],
        completed_tasks: List[str],
    ) -> Plan:
        """
        回退规划：当结构化输出失败时使用
        
        使用手动解析的方式提取计划。
        """
        # 简化的规划逻辑：根据关键词生成基础计划
        sub_tasks = self._generate_basic_plan(goal)
        return Plan(
            sub_tasks=sub_tasks,
            overall_strategy="基于关键词的基础规划",
            success_criteria=["完成所有子任务", "生成符合目标的最终答案"],
        )
    
    def _generate_basic_plan(self, goal: str) -> List[SubTaskPlan]:
        """
        基于关键词生成基础计划（回退方案）
        
        根据目标中的关键词，匹配预定义的任务模板。
        """
        task_templates = {
            "分析": [
                ("获取相关数据", "搜索或查询相关数据集", "相关数据的集合", ["search", "query"]),
                ("数据分析处理", "对数据进行统计和计算", "分析结果数据", ["code_interpreter", "calculator"]),
                ("生成分析报告", "汇总分析结果，形成报告", "完整的分析报告", ["writing"]),
            ],
            "搜索": [
                ("确定搜索范围", "明确需要搜索的信息类型", "搜索关键词和范围", ["search"]),
                ("执行搜索", "在知识库中搜索相关信息", "搜索到的文档列表", ["search_knowledge_base"]),
                ("整理搜索结果", "对搜索结果进行筛选和整理", "整理后的相关信息", []),
            ],
            "计算": [
                ("理解计算需求", "明确需要计算的内容和参数", "计算需求说明", []),
                ("执行计算", "使用计算器执行计算", "计算结果", ["calculator"]),
                ("验证结果", "检查计算结果的正确性", "验证后的结果", []),
            ],
            "总结": [
                ("收集相关信息", "获取需要总结的内容", "待总结的内容", ["search"]),
                ("提取关键点", "从内容中提取关键信息", "关键信息列表", []),
                ("生成总结", "将关键点整理为连贯的总结", "完整的总结文本", ["writing"]),
            ],
        }
        
        # 匹配关键词
        for keyword, tasks in task_templates.items():
            if keyword in goal:
                return [
                    SubTaskPlan(
                        id=f"task_{i+1}",
                        description=desc,
                        reason=reason,
                        expected_output=expected,
                        tool_suggestions=tools,
                    )
                    for i, (desc, reason, expected, tools) in enumerate(tasks)
                ]
        
        # 默认计划
        return [
            SubTaskPlan(
                id="task_1",
                description=f"理解和分析目标：{goal}",
                reason="明确任务要求和期望输出",
                expected_output="清晰的任务理解",
                tool_suggestions=[],
            ),
            SubTaskPlan(
                id="task_2",
                description="搜索必要信息和数据",
                reason="为完成任务收集必要的信息",
                expected_output="相关信息和数据",
                tool_suggestions=["search_knowledge_base"],
            ),
            SubTaskPlan(
                id="task_3",
                description="处理和分析信息",
                reason="对收集的信息进行处理",
                expected_output="处理后的结果",
                tool_suggestions=["code_interpreter", "calculator"],
            ),
            SubTaskPlan(
                id="task_4",
                description="生成最终回答",
                reason="整合所有结果，形成最终答案",
                expected_output="完整的回答",
                tool_suggestions=[],
            ),
        ]
    
    def _validate_plan(self, plan: Plan) -> None:
        """
        验证计划的合法性
        
        检查点：
        1. 子任务列表不为空
        2. 每个子任务都有描述
        3. ID 格式正确且唯一
        """
        if not plan.sub_tasks:
            raise ValueError("计划不能为空")
        
        task_ids = set()
        for task in plan.sub_tasks:
            if not task.description:
                raise ValueError(f"子任务 {task.id} 缺少描述")
            if task.id in task_ids:
                raise ValueError(f"子任务ID重复: {task.id}")
            task_ids.add(task.id)
        
        if not plan.overall_strategy:
            raise ValueError("缺少整体策略")
    
    def _get_completed_ids(self, execution_results: Dict[str, str]) -> List[str]:
        """获取已完成任务的ID列表"""
        completed = []
        for task_id, result in execution_results.items():
            if result and "失败" not in result:
                completed.append(task_id)
        return completed
