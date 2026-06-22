"""
反思模块
========

本模块实现了 Agent 的反思功能，负责：
1. 评估子任务执行结果的质量
2. 判断结果是否符合预期
3. 决定是否需要重新规划

设计思想：
- LLM 评估：利用 LLM 的语义理解能力进行智能评估
- 规则判断：对明确条件进行确定性判断
- 混合策略：结合灵活性和确定性

核心流程：
  执行结果 → LLM评估 → 规则验证 → 反思结论 → 决策
"""

import os
from typing import List, Optional, Dict, Any

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field


class ReflectionResult(BaseModel):
    """
    反思结果
    
    包含评估结论和改进建议。
    """
    passed: bool = Field(description="是否通过评估")
    score: float = Field(ge=0.0, le=1.0, description="评估分数（0-1）")
    feedback: str = Field(description="反馈信息，说明优缺点")
    need_replan: bool = Field(description="是否需要重新规划")
    suggestions: List[str] = Field(default_factory=list, description="改进建议")


class GoalChecker:
    """
    目标完成检查器
    
    判断整体目标是否已经达成。
    """
    
    @staticmethod
    def check(
        goal: str,
        completed_results: Dict[str, str],
        success_criteria: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        检查目标是否完成
        
        Args:
            goal: 整体目标
            completed_results: 已完成任务的结果
            success_criteria: 成功标准
        
        Returns:
            检查结果
        """
        if not completed_results:
            return {
                "completed": False,
                "reason": "没有已完成的任务",
                "progress": 0,
            }
        
        # 统计完成情况
        total_tasks = len(completed_results)
        failed_tasks = []
        empty_results = []
        
        for task_id, result in completed_results.items():
            if not result or result.strip() == "":
                empty_results.append(task_id)
            elif "失败" in result or "error" in result.lower():
                failed_tasks.append(task_id)
        
        # 计算进度
        progress = (total_tasks - len(empty_results) - len(failed_tasks)) / max(total_tasks, 1)
        
        # 判断完成
        all_completed = len(empty_results) == 0 and len(failed_tasks) == 0
        has_meaningful_results = any(
            len(result) > 100 for result in completed_results.values() if result
        )
        
        completed = all_completed and has_meaningful_results and progress >= 0.6
        
        return {
            "completed": completed,
            "progress": round(progress, 2),
            "total_tasks": total_tasks,
            "failed_tasks": failed_tasks,
            "empty_results": empty_results,
            "reason": "所有任务完成" if completed else f"还有 {len(empty_results) + len(failed_tasks)} 个任务未成功",
        }


class Reflector:
    """
    反思器
    
    核心职责：
    1. 评估子任务结果
    2. 判断目标完成度
    3. 提供改进建议
    
    使用方法：
        reflector = Reflector(llm=my_llm)
        result = await reflector.reflect(sub_task, execution_result, goal)
    """
    
    def __init__(self, llm=None, model_name: str = None, base_url: str = None, api_key: str = None):
        """
        初始化反思器
        
        Args:
            llm: LLM 实例
            model_name: 模型名称
            base_url: API 基础 URL
            api_key: API Key
        """
        self._goal_checker = GoalChecker()
        
        if llm:
            self._llm = llm
        else:
            api_key = api_key or os.getenv("ARK_API_KEY") or os.getenv("API_KEY")
            model_name = model_name or os.getenv("MODEL", "gpt-4o")
            base_url = base_url or os.getenv("BASE_URL")
            
            if api_key:
                self._llm = init_chat_model(
                    model=model_name,
                    model_provider="openai",
                    api_key=api_key,
                    base_url=base_url,
                    temperature=0.1,
                    stream_usage=True,
                )
            else:
                self._llm = None
    
    async def reflect(
        self,
        sub_task: Dict[str, Any],
        execution_result: Dict[str, Any],
        goal: str,
    ) -> ReflectionResult:
        """
        反思单个子任务的执行结果
        
        Args:
            sub_task: 子任务信息
            execution_result: 执行结果
            goal: 整体目标
        
        Returns:
            ReflectionResult: 反思结果
        """
        # 先进行规则检查
        rule_check = self._rule_based_check(sub_task, execution_result)
        
        # 如果规则明确判定失败，直接返回
        if not rule_check["passed"] and rule_check["error_type"] == "critical":
            return ReflectionResult(
                passed=False,
                score=0.2,
                feedback=rule_check["feedback"],
                need_replan=True,
                suggestions=[rule_check["suggestion"]],
            )
        
        # 使用 LLM 进行智能评估
        if self._llm:
            llm_result = await self._llm_reflect(sub_task, execution_result, goal)
            return llm_result
        else:
            # 无 LLM 时使用规则评估
            return ReflectionResult(
                passed=rule_check["passed"],
                score=rule_check["score"],
                feedback=rule_check["feedback"],
                need_replan=rule_check["need_replan"],
                suggestions=rule_check["suggestions"],
            )
    
    async def check_goal_completion(
        self,
        goal: str,
        completed_results: Dict[str, str],
        success_criteria: Optional[List[str]] = None,
        use_llm: bool = False,
    ) -> Dict[str, Any]:
        """
        检查整体目标是否完成
        
        Args:
            goal: 整体目标
            completed_results: 已完成任务的结果
            success_criteria: 成功标准
            use_llm: 是否使用 LLM 进行检查
        
        Returns:
            检查结果
        """
        # 先使用规则检查
        rule_result = self._goal_checker.check(goal, completed_results, success_criteria)
        
        # 如果需要，使用 LLM 检查
        if use_llm and self._llm and rule_result.get("progress", 0) >= 0.5:
            llm_result = await self._llm_goal_check(goal, completed_results, success_criteria)
            if llm_result.get("completed"):
                return llm_result
        
        return rule_result
    
    def _rule_based_check(
        self,
        sub_task: Dict[str, Any],
        execution_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        基于规则的检查
        
        检查点：
        1. 执行是否成功
        2. 结果是否为空
        3. 结果长度是否合理
        """
        success = execution_result.get("success", False)
        result_text = execution_result.get("result", "")
        error_msg = execution_result.get("error")
        
        if not success:
            return {
                "passed": False,
                "score": 0.1,
                "feedback": f"执行失败：{error_msg or '未知错误'}",
                "need_replan": True,
                "error_type": "critical",
                "suggestion": "重新规划此任务，考虑换一种执行方式",
            }
        
        if not result_text or len(result_text.strip()) < 10:
            return {
                "passed": False,
                "score": 0.2,
                "feedback": "执行成功但结果为空或太短",
                "need_replan": True,
                "error_type": "warning",
                "suggestion": "尝试提供更详细的输入或使用其他工具",
            }
        
        # 基本通过
        return {
            "passed": True,
            "score": 0.7,
            "feedback": "执行成功，结果长度合理",
            "need_replan": False,
            "error_type": None,
            "suggestion": [],
        }
    
    async def _llm_reflect(
        self,
        sub_task: Dict[str, Any],
        execution_result: Dict[str, Any],
        goal: str,
    ) -> ReflectionResult:
        """
        使用 LLM 进行智能反思
        """
        result_text = execution_result.get("result", "")
        task_description = sub_task.get("description", "")
        expected_output = sub_task.get("expected_output", "")
        
        reflect_prompt = f"""你是一个严格的任务评估器。请评估以下子任务的执行结果。

## 整体目标
{goal}

## 子任务信息
任务描述：{task_description}
期望输出：{expected_output}

## 执行结果
{result_text[:2000]}

## 评估标准
1. 结果完整性：是否包含期望的信息
2. 结果准确性：是否正确无误
3. 结果相关性：是否与任务目标相关
4. 结果可用性：是否可用于后续步骤

## 输出格式
请以JSON格式输出：
{{
  "passed": true/false,
  "score": 0.0-1.0,
  "feedback": "评估反馈",
  "need_replan": true/false,
  "suggestions": ["改进建议1", "改进建议2"]
}}"""
        
        try:
            response = await self._llm.ainvoke([{"role": "user", "content": reflect_prompt}])
            response_text = response.content if hasattr(response, 'content') else str(response)
            
            # 尝试解析 JSON
            import json
            import re
            
            # 提取 JSON
            json_match = re.search(r'\{[\s\S]*\}', response_text)
            if json_match:
                data = json.loads(json_match.group())
                return ReflectionResult(
                    passed=data.get("passed", True),
                    score=data.get("score", 0.7),
                    feedback=data.get("feedback", ""),
                    need_replan=data.get("need_replan", False),
                    suggestions=data.get("suggestions", []),
                )
            else:
                # JSON 解析失败，返回默认结果
                return ReflectionResult(
                    passed=True,
                    score=0.6,
                    feedback=f"LLM评估（非结构化）：{response_text[:200]}",
                    need_replan=False,
                    suggestions=[],
                )
                
        except Exception as e:
            # LLM 评估失败，使用规则结果
            rule_check = self._rule_based_check(sub_task, execution_result)
            return ReflectionResult(
                passed=rule_check["passed"],
                score=rule_check["score"],
                feedback=f"LLM评估失败：{str(e)}。使用规则评估结果。",
                need_replan=rule_check["need_replan"],
                suggestions=rule_check["suggestions"],
            )
    
    async def _llm_goal_check(
        self,
        goal: str,
        completed_results: Dict[str, str],
        success_criteria: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        使用 LLM 检查目标完成度
        """
        results_summary = ""
        for task_id, result in completed_results.items():
            results_summary += f"\n{task_id}: {result[:300]}"
        
        criteria_str = ""
        if success_criteria:
            criteria_str = "\n\n成功标准：\n" + "\n".join([f"- {c}" for c in success_criteria])
        
        check_prompt = f"""请判断以下整体目标是否已经达成。

## 目标
{goal}
{criteria_str}

## 已完成的任务结果
{results_summary[:3000]}

## 输出格式
{{
  "completed": true/false,
  "progress": 0.0-1.0,
  "reason": "判断理由",
  "remaining_work": ["剩余工作1", "剩余工作2"]
}}"""
        
        try:
            response = await self._llm.ainvoke([{"role": "user", "content": check_prompt}])
            response_text = response.content if hasattr(response, 'content') else str(response)
            
            import json
            import re
            #匹配JSON格式
            json_match = re.search(r'\{[\s\S]*\}', response_text)
            if json_match:
                data = json.loads(json_match.group())#抓取完整的json字符串
                return data
            else:
                return {
                    "completed": False,
                    "progress": 0.5,
                    "reason": f"LLM判断（非结构化）：{response_text[:200]}",
                    "remaining_work": [],
                }
        except Exception as e:
            return {
                "completed": False,
                "progress": 0.0,
                "reason": f"LLM判断失败：{str(e)}",
                "remaining_work": ["需要进一步评估"],
            }
