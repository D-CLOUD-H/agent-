"""
PlanExecuteAdapter 适配器
==========================

本适配器将 agent_v2.py 的 Plan-and-Execute Agent 包装为符合统一接口的专家Agent。

设计原则：
1. 非侵入式：不修改 agent_v2.py 的任何代码
2. 适配器模式：包装 PlanExecuteAgent，实现统一接口
3. 保留特性：保留规划、执行、反思的完整流程
4. 统一追踪：集成 Tracer 系统

使用示例：
    from backend.agent.adapters import PlanExecuteAdapter

    agent = PlanExecuteAdapter()
    result = await agent.execute(TaskData.create(description="分析Q3销售数据"))
    print(result["result"])
"""

import sys
import os
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from typing import Dict, List, Any, Optional, AsyncIterator

from ..base_agent_interface import BaseExpertAgent, TaskData, ResultData


class PlanExecuteAdapter(BaseExpertAgent):
    """
    通用规划执行 Agent（Plan-Execute 模式适配器）

    包装 agent_v2.py 的 PlanExecuteAgent，提供统一的调用接口。
    适用于分析、规划、复杂多步骤任务等场景。

    能力：
    - 任务规划：将复杂目标拆解为子任务
    - 顺序执行：按计划执行子任务
    - 动态反思：评估结果质量
    - 自适应重规划：根据反思结果调整计划
    """

    # 能处理的任务关键词
    _PLAN_KEYWORDS = [
        "分析", "统计", "计算", "预测", "趋势",
        "规划", "计划", "方案", "步骤", "流程",
        "报告", "生成", "整理", "总结", "对比",
        "设计", "开发", "实现", "构建", "搭建",
    ]

    def __init__(self):
        """
        初始化适配器

        延迟导入 agent_v2.py 的组件，避免启动时加载所有依赖。
        """
        self._agent = None
        self._initialized = False
        self._status = "idle"
        self._execution_count = 0
        self._success_count = 0
        self._total_duration = 0.0

    def _ensure_initialized(self) -> bool:
        """
        确保底层 PlanExecuteAgent 已初始化

        Returns:
            bool: 是否已初始化
        """
        if self._initialized:
            return True

        try:
            from backend.agent_v2 import PlanExecuteAgent

            self._agent = PlanExecuteAgent()
            self._initialized = True
            return True
        except ImportError as e:
            print(f"PlanExecuteAdapter 初始化失败: {e}")
            return False
        except Exception as e:
            print(f"PlanExecuteAdapter 初始化异常: {e}")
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

        # 检查规划分析类关键词
        if any(kw in task_lower for kw in self._PLAN_KEYWORDS):
            return True

        # 默认返回 False，让其他 Agent 处理
        return False

    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行规划执行任务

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

            with tracer.trace("plan_execute_agent_execute", agent_name="plan_execute_agent") as span:
                tracer.log(
                    "task_started",
                    level="info",
                    log_type=LogType.TASK_STARTED.value,
                    data={"task": description, "user_id": user_id},
                )

                result = await self._agent.solve(
                    goal=description,
                    context=context,
                    session_id=session_id,
                )

                final_response = result.get("final_response", "")
                trace = result.get("trace", [])
                plan = result.get("plan", [])
                status = result.get("status", "completed")

                if trace:
                    tracer.log(
                        "execution_trace",
                        level="info",
                        log_type=LogType.TOOL_CALL.value,
                        data={"trace_steps": len(trace)},
                    )

                tracer.log(
                    "task_completed",
                    level="info",
                    log_type=LogType.TASK_COMPLETED.value,
                    data={"status": status},
                )
                span.complete(result)

                self._status = "idle"
                self._execution_count += 1
                if status == "completed":
                    self._success_count += 1
                self._total_duration += time.time() - start_time

                return ResultData.create_success(
                    result=final_response,
                    trace=trace,
                    metadata={
                        "plan": plan,
                        "status": status,
                        "agent_type": "plan_execute",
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
                    "agent_type": "plan_execute",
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
                    "agent_name": "plan_execute_agent",
                },
            )
        except Exception as e:
            print(f"[Memory] 保存任务状态失败: {e}")

    def get_info(self) -> Dict[str, Any]:
        """
        获取 Agent 信息（包含动态状态）

        Returns:
            Dict: Agent 信息
        """
        success_rate = self._success_count / self._execution_count if self._execution_count > 0 else 1.0
        avg_duration = self._total_duration / self._execution_count if self._execution_count > 0 else 0.0
        return {
            "name": "plan_execute_agent",
            "task_type": "plan_execute_agent",
            "capabilities": [
                "任务规划与分解",
                "多步骤执行",
                "动态反思与重规划",
                "分析报告生成",
                "数据计算与统计",
            ],
            "description": "基于Plan-Execute模式的通用规划执行Agent",
            "status": self._status,
            "execution_count": self._execution_count,
            "success_rate": success_rate,
            "avg_duration": avg_duration,
        }

    def __repr__(self) -> str:
        return "<PlanExecuteAdapter (Plan-Execute模式通用Agent)>"
