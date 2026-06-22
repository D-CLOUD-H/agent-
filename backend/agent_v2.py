"""
Plan-and-Execute Agent
======================

本模块整合了规划、执行、反思三个核心模块，实现了完整的 Plan-and-Execute 架构。

架构流程：
    START → Plan → Execute → Reflect → [Execute/Replan/Complete] → ... → END

节点职责：
1. plan_node: 首次规划（使用 plan()）
2. execute_node: 执行子任务
3. reflect_node: 反思评估结果
4. replan_node: 重新规划（使用 replan()）
5. complete_node: 汇总生成最终答案

核心特性：
1. 自主规划：Agent 先将目标拆解为子任务
2. 批量执行：按计划顺序执行所有子任务
3. 动态反思：每步执行后评估结果质量
4. 自适应重规划：根据反思结果调整后续计划
5. 死循环防护：最大迭代次数限制
6. 短期记忆：会话历史保存与摘要压缩

迭代设计：
- iteration: 规划次数（仅在 plan_node 和 replan_node 中增加）
- reflection_count: 反思次数（仅在 reflect_node 中增加）

使用方法：
    agent = PlanExecuteAgent()
    result = await agent.solve("分析Q3销售数据并生成报告", context)
    print(result.final_response)
"""

import os
import sys
import json
import asyncio
from typing import List, Optional, Dict, Any

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph

_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from planner import TaskPlanner, Plan, SubTaskPlan
from executor import SubTaskExecutor, ExecutionResult
from reflection import Reflector, ReflectionResult
from state import AgentState, create_initial_state, add_trace
from memory import ShortTermMemory, LongTermMemory

load_dotenv()


class PlanExecuteAgent:
    """
    Plan-and-Execute Agent
    
    整合规划、执行、反思三个模块，形成完整的 Agent 执行框架。
    
    使用方法：
        # 初始化
        agent = PlanExecuteAgent()
        
        # 执行任务
        result = await agent.solve("你的目标描述")
        
        # 获取结果
        print(result["final_response"])
        print(result["trace"])  # 执行轨迹
    """
    
    def __init__(
        self,
        llm=None,
        tools: List = None,
        max_iterations: int = 5,
        memory: Optional[ShortTermMemory] = None,
        long_term_memory: Optional[LongTermMemory] = None,
    ):
        """
        初始化 Plan-and-Execute Agent
        
        Args:
            llm: LLM 实例（可选）
            tools: 可用工具列表（可选）
            max_iterations: 最大迭代次数（防死循环）
            memory: 短期记忆管理器（可选）
            long_term_memory: 长期记忆管理器（可选）
        """
        self._max_iterations = max_iterations
        self._memory = memory
        self._long_term_memory = long_term_memory
        
        # 初始化 LLM
        if llm:
            self._llm = llm
        else:
            api_key = os.getenv("ARK_API_KEY") or os.getenv("API_KEY")
            model = os.getenv("MODEL", "gpt-4o")
            base_url = os.getenv("BASE_URL")
            
            if not api_key:
                raise ValueError("必须提供 LLM 实例或配置 API Key")
            
            self._llm = init_chat_model(
                model=model,
                model_provider="openai",
                api_key=api_key,
                base_url=base_url,
                temperature=0.3,
                stream_usage=True,
            )
        
        # 初始化子模块
        self._planner = TaskPlanner(llm=self._llm)
        self._executor = SubTaskExecutor(llm=self._llm, tools=tools or [])
        self._reflector = Reflector(llm=self._llm)
        
        # 如果没有传入 memory，创建默认实例
        if self._memory is None:
            self._memory = ShortTermMemory(
                max_messages=20,
                max_tokens=4000,
                llm=self._llm,
            )
        
        # 如果没有传入 long_term_memory，创建默认实例
        if self._long_term_memory is None:
            long_term_path = os.getenv("LONG_TERM_MEMORY_PATH")
            self._long_term_memory = LongTermMemory(
                storage_path=long_term_path,
            )
        
        # 构建状态机
        self._graph = self._build_graph()
        self._compiled_graph = self._graph.compile()

    def _save_to_long_term_memory(
        self,
        user_id: str,
        goal: str,
        final_response: str,
        result: Dict[str, Any],
    ):
        """
        将重要信息保存到长期记忆
        
        保存策略：
        1. 高价值的用户目标/事实
        2. 重要的执行结果
        3. 用户偏好相关内容
        """
        if not self._long_term_memory:
            return

        try:
            content_lower = goal.lower()
            memory_type = "fact"
            importance = 0.6

            preference_keywords = ["喜欢", "偏好", "常用", "习惯", "prefer", "like", "always"]
            fact_keywords = ["我是", "我叫", "我的", "live", "am", "我在"]
            knowledge_keywords = ["原理", "方法", "教程", "是什么", "how", "why", "what"]

            if any(kw in content_lower for kw in preference_keywords):
                memory_type = "preference"
                importance = 0.8
            elif any(kw in content_lower for kw in fact_keywords):
                memory_type = "fact"
                importance = 0.9
            elif any(kw in content_lower for kw in knowledge_keywords):
                memory_type = "knowledge"
                importance = 0.7

            full_memory = f"Q: {goal}\nA: {final_response[:200]}"

            self._long_term_memory.store(
                user_id=user_id,
                content=full_memory,
                memory_type=memory_type,
                importance=importance,
                keywords=self._long_term_memory._extract_keywords(goal),
                source="agent_execution",
            )

            if result.get("status") == "completed" and result.get("iteration", 0) <= 2:
                importance = min(importance + 0.1, 1.0)

        except Exception:
            pass
    
    def _build_graph(self) -> StateGraph:
        """
        构建 Agent 状态机
        
        节点：
        1. plan_node: 首次规划
        2. execute_node: 执行
        3. reflect_node: 反思
        4. replan_node: 重新规划
        5. complete_node: 完成
        
        边：
        - START → plan_node
        - plan_node → execute_node
        - execute_node → reflect_node
        - reflect_node → [execute_node | replan_node | complete_node] (条件路由)
        - replan_node → execute_node
        - complete_node → END
        """
        graph = StateGraph(AgentState)
        
        # 添加节点
        graph.add_node("plan_node", self._plan_node)
        graph.add_node("execute_node", self._execute_node)
        graph.add_node("reflect_node", self._reflect_node)
        graph.add_node("replan_node", self._replan_node)
        graph.add_node("complete_node", self._complete_node)
        
        # 添加边
        graph.add_edge(START, "plan_node")
        graph.add_edge("plan_node", "execute_node")
        graph.add_edge("execute_node", "reflect_node")
        
        # 条件路由：反思后决定继续执行、重新规划或完成
        graph.add_conditional_edges(
            "reflect_node",
            self._should_continue,
            {
                "execute": "execute_node",      # 继续执行下一个子任务
                "replanning": "replan_node",    # 重新规划
                "complete": "complete_node",    # 完成
                "failed": END,                  # 失败退出
            },
        )
        
        # 重新规划后继续执行
        graph.add_edge("replan_node", "execute_node")
        graph.add_edge("complete_node", END)
        
        return graph
    
    async def solve(
        self,
        goal: str,
        context: Optional[List[Dict[str, Any]]] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        执行 Plan-and-Execute 流程
        
        Args:
            goal: 用户目标
            context: 对话上下文
            session_id: 会话ID（用于短期记忆隔离）
        
        Returns:
            执行结果，包含：
            - final_response: 最终回答
            - plan: 执行计划
            - results: 各子任务结果
            - trace: 执行轨迹
            - status: 执行状态
            - memory_stats: 短期记忆统计
        """
        # 自动生成 session_id（如果未提供）
        if session_id is None:
            import uuid
            session_id = str(uuid.uuid4())

        # LangSmith trace 包装
        try:
            from langsmith import traceable as _traceable
        except ImportError:
            _traceable = None

        @_traceable(name="agent_solve", kind="chain", metadata={"goal": goal[:100] if goal else ""})
        async def _solve_inner(
            self_inner: "PlanExecuteAgent",
            goal_inner: str,
            context_inner: Optional[List[Dict[str, Any]]],
            session_id_inner: str,
        ) -> Dict[str, Any]:
            memory_context = self_inner._memory.get_context_for_prompt(session_id_inner)
            
            long_term_context = self_inner._long_term_memory.retrieve(
                goal_inner, user_id=session_id_inner, top_k=3
            )
            
            merged_context = memory_context.copy()
            if long_term_context:
                long_term_text = "\n".join([
                    f"- {m['content']} ({m['memory_type']}, importance={m['importance']:.2f})"
                    for m in long_term_context
                ])
                merged_context.append({
                    "role": "system",
                    "content": f"长期记忆（用户历史偏好/事实）：\n{long_term_text}",
                })
            if context_inner:
                merged_context.extend(context_inner)
            
            self_inner._memory.add_message(session_id_inner, "user", goal_inner)
            
            initial_state = create_initial_state(
                goal=goal_inner,
                max_iterations=self_inner._max_iterations,
            )
            initial_state["context"] = merged_context
            
            initial_state = add_trace(initial_state, {
                "type": "agent_started",
                "message": f"Agent 开始执行：{goal_inner}",
                "session_id": session_id_inner,
            })
            
            try:
                result = await self_inner._compiled_graph.ainvoke(initial_state)
                
                final_response = result.get("final_response", "")
                if final_response:
                    self_inner._memory.add_message(
                        session_id_inner, "assistant", final_response
                    )
                    self_inner._save_to_long_term_memory(
                        session_id_inner, goal_inner, final_response, result
                    )
                
                result = add_trace(result, {
                    "type": "agent_completed",
                    "message": "Agent 执行完成",
                    "status": result.get("status", "unknown"),
                })
                
                memory_stats = self_inner._memory.get_stats(session_id_inner)
                long_term_stats = self_inner._long_term_memory.get_stats(session_id_inner)
                
                return {
                    "final_response": result.get("final_response", ""),
                    "plan": result.get("plan", []),
                    "results": result.get("results", {}),
                    "trace": result.get("trace", []),
                    "status": result.get("status", "completed"),
                    "iteration": result.get("iteration", 0),
                    "memory_stats": {
                        "short_term": memory_stats,
                        "long_term": long_term_stats,
                    },
                }
                
            except Exception as e:
                initial_state = add_trace(initial_state, {
                    "type": "agent_failed",
                    "message": f"Agent 执行失败：{str(e)}",
                })
                
                return {
                    "final_response": f"执行过程中出现错误：{str(e)}",
                    "plan": [],
                    "results": {},
                    "trace": initial_state.get("trace", []),
                    "status": "failed",
                    "error": str(e),
                    "memory_stats": {
                        "short_term": self_inner._memory.get_stats(session_id_inner),
                        "long_term": self_inner._long_term_memory.get_stats(session_id_inner),
                    },
                }

        if _traceable:
            return await _solve_inner(self, goal, context, session_id)
        else:
            memory_context = self._memory.get_context_for_prompt(session_id)
            
            long_term_context = self._long_term_memory.retrieve(
                goal, user_id=session_id, top_k=3
            )
            
            merged_context = memory_context.copy()
            if long_term_context:
                long_term_text = "\n".join([
                    f"- {m['content']} ({m['memory_type']}, importance={m['importance']:.2f})"
                    for m in long_term_context
                ])
                merged_context.append({
                    "role": "system",
                    "content": f"长期记忆（用户历史偏好/事实）：\n{long_term_text}",
                })
            if context:
                merged_context.extend(context)
            
            self._memory.add_message(session_id, "user", goal)
            
            initial_state = create_initial_state(
                goal=goal,
                max_iterations=self._max_iterations,
            )
            initial_state["context"] = merged_context
            
            initial_state = add_trace(initial_state, {
                "type": "agent_started",
                "message": f"Agent 开始执行：{goal}",
            })
            
            try:
                result = await self._compiled_graph.ainvoke(initial_state)
                
                final_response = result.get("final_response", "")
                if final_response:
                    self._memory.add_message(session_id, "assistant", final_response)
                    self._save_to_long_term_memory(session_id, goal, final_response, result)
                
                result = add_trace(result, {
                    "type": "agent_completed",
                    "message": "Agent 执行完成",
                    "status": result.get("status", "unknown"),
                })
                
                return {
                    "final_response": result.get("final_response", ""),
                    "plan": result.get("plan", []),
                    "results": result.get("results", {}),
                    "trace": result.get("trace", []),
                    "status": result.get("status", "completed"),
                    "iteration": result.get("iteration", 0),
                    "memory_stats": {
                        "short_term": self._memory.get_stats(session_id),
                        "long_term": self._long_term_memory.get_stats(session_id),
                    },
                }
                
            except Exception as e:
                initial_state = add_trace(initial_state, {
                    "type": "agent_failed",
                    "message": f"Agent 执行失败：{str(e)}",
                })
                
                return {
                    "final_response": f"执行过程中出现错误：{str(e)}",
                    "plan": [],
                    "results": {},
                    "trace": initial_state.get("trace", []),
                    "status": "failed",
                    "error": str(e),
                    "memory_stats": {
                        "short_term": self._memory.get_stats(session_id),
                        "long_term": self._long_term_memory.get_stats(session_id),
                    },
                }
    
    async def solve_stream(
        self,
        goal: str,
        context: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        流式执行 Plan-and-Execute 流程
        
        Yields:
            Dict: 每个阶段的事件数据
        """
        initial_state = create_initial_state(
            goal=goal,
            max_iterations=self._max_iterations,
        )
        initial_state["context"] = context or []
        
        yield {
            "type": "agent_started",
            "goal": goal,
            "message": "Agent 开始执行...",
        }
        
        try:
            async for event in self._compiled_graph.astream(
                initial_state,
                stream_mode="updates",
            ):
                for node_name, node_output in event.items():
                    yield {
                        "type": "node_completed",
                        "node": node_name,
                        "data": self._serialize_state(node_output),
                    }
                    
        except Exception as e:
            yield {
                "type": "error",
                "message": str(e),
            }
        
        yield {
            "type": "agent_completed",
            "message": "Agent 执行完成",
        }
    
    def _serialize_state(self, state: Dict) -> Dict:
        """序列化状态，用于输出"""
        serialized = {}
        for key, value in state.items():
            if key == "trace":
                serialized[key] = value[-3:] if value else []
            elif isinstance(value, list) and len(value) > 10:
                serialized[key] = value[:10] + [{"...": f"省略 {len(value) - 10} 项"}]
            else:
                serialized[key] = value
        return serialized
    
    async def _plan_node(self, state: AgentState) -> AgentState:
        """
        规划节点（首次规划）
        
        职责：
        1. 仅处理首次规划，调用 plan() 生成初始计划
        2. 初始化规划次数 iteration = 1
        """
        goal = state["goal"]
        context = state.get("context", [])
        completed = state.get("completed", [])
        
        # 获取已完成任务的描述
        completed_descriptions = [
            task.get("description", "") for task in completed
        ]
        
        try:
            # 首次规划：使用 plan() 方法
            plan = await self._planner.plan(
                goal=goal,
                context=context,
                completed_tasks=completed_descriptions,
            )
            
            # 首次规划设置为第 1 次规划
            state["iteration"] = 1
            
            state = add_trace(state, {
                "type": "plan_created",
                "message": f"首次规划完成：{len(plan.sub_tasks)} 个子任务（第 1 次规划）",
                "plan": [
                    {"id": t.id, "description": t.description}
                    for t in plan.sub_tasks
                ],
            })
            
            # 更新状态
            state["plan"] = [task.model_dump() for task in plan.sub_tasks]
            state["status"] = "executing"
            state["current_step"] = 0
            
        except Exception as e:
            state["status"] = "failed"
            state = add_trace(state, {
                "type": "plan_failed",
                "message": f"规划失败：{str(e)}",
            })
        
        return state
    
    async def _replan_node(self, state: AgentState) -> AgentState:
        """
        重新规划节点
        
        职责：
        1. 基于当前执行结果调整计划
        2. 调用 replan() 方法
        3. 更新规划次数 iteration += 1
        """
        goal = state["goal"]
        existing_plan = state.get("plan", [])
        results = state.get("results", {})
        failed_task_id = state.get("failed_task_id")
        
        try:
            # 重新规划：使用 replan() 方法
            previous_plan = Plan(
                sub_tasks=[SubTaskPlan(**t) for t in existing_plan if isinstance(t, dict)],
                overall_strategy="",
                success_criteria=[],
            )
            
            plan = await self._planner.replan(
                goal=goal,
                current_plan=previous_plan,
                execution_results=results,
                failed_task_id=failed_task_id,
            )
            
            # 重新规划时增加规划次数
            state["iteration"] = state.get("iteration", 0) + 1
            
            state = add_trace(state, {
                "type": "replanning",
                "message": f"重新规划完成：{len(plan.sub_tasks)} 个子任务（第 {state['iteration']} 次规划）",
                "failed_task_id": failed_task_id,
                "plan": [
                    {"id": t.id, "description": t.description}
                    for t in plan.sub_tasks
                ],
            })
            
            # 更新状态
            state["plan"] = [task.model_dump() for task in plan.sub_tasks]
            state["status"] = "executing"
            state["current_step"] = 0
            
            # 清除失败任务ID
            state["failed_task_id"] = None
            
        except Exception as e:
            state["status"] = "failed"
            state = add_trace(state, {
                "type": "replan_failed",
                "message": f"重新规划失败：{str(e)}",
            })
        
        return state
    
    async def _execute_node(self, state: AgentState) -> AgentState:
        """
        执行节点
        
        职责：
        1. 从计划中取出当前步骤
        2. 执行子任务
        3. 收集执行结果
        """
        plan = state.get("plan", [])
        current_step = state.get("current_step", 0)
        results = state.get("results", {})
        goal = state["goal"]
        
        if current_step >= len(plan):
            # 所有任务已完成
            state["status"] = "reflecting"
            return state
        
        # 获取当前子任务
        sub_task = plan[current_step]
        
        # 执行子任务
        try:
            result = await self._executor.execute_sub_task(
                sub_task=sub_task,
                context=state.get("context", []),
                goal=goal,
            )
            
            # 更新结果
            task_id = sub_task.get("id", f"task_{current_step}")
            results[task_id] = result.result if result.success else f"执行失败：{result.error}"
            
            state["results"] = results
            
            # 添加追踪
            state = add_trace(state, {
                "type": "task_executed",
                "task_id": task_id,
                "success": result.success,
                "duration_ms": result.duration_ms,
                "message": f"执行任务 {task_id}：{result.result[:100]}" if result.success else f"任务 {task_id} 失败",
            })
            
        except Exception as e:
            task_id = sub_task.get("id", f"task_{current_step}")
            results[task_id] = f"执行异常：{str(e)}"
            state["results"] = results
            
            state = add_trace(state, {
                "type": "task_failed",
                "task_id": task_id,
                "error": str(e),
            })
        
        # 更新进度
        state["current_step"] = current_step + 1
        
        return state
    
    async def _reflect_node(self, state: AgentState) -> AgentState:
        """
        反思节点
        
        职责：
        1. 评估当前执行结果
        2. 判断是否需要重新规划
        3. 记录反思次数（不增加规划次数）
        """
        # 只记录反思次数，不增加规划次数（规划次数由 _plan_node 管理）
        state["reflection_count"] = state.get("reflection_count", 0) + 1
        
        plan = state.get("plan", [])
        results = state.get("results", {})
        current_step = state.get("current_step", 0)
        goal = state["goal"]
        
        # 获取最近执行的任务
        if current_step > 0 and current_step <= len(plan):
            recent_task = plan[current_step - 1]
            task_id = recent_task.get("id", f"task_{current_step - 1}")
            execution_result = {
                "task_id": task_id,
                "success": task_id in results,
                "result": results.get(task_id, ""),
                "error": None,
            }
            
            # 反思最近的任务
            reflection = await self._reflector.reflect(
                sub_task=recent_task,
                execution_result=execution_result,
                goal=goal,
            )
            
            # 添加追踪
            state = add_trace(state, {
                "type": "reflection",
                "task_id": task_id,
                "passed": reflection.passed,
                "score": reflection.score,
                "need_replan": reflection.need_replan,
                "feedback": reflection.feedback[:100],
                "reflection_count": state["reflection_count"],
            })
            
            # 如果需要重新规划且未超过最大迭代次数
            if reflection.need_replan and state.get("iteration", 0) < self._max_iterations:
                state["status"] = "planning"
                state["failed_task_id"] = task_id  # 记录失败任务ID供 plan_node 使用
                # 保留已完成的任务
                state["plan"] = plan[:current_step - 1]
                state["current_step"] = len(state["plan"])
                return state
        
        # 检查是否还有待执行的任务
        if current_step < len(plan):
            state["status"] = "executing"
        else:
            # 所有任务已完成，检查目标完成度
            goal_check = await self._reflector.check_goal_completion(
                goal=goal,
                completed_results=results,
                use_llm=True,
            )
            
            state = add_trace(state, {
                "type": "goal_check",
                "completed": goal_check.get("completed", False),
                "progress": goal_check.get("progress", 0),
                "message": goal_check.get("reason", ""),
            })
            
            if goal_check.get("completed", False) or state.get("iteration", 0) >= self._max_iterations:
                state["status"] = "completing"
            else:
                # 目标未完全达成，重新规划
                state["status"] = "planning"
                state["failed_task_id"] = None  # 没有特定失败任务
        
        return state
    
    async def _complete_node(self, state: AgentState) -> AgentState:
        """
        完成节点
        
        职责：
        1. 汇总所有执行结果
        2. 生成最终回答
        """
        results = state.get("results", {})
        goal = state["goal"]
        
        # 生成最终回答
        final_response = await self._generate_final_response(goal, results, state.get("context", []))
        
        state["final_response"] = final_response
        state["status"] = "completed"
        
        # 添加最终追踪
        state = add_trace(state, {
            "type": "agent_completed",
            "message": "Agent 执行完成",
            "response_length": len(final_response),
        })
        
        return state
    
    async def _generate_final_response(
        self,
        goal: str,
        results: Dict[str, str],
        context: List[Dict[str, Any]],
    ) -> str:
        """
        生成最终回答
        
        汇总所有子任务的执行结果，生成连贯的最终答案。
        """
        results_summary = ""
        for task_id, result in results.items():
            results_summary += f"\n### {task_id}\n{result[:500]}\n"
        
        final_prompt = f"""请根据以下执行结果，生成一个完整、连贯的最终回答。

## 用户目标
{goal}

## 执行结果汇总
{results_summary}

## 要求
1. 整合所有执行结果
2. 形成结构清晰的最终回答
3. 如果有执行失败的任务，诚实说明
4. 回答应简洁明了，重点突出"""
        
        try:
            response = await self._llm.ainvoke([{"role": "user", "content": final_prompt}])
            response_text = response.content if hasattr(response, 'content') else str(response)
            return response_text
        except Exception as e:
            # 如果生成失败，直接返回结果汇总
            return f"【执行完成，但最终回答生成失败】\n\n执行结果汇总：\n{results_summary}\n\n错误信息：{str(e)}"
    
    def _should_continue(self, state: AgentState) -> str:
        """
        条件路由判断
        
        根据当前状态决定下一步：
        - execute: 继续执行下一个子任务
        - replanning: 重新规划
        - complete: 所有任务完成
        - failed: 失败退出
        """
        status = state.get("status", "")
        iteration = state.get("iteration", 0)
        
        # 超过最大迭代次数，强制完成
        if iteration >= self._max_iterations:
            if status == "completing":
                return "complete"
            return "complete"
        
        # 根据当前状态路由
        if status == "executing":
            return "execute"
        elif status == "planning":
            return "replanning"
        elif status == "completing":
            return "complete"
        elif status == "completed":
            return "complete"
        elif status == "failed":
            return "failed"
        else:
            # 默认继续执行
            return "execute"


async def demo():
    """
    演示 Plan-and-Execute Agent 的使用
    """
    print("=" * 60)
    print("Plan-and-Execute Agent 演示")
    print("=" * 60)
    
    # 初始化 Agent
    agent = PlanExecuteAgent(max_iterations=3)
    
    # 执行示例任务
    goal = "分析2024年Q1销售数据，找出TOP3产品，并给出营销建议"
    
    print(f"\n🎯 目标: {goal}")
    print("\n⏳ Agent 开始执行...")
    
    try:
        # 流式执行
        async for event in agent.solve_stream(goal):
            event_type = event.get("type", "")
            
            if event_type == "agent_started":
                print(f"\n🤖 Agent 启动: {event.get('message')}")
            
            elif event_type == "node_completed":
                node = event.get("node", "")
                data = event.get("data", {})
                print(f"   ✅ 节点完成: {node}")
            
            elif event_type == "agent_completed":
                print(f"\n🎉 {event.get('message')}")
            
            elif event_type == "error":
                print(f"\n❌ 错误: {event.get('message')}")
        
        # 获取完整结果
        result = await agent.solve(goal)
        
        print("\n" + "=" * 60)
        print("执行结果")
        print("=" * 60)
        print(f"\n📊 状态: {result.get('status')}")
        print(f"🔄 迭代次数: {result.get('iteration')}")
        print(f"\n📝 最终回答:")
        print(result.get("final_response", "")[:500])
        print("\n📈 执行轨迹（前5条）:")
        for trace in result.get("trace", [])[:5]:
            print(f"   - {trace.get('type')}: {trace.get('message', '')[:80]}")
    
    except Exception as e:
        print(f"\n❌ 演示失败: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(demo())
