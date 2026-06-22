"""
智能路由器 Agent v2 - 智能调度器
==================================

升级后的智能调度器，实现基于任务特征的智能路由。

核心功能：
1. 任务分类器（规则+轻量LLM结合）
   - 关键规则优先：关键词匹配快速路由
   - LLM兜底：模糊任务用小型LLM判断复杂度和类型
2. 回退机制：首选Agent失败时自动降级
3. 统一会话ID：保证多Agent协作上下文连贯
4. Agent间协作：支持知识Agent输出作为分析Agent输入

设计原则：
- 规则优先：能通过规则匹配的尽量不用LLM
- 轻量高效：只在必要时调用小型LLM
- 容错可靠：多层回退保证任务完成
- 可扩展：支持添加新的Agent和分类规则
"""

import os
import json
import asyncio
from typing import List, Optional, Dict, Any, Literal

from pydantic import BaseModel, Field


# ============================================================
# 任务分类结果
# ============================================================

class TaskClassification(BaseModel):
    """
    任务分类结果
    """
    task_type: Literal["knowledge", "plan", "hybrid", "unknown"]
    complexity: Literal["simple", "medium", "complex"]
    confidence: float = Field(ge=0, le=1, description="分类置信度")
    reasoning: str = Field(description="分类理由")
    requires_multiple_agents: bool = Field(description="是否需要多个Agent协作")
    suggested_workflow: Optional[List[str]] = Field(default=None, description="建议的Agent协作流程")


# ============================================================
# 任务分类器
# ============================================================

class TaskClassifier:
    """
    任务分类器
    
    采用规则+轻量LLM结合的策略进行任务分类。
    规则优先，避免过度依赖LLM增加延迟。
    """
    
    # 知识库任务关键词
    _KNOWLEDGE_KEYWORDS = [
        "知识", "问答", "RAG", "检索", "查询", "搜索",
        "什么是", "是什么", "如何", "怎么", "为什么", "解释", "说明",
        "法律", "合同", "条款", "规则", "规定", "政策",
        "概念", "术语", "定义", "原理", "介绍",
    ]

    # 规划执行任务关键词（分析、规划、多步骤等）
    _PLAN_KEYWORDS = [
        "分析", "统计", "计算", "预测", "趋势", "对比",
        "规划", "计划", "方案", "步骤", "流程",
        "报告", "生成", "整理", "总结", "概括",
        "设计", "开发", "实现", "构建", "搭建",
        "求和", "平均", "最大", "最小", "分布",
        "增长", "下降", "波动", "变化", "比例", "百分比",
    ]
    
    # 复杂度判断关键词
    _COMPLEXITY_INDICATORS = {
        "simple": ["简单", "基础", "直接", "快速", "单个", "一个"],
        "complex": [
            "综合", "全面", "详细", "复杂", "系统", "深入",
            "多个", "多方面", "不同", "对比", "结合", "整合",
            "同时", "并且", "以及", "而且", "然后", "接着",
            "先...再", "首先...然后", "一方面...另一方面",
        ],
    }
    
    def __init__(self, llm=None):
        """
        初始化任务分类器
        
        Args:
            llm: 小型LLM实例（用于模糊任务分类，可选）
        """
        self._llm = llm
        self._rule_stats = {"rule_matches": 0, "llm_falls": 0}
    
    def classify(self, task: str, context: Optional[List[Dict[str, Any]]] = None) -> TaskClassification:
        """
        分类任务类型
        
        采用规则优先策略：
        1. 先用关键词规则匹配
        2. 规则无法明确分类时，使用LLM兜底
        3. 返回分类结果
        
        Args:
            task: 任务描述
            context: 上下文（可选）
        
        Returns:
            TaskClassification: 任务分类结果
        """
        # Step 1: 规则匹配
        rule_result = self._rule_based_classify(task)
        
        # 如果规则明确匹配（置信度高），直接返回
        if rule_result.confidence >= 0.6:
            self._rule_stats["rule_matches"] += 1
            return rule_result
        
        # Step 2: LLM兜底（如果有LLM）
        if self._llm:
            llm_result = self._llm_based_classify(task, context)
            self._rule_stats["llm_falls"] += 1
            return llm_result
        
        # Step 3: 规则低置信度结果
        self._rule_stats["rule_matches"] += 1
        return rule_result
    
    def _rule_based_classify(self, task: str) -> TaskClassification:
        """
        基于规则的任务分类
        """
        task_lower = task.lower()
        
        # 计算各类关键词匹配得分
        knowledge_score = self._calculate_keyword_score(task_lower, self._KNOWLEDGE_KEYWORDS)
        plan_score = self._calculate_keyword_score(task_lower, self._PLAN_KEYWORDS)

        # 检查复杂度
        complexity = self._detect_complexity(task)

        # 判断任务类型
        scores = {
            "knowledge": knowledge_score,
            "plan": plan_score,
        }
        
        max_score = max(scores.values())
        max_type = max(scores, key=scores.get)
        
        # 检查是否需要多Agent协作
        requires_multiple = self._check_hybrid_task(task, scores)
        
        if requires_multiple:
            return TaskClassification(
                task_type="hybrid",
                complexity=complexity,
                confidence=max_score / 10,
                reasoning=f"检测到多种任务类型关键词，需要多Agent协作。得分: {scores}",
                requires_multiple_agents=True,
                suggested_workflow=self._suggest_workflow(task, scores),
            )
        
        if max_score == 0:
            return TaskClassification(
                task_type="unknown",
                complexity=complexity,
                confidence=0.0,
                reasoning="未检测到明确的任务类型关键词",
                requires_multiple_agents=False,
            )
        
        confidence = min(max_score / 5, 0.95)
        
        return TaskClassification(
            task_type=max_type,
            complexity=complexity,
            confidence=confidence,
            reasoning=f"基于关键词匹配的{max_type}分类，得分: {max_score}",
            requires_multiple_agents=False,
        )
    
    def _calculate_keyword_score(self, task_lower: str, keywords: List[str]) -> int:
        """计算关键词匹配得分"""
        score = 0
        for keyword in keywords:
            keyword_lower = keyword.lower()
            if keyword_lower in task_lower:
                # 精确匹配加高分
                score += 3
            # 子串匹配加低分
            elif any(kw in task_lower for kw in keyword_lower.split()):
                score += 1
        return score
    
    def _detect_complexity(self, task: str) -> str:
        """检测任务复杂度"""
        task_lower = task.lower()
        
        # 检查复杂指标
        for keyword in self._COMPLEXITY_INDICATORS["complex"]:
            if keyword.lower() in task_lower:
                return "complex"
        
        # 检查简单指标
        for keyword in self._COMPLEXITY_INDICATORS["simple"]:
            if keyword.lower() in task_lower:
                return "simple"
        
        # 默认中等复杂度
        return "medium"
    
    def _check_hybrid_task(self, task: str, scores: Dict[str, int]) -> bool:
        """检查是否为混合任务"""
        # 如果多个类型都有高分，可能需要多Agent协作
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        if len(sorted_scores) >= 2:
            top_score = sorted_scores[0][1]
            second_score = sorted_scores[1][1]
            
            # 如果前两个类型分数都较高
            if top_score >= 3 and second_score >= 2:
                return True
        
        return False
    
    def _suggest_workflow(self, task: str, scores: Dict[str, int]) -> List[str]:
        """
        根据任务类型和得分建议协作工作流
        """
        workflow = []
        sorted_types = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        for task_type, score in sorted_types:
            if score > 0:
                if task_type == "knowledge":
                    workflow.append("knowledge_agent")
                elif task_type == "plan":
                    workflow.append("plan_execute_agent")
        
        return workflow[:2]
    
    def _llm_based_classify(
        self,
        task: str,
        context: Optional[List[Dict[str, Any]]] = None,
    ) -> TaskClassification:
        """
        基于LLM的任务分类（兜底策略）
        """
        classification_prompt = f"""请分析以下任务，并判断其类型和复杂度。

任务描述：{task}

请判断：
1. 任务类型：knowledge（知识问答）、plan（规划执行）、hybrid（混合）
2. 复杂度：simple（简单）、medium（中等）、complex（复杂）
3. 是否需要多个Agent协作
4. 判断理由

返回JSON格式：
{{
    "task_type": "knowledge/plan/hybrid",
    "complexity": "simple/medium/complex",
    "confidence": 0.0-1.0,
    "reasoning": "判断理由",
    "requires_multiple_agents": true/false,
    "suggested_workflow": ["agent1", "agent2"]
}}"""
        
        try:
            response = self._llm.invoke([
                {"role": "system", "content": "你是一个任务分类器，负责分析任务类型和复杂度。"},
                {"role": "user", "content": classification_prompt},
            ])
            
            # 解析LLM响应
            if hasattr(response, 'content'):
                content = response.content
                if isinstance(content, list):
                    content = "".join(content)
            
            # 尝试提取JSON
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            
            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
                result = json.loads(json_str)
                
                return TaskClassification(
                    task_type=result.get("task_type", "unknown"),
                    complexity=result.get("complexity", "medium"),
                    confidence=float(result.get("confidence", 0.5)),
                    reasoning=result.get("reasoning", "LLM分类结果"),
                    requires_multiple_agents=result.get("requires_multiple_agents", False),
                    suggested_workflow=result.get("suggested_workflow"),
                )
        except (json.JSONDecodeError, AttributeError) as e:
            pass
        
        # LLM失败时返回低置信度默认分类
        return TaskClassification(
            task_type="unknown",
            complexity="medium",
            confidence=0.3,
            reasoning="LLM分类失败，返回默认分类",
            requires_multiple_agents=False,
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """获取分类统计"""
        return {
            **self._rule_stats,
            "total": self._rule_stats["rule_matches"] + self._rule_stats["llm_falls"],
        }


# ============================================================
# 智能路由器（智能调度器）
# ============================================================

class SmartRouterAgent:
    """
    智能路由器 Agent v2
    
    作为智能调度器，负责：
    1. 任务分类（规则+LLM）
    2. Agent选择和调度
    3. 回退机制
    4. 会话ID管理
    5. Agent间协作
    """
    
    def __init__(
        self,
        llm=None,
        temperature: float = 0.1,
        fallback_agent=None,
    ):
        """
        初始化智能路由器
        
        Args:
            llm: LLM实例（可选）
            temperature: LLM温度
            fallback_agent: 回退Agent（通用PlanExecuteAgent）
        """
        # 任务分类器
        self._classifier = TaskClassifier(llm=llm)
        
        # Agent注册表
        self._agents: Dict[str, Any] = {}
        
        # 回退Agent
        self._fallback_agent = fallback_agent
        
        # 路由历史
        self._route_history: List[Dict[str, Any]] = []
        
        # 会话ID映射（保证同一用户使用同一session）
        self._session_map: Dict[str, str] = {}
    
    def register_agent(self, name: str, agent: Any):
        """
        注册专家Agent
        
        Args:
            name: Agent名称
            agent: Agent实例
        """
        self._agents[name] = agent
    
    def unregister_agent(self, name: str):
        """
        注销专家Agent
        """
        if name in self._agents:
            del self._agents[name]
    
    def get_registered_agents(self) -> Dict[str, Any]:
        """获取所有注册的Agent"""
        return {name: agent.get_info() for name, agent in self._agents.items()}
    
    async def route_and_execute(
        self,
        query: str,
        user_id: str = "default_user",
        session_id: Optional[str] = None,
        context: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        路由并执行任务
        
        主入口方法，实现完整的智能调度流程。
        
        Args:
            query: 用户查询
            user_id: 用户ID
            session_id: 会话ID（可选，会自动生成或复用）
            context: 上下文信息
        
        Returns:
            Dict: 执行结果
        """
        # Step 1: 获取/创建会话ID
        session_id = self._get_or_create_session(user_id, session_id)
        
        # Step 2: 任务分类
        classification = self._classifier.classify(query, context)
        
        # Step 3: 选择Agent并执行
        if classification.requires_multiple_agents and classification.suggested_workflow:
            result = await self._execute_hybrid(
                query, classification, session_id, context, user_id=user_id
            )
        else:
            result = await self._execute_single(
                query, classification, session_id, context, user_id=user_id
            )
        
        # Step 4: 记录路由历史
        self._route_history.append({
            "query": query,
            "user_id": user_id,
            "session_id": session_id,
            "classification": classification.model_dump(),
            "result_summary": {
                "success": result.get("success", False),
                "agent_used": result.get("agent_used", ""),
                "fallback_used": result.get("fallback_used", False),
            },
        })
        
        return result
    
    def _get_or_create_session(self, user_id: str, session_id: Optional[str]) -> str:
        """
        获取或创建会话ID
        
        保证同一用户的会话连贯。
        """
        if session_id:
            # 显式指定的session_id
            self._session_map[user_id] = session_id
            return session_id
        
        if user_id in self._session_map:
            # 复用已有session
            return self._session_map[user_id]
        
        # 创建新session
        import uuid
        new_session = str(uuid.uuid4())
        self._session_map[user_id] = new_session
        return new_session
    
    async def _execute_single(
        self,
        query: str,
        classification: TaskClassification,
        session_id: str,
        context: Optional[List[Dict[str, Any]]],
        user_id: str = "default_user",
    ) -> Dict[str, Any]:
        """
        执行单Agent任务
        """
        # 选择Agent
        agent_name = self._map_classification_to_agent(classification.task_type)
        
        if agent_name and agent_name in self._agents:
            agent = self._agents[agent_name]
            
            # 检查Agent是否能处理
            if agent.can_handle(query):
                # 执行任务
                task_data = self._build_task_data(
                    query, session_id, context, user_id=user_id
                )
                result = await agent.execute(task_data)
                
                return {
                    "success": True,
                    "result": result.get("result", ""),
                    "agent_used": agent_name,
                    "task_type": classification.task_type,
                    "complexity": classification.complexity,
                    "session_id": session_id,
                    "trace": result.get("trace", []),
                    "metadata": result.get("metadata", {}),
                }
        
        # 回退机制
        return await self._fallback_execution(
            query, classification, session_id, context, agent_name, user_id=user_id
        )
    
    async def _execute_hybrid(
        self,
        query: str,
        classification: TaskClassification,
        session_id: str,
        context: Optional[List[Dict[str, Any]]],
        user_id: str = "default_user",
    ) -> Dict[str, Any]:
        """
        执行多Agent协作任务
        
        支持Agent间数据传递。
        """
        workflow = classification.suggested_workflow or []
        results = []
        accumulated_context = context or []
        
        for agent_name in workflow:
            if agent_name not in self._agents:
                continue
            
            agent = self._agents[agent_name]
            
            # 构建任务数据（包含前序Agent的结果）
            task_data = self._build_task_data(
                query, session_id, accumulated_context, user_id=user_id
            )
            
            try:
                result = await agent.execute(task_data)
                
                if result.get("result"):
                    results.append({
                        "agent": agent_name,
                        "result": result["result"],
                        "success": True,
                    })
                    
                    # 将当前结果添加到累积上下文，供后续Agent使用
                    accumulated_context.append({
                        "role": "assistant",
                        "content": f"[{agent_name}输出]: {result['result']}",
                    })
                else:
                    results.append({
                        "agent": agent_name,
                        "result": "",
                        "success": False,
                    })
                    
            except Exception as e:
                results.append({
                    "agent": agent_name,
                    "result": str(e),
                    "success": False,
                })
        
        # 汇总结果
        successful_results = [r for r in results if r["success"]]
        
        if successful_results:
            # 生成汇总文本
            summary_parts = []
            for r in successful_results:
                summary_parts.append(f"【{r['agent']}】{r['result']}")
            
            return {
                "success": True,
                "result": "\n\n".join(summary_parts),
                "agent_used": "hybrid",
                "task_type": classification.task_type,
                "complexity": classification.complexity,
                "session_id": session_id,
                "sub_results": results,
                "collaboration_workflow": workflow,
            }
        
        # 全部失败，回退
        return await self._fallback_execution(
            query, classification, session_id, context, None, user_id=user_id
        )
    
    async def _fallback_execution(
        self,
        query: str,
        classification: TaskClassification,
        session_id: str,
        context: Optional[List[Dict[str, Any]]],
        failed_agent: Optional[str] = None,
        user_id: str = "default_user",
    ) -> Dict[str, Any]:
        """
        回退执行
        
        当首选Agent失败或无法处理时，使用回退Agent。
        """
        # 记录失败原因
        fallback_reason = "首选Agent无法处理"
        if failed_agent:
            fallback_reason = f"Agent {failed_agent} 无法处理"
        
        # 尝试其他可用Agent
        for name, agent in self._agents.items():
            if name == failed_agent:
                continue
            
            if agent.can_handle(query):
                task_data = self._build_task_data(
                    query, session_id, context, user_id=user_id
                )
                result = await agent.execute(task_data)
                
                return {
                    "success": result.get("result") is not None,
                    "result": result.get("result", ""),
                    "agent_used": name,
                    "fallback_used": True,
                    "fallback_reason": fallback_reason,
                    "task_type": classification.task_type,
                    "session_id": session_id,
                    "trace": result.get("trace", []),
                    "metadata": result.get("metadata", {}),
                }
        
        # 如果注册的Agent都无法处理，使用兜底Agent
        if self._fallback_agent:
            task_data = self._build_task_data(
                query, session_id, context, user_id=user_id
            )
            result = await self._fallback_agent.execute(task_data)
            
            return {
                "success": result.get("result") is not None,
                "result": result.get("result", ""),
                "agent_used": "fallback",
                "fallback_used": True,
                "fallback_reason": f"{fallback_reason}，使用兜底Agent",
                "task_type": classification.task_type,
                "session_id": session_id,
                "trace": result.get("trace", []),
                "metadata": result.get("metadata", {}),
            }
        
        # 所有回退都失败
        return {
            "success": False,
            "result": "抱歉，目前没有可用的Agent来处理您的请求。",
            "agent_used": None,
            "fallback_used": True,
            "fallback_reason": f"{fallback_reason}，且无可用回退Agent",
            "task_type": classification.task_type,
            "session_id": session_id,
            "error": "no_available_agent",
        }
    
    def _map_classification_to_agent(self, task_type: str) -> Optional[str]:
        """
        将任务类型映射到Agent名称
        """
        mapping = {
            "knowledge": "knowledge_react_agent",
            "plan": "plan_execute_agent",
            "hybrid": None,  # 混合任务需要多Agent
            "unknown": None,  # 未知类型需要回退
        }
        return mapping.get(task_type)
    
    def _build_task_data(
        self,
        query: str,
        session_id: str,
        context: Optional[List[Dict[str, Any]]] = None,
        user_id: str = "default_user",
    ) -> Dict[str, Any]:
        """
        构建统一的任务数据
        """
        from backend.agent.base_agent_interface import TaskData
        
        return TaskData.create(
            description=query,
            user_id=user_id,
            session_id=session_id,
            context=context or [],
        )
    
    async def route_and_execute_stream(
        self,
        query: str,
        user_id: str = "default_user",
        session_id: Optional[str] = None,
        context: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        流式路由并执行任务
        """
        from backend.agent.base_agent_interface import ResultData
        
        # 获取会话ID
        session_id = self._get_or_create_session(user_id, session_id)
        
        # 任务分类
        classification = self._classifier.classify(query, context)
        
        # 发送开始事件
        yield ResultData.create_stream_event(
            "start",
            task_id="routing_" + session_id,
            session_id=session_id,
            classification=classification.model_dump(),
        )
        
        # 选择并执行Agent
        agent_name = self._map_classification_to_agent(classification.task_type)
        
        if agent_name and agent_name in self._agents:
            agent = self._agents[agent_name]
            
            if agent.can_handle(query) and hasattr(agent, 'execute_stream'):
                task_data = self._build_task_data(query, session_id, context, user_id=user_id)
                
                try:
                    async for event in agent.execute_stream(task_data):
                        yield event
                except Exception as e:
                    yield ResultData.create_stream_event("error", error=str(e))
            else:
                # 不支持流式，使用同步执行
                task_data = self._build_task_data(query, session_id, context, user_id=user_id)
                result = await agent.execute(task_data)
                
                yield ResultData.create_stream_event("content", content=result.get("result", ""))
                yield ResultData.create_stream_event("end")
        else:
            # 回退
            yield ResultData.create_stream_event(
                "fallback",
                message="使用回退Agent处理",
            )
            
            fallback_result = await self._fallback_execution(
                query, classification, session_id, context, agent_name, user_id=user_id
            )
            
            yield ResultData.create_stream_event(
                "content",
                content=fallback_result.get("result", ""),
            )
            yield ResultData.create_stream_event("end")
    
    def get_route_history(self) -> List[Dict[str, Any]]:
        """获取路由历史"""
        return self._route_history
    
    def get_classifier_stats(self) -> Dict[str, Any]:
        """获取分类器统计"""
        return self._classifier.get_stats()
    
    def clear_history(self):
        """清除路由历史"""
        self._route_history = []
    
    def clear_sessions(self):
        """清除会话映射"""
        self._session_map.clear()
