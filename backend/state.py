"""
Agent 状态模型定义
==================

本模块定义了 Agent 的状态数据结构，包括：
1. SubTask：子任务数据结构
2. AgentState：Agent 运行时的完整状态

设计思想：
- TypedDict 用于轻量级类型提示，便于 LangGraph StateGraph 使用
- Pydantic BaseModel 用于严格运行时校验
- 状态分离：当前状态、历史状态、中间结果分别存储
"""

from typing import TypedDict, List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field


class SubTask(BaseModel):
    """
    子任务数据结构
    
    表示一个可独立执行的最小任务单元。
    """
    id: str = Field(description="子任务唯一ID")
    description: str = Field(description="子任务描述（自然语言）")
    status: Literal["pending", "executing", "completed", "failed"] = Field(
        default="pending",
        description="任务状态：待执行/执行中/已完成/失败"
    )
    result: Optional[str] = Field(default=None, description="执行结果")
    dependencies: List[str] = Field(default_factory=list, description="依赖的前置子任务ID列表")


class AgentState(TypedDict, total=False):
    """
    Agent 运行时状态
    
    使用 TypedDict 是因为：
    1. LangGraph 的 StateGraph 接受 TypedDict 作为状态类型
    2. TypedDict 比 Pydantic 更轻量，适合高频读写
    3. total=False 表示所有字段都是可选的，便于增量更新
    
    状态流转：
    goal → plan → execute → reflect → replan → complete
    """
    # === 核心目标 ===
    goal: str  # 用户的最终目标
    
    # === 规划相关 ===
    plan: List[Dict[str, Any]]  # 当前执行计划（子任务列表）
    current_step: int  # 当前执行到第几步
    
    # === 执行相关 ===
    completed: List[Dict[str, Any]]  # 已完成的子任务
    results: Dict[str, str]  # 各子任务的执行结果
    
    # === 对话上下文 ===
    context: List[Dict[str, Any]]  # 对话历史消息
    
    # === 反思相关 ===
    reflections: List[Dict[str, Any]]  # 历史反思记录
    
    # === 控制参数 ===
    iteration: int  # 当前迭代次数
    max_iterations: int  # 最大迭代次数（防死循环）
    status: str  # planning/executing/reflecting/completing/completed/failed
    
    # === 最终输出 ===
    final_response: Optional[str]  # 最终生成的回答
    
    # === 追踪信息 ===
    trace: List[Dict[str, Any]]  # 执行轨迹


class SubTaskModel(BaseModel):
    """
    子任务的 Pydantic 模型（用于输入验证）
    
    与 SubTask 类似，但用于外部输入的严格校验。
    """
    id: str
    description: str
    status: str = "pending"
    result: Optional[str] = None
    dependencies: List[str] = []


def create_initial_state(goal: str, max_iterations: int = 10) -> AgentState:
    """
    创建 Agent 初始状态
    
    Args:
        goal: 用户的最终目标
        max_iterations: 最大迭代次数
    
    Returns:
        初始化后的 AgentState
    """
    return AgentState(
        goal=goal,
        plan=[],
        current_step=0,
        completed=[],
        results={},
        context=[],
        reflections=[],
        iteration=0,
        max_iterations=max_iterations,
        status="planning",
        final_response=None,
        trace=[],
    )


def add_trace(state: AgentState, trace_event: Dict[str, Any]) -> AgentState:
    """
    向状态中添加追踪事件
    
    Args:
        state: 当前 Agent 状态
        trace_event: 追踪事件数据
    
    Returns:
        更新后的 Agent 状态
    """
    traces = state.get("trace", [])
    traces.append({
        **trace_event,
        "timestamp": __import__("datetime").datetime.now().isoformat(),
        "iteration": state.get("iteration", 0),
    })
    state["trace"] = traces
    return state
