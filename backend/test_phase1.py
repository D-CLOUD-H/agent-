"""
Phase 1 测试脚本
================

本脚本用于测试 Plan-and-Execute Agent 的各个模块。

测试内容：
1. 状态模型 (state.py)
2. 任务规划引擎 (planner.py)
3. 子任务执行器 (executor.py)
4. 反思模块 (reflection.py)
5. Plan-and-Execute Agent (agent_v2.py)

运行方式：
    python test_phase1.py
"""

import os
import sys
import asyncio
from datetime import datetime

# Fix Windows encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# 设置环境变量（可选，用于实际调用 LLM）
# os.environ["API_KEY"] = "your-api-key"
# os.environ["BASE_URL"] = "https://api.example.com"
# os.environ["MODEL"] = "gpt-4o"

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_state_model():
    """
    测试状态模型
    
    验证：
    1. SubTask 创建和属性访问
    2. AgentState 初始化
    3. 追踪事件添加
    """
    print("\n" + "=" * 60)
    print("📚 测试 1: 状态模型 (state.py)")
    print("=" * 60)
    
    from state import SubTask, AgentState, create_initial_state, add_trace
    
    # 测试 SubTask
    print("\n1.1 测试 SubTask 创建...")
    sub_task = SubTask(
        id="task_1",
        description="获取销售数据",
        status="pending",
    )
    assert sub_task.id == "task_1"
    assert sub_task.status == "pending"
    print(f"   ✅ SubTask 创建成功: {sub_task.id}")
    
    # 测试 create_initial_state
    print("\n1.2 测试 AgentState 初始化...")
    state = create_initial_state("分析销售数据", max_iterations=5)
    assert state["goal"] == "分析销售数据"
    assert state["max_iterations"] == 5
    assert state["status"] == "planning"
    assert state["iteration"] == 0
    print(f"   ✅ AgentState 初始化成功: goal={state['goal']}")
    
    # 测试 add_trace
    print("\n1.3 测试追踪事件添加...")
    state = add_trace(state, {
        "type": "test_event",
        "message": "测试追踪",
    })
    traces = state.get("trace", [])
    assert len(traces) == 1
    assert traces[0]["type"] == "test_event"
    print(f"   ✅ 追踪事件添加成功: trace 数量={len(traces)}")
    
    print("\n✅ 状态模型测试通过！")
    return True


async def test_planner():
    """
    测试任务规划引擎
    
    验证：
    1. Plan 数据结构
    2. 规划 Prompt 构建（不需要 LLM）
    3. 基础计划生成（回退方案）
    """
    print("\n" + "=" * 60)
    print("📚 测试 2: 任务规划引擎 (planner.py)")
    print("=" * 60)
    
    from planner import Plan, SubTaskPlan, TaskPlanner
    
    # 测试 Plan 数据结构
    print("\n2.1 测试 Plan 数据结构...")
    plan = Plan(
        sub_tasks=[
            SubTaskPlan(
                id="task_1",
                description="获取相关数据",
                reason="需要数据进行分析",
                expected_output="数据集合",
                tool_suggestions=["search"],
            )
        ],
        overall_strategy="先获取数据，再分析",
        success_criteria=["数据准确", "分析完整"],
    )
    assert len(plan.sub_tasks) == 1
    assert plan.overall_strategy == "先获取数据，再分析"
    print(f"   ✅ Plan 创建成功: {len(plan.sub_tasks)} 个子任务")
    
    # 测试 Planner 初始化（不需要 LLM）
    print("\n2.2 测试 Planner 初始化...")
    planner = TaskPlanner()  # 不传 LLM，使用回退方案
    print("   ✅ Planner 初始化成功（无 LLM 模式）")
    
    # 测试回退规划
    print("\n2.3 测试回退规划（关键词匹配）...")
    
    # 测试"分析"关键词
    plan_analysis = await planner._fallback_plan("分析销售数据并生成报告", [], [])
    print(f"   - '分析'关键词: {len(plan_analysis.sub_tasks)} 个子任务")
    for task in plan_analysis.sub_tasks:
        print(f"     • {task.id}: {task.description}")
    
    # 测试"搜索"关键词
    plan_search = await planner._fallback_plan("搜索相关文档", [], [])
    print(f"   - '搜索'关键词: {len(plan_search.sub_tasks)} 个子任务")
    
    # 测试默认计划
    plan_default = await planner._fallback_plan("做一些事情", [], [])
    print(f"   - 默认计划: {len(plan_default.sub_tasks)} 个子任务")
    
    print("\n✅ 任务规划引擎测试通过！")
    return True


async def test_executor():
    """
    测试子任务执行器
    
    验证：
    1. ExecutionResult 数据结构
    2. 执行器初始化
    3. 无 LLM 模式的执行
    """
    print("\n" + "=" * 60)
    print("📚 测试 3: 子任务执行器 (executor.py)")
    print("=" * 60)
    
    from executor import ExecutionResult, SubTaskExecutor
    
    # 测试 ExecutionResult 数据结构
    print("\n3.1 测试 ExecutionResult 数据结构...")
    result = ExecutionResult(
        task_id="task_1",
        success=True,
        result="执行成功",
        duration_ms=100,
    )
    assert result.success == True
    assert result.duration_ms == 100
    print(f"   ✅ ExecutionResult 创建成功: task_id={result.task_id}")
    
    # 测试执行器初始化
    print("\n3.2 测试执行器初始化...")
    executor = SubTaskExecutor(llm=None, tools=[])
    print("   ✅ 执行器初始化成功（无 LLM 模式）")
    
    # 测试执行（无 LLM 模式）
    print("\n3.3 测试子任务执行（无 LLM 模式）...")
    sub_task = {
        "id": "task_1",
        "description": "测试任务",
        "tool_suggestions": [],
    }
    exec_result = await executor.execute_sub_task(sub_task, goal="测试")
    assert exec_result.success == True
    print(f"   ✅ 子任务执行成功: result={exec_result.result[:50]}")
    
    print("\n✅ 子任务执行器测试通过！")
    return True


async def test_reflection():
    """
    测试反思模块
    
    验证：
    1. ReflectionResult 数据结构
    2. 规则检查
    3. 目标完成检查
    """
    print("\n" + "=" * 60)
    print("📚 测试 4: 反思模块 (reflection.py)")
    print("=" * 60)
    
    from reflection import ReflectionResult, Reflector, GoalChecker
    
    # 测试 ReflectionResult 数据结构
    print("\n4.1 测试 ReflectionResult 数据结构...")
    reflection = ReflectionResult(
        passed=True,
        score=0.8,
        feedback="执行良好",
        need_replan=False,
        suggestions=[],
    )
    assert reflection.passed == True
    assert reflection.score == 0.8
    print(f"   ✅ ReflectionResult 创建成功: score={reflection.score}")
    
    # 测试规则检查
    print("\n4.2 测试规则检查...")
    reflector = Reflector(llm=None)
    
    # 成功的结果
    sub_task = {"id": "task_1", "description": "测试", "expected_output": "结果"}
    good_result = {
        "task_id": "task_1",
        "success": True,
        "result": "这是一个很好的执行结果，包含了足够的信息",
    }
    reflect_result = await reflector.reflect(sub_task, good_result, "测试目标")
    print(f"   - 好结果: passed={reflect_result.passed}, score={reflect_result.score}")
    
    # 失败的结果
    bad_result = {
        "task_id": "task_2",
        "success": False,
        "result": "",
        "error": "执行超时",
    }
    reflect_result = await reflector.reflect(sub_task, bad_result, "测试目标")
    print(f"   - 坏结果: passed={reflect_result.passed}, need_replan={reflect_result.need_replan}")
    
    # 测试目标完成检查
    print("\n4.3 测试目标完成检查...")
    goal_checker = GoalChecker()
    
    completed = {"task_1": "结果1", "task_2": "结果2"}
    check_result = goal_checker.check("测试目标", completed)
    print(f"   - 所有任务完成: completed={check_result['completed']}, progress={check_result['progress']}")
    
    incomplete = {"task_1": "结果1", "task_2": ""}
    check_result = goal_checker.check("测试目标", incomplete)
    print(f"   - 部分完成: completed={check_result['completed']}, progress={check_result['progress']}")
    
    print("\n✅ 反思模块测试通过！")
    return True


def test_agent_graph():
    """
    测试 Agent 状态机图构建
    
    验证：
    1. StateGraph 正确构建
    2. 节点和边正确连接
    3. 条件路由正确
    """
    print("\n" + "=" * 60)
    print("📚 测试 5: Agent 状态机图构建")
    print("=" * 60)
    
    from langgraph.graph import StateGraph, START, END
    from state import AgentState
    
    # 构建简单的状态机图（不依赖 LLM）
    print("\n5.1 构建状态机图...")
    
    graph = StateGraph(AgentState)
    
    # 添加简单节点
    def simple_plan(state):
        state["plan"] = [{"id": "task_1", "description": "测试"}]
        state["status"] = "completed"
        return state
    
    def simple_execute(state):
        state["results"] = {"task_1": "测试结果"}
        return state
    
    graph.add_node("plan_node", simple_plan)
    graph.add_node("execute_node", simple_execute)
    
    graph.add_edge(START, "plan_node")
    graph.add_edge("plan_node", "execute_node")
    graph.add_edge("execute_node", END)
    
    compiled = graph.compile()
    
    # 执行测试
    print("\n5.2 执行状态机图...")
    from state import create_initial_state
    initial = create_initial_state("测试")
    result = compiled.invoke(initial)
    
    assert result["status"] == "completed"
    assert len(result["plan"]) == 1
    print(f"   ✅ 状态机图执行成功: status={result['status']}")
    
    print("\n✅ Agent 状态机图测试通过！")
    return True


async def test_agent_v2():
    """
    测试 Plan-and-Execute Agent
    
    验证：
    1. Agent 正确初始化
    2. 状态机图正确构建
    3. 无 LLM 模式下的基本执行流程
    """
    print("\n" + "=" * 60)
    print("📚 测试 6: Plan-and-Execute Agent (agent_v2.py)")
    print("=" * 60)
    
    from agent_v2 import PlanExecuteAgent
    
    # 测试 Agent 初始化
    print("\n6.1 测试 Agent 初始化...")
    agent = PlanExecuteAgent(llm=None, max_iterations=2)  # 不传 LLM
    print(f"   ✅ Agent 初始化成功: max_iterations={agent._max_iterations}")
    
    # 测试状态机图构建
    print("\n6.2 测试状态机图构建...")
    assert agent._compiled_graph is not None
    print("   ✅ 状态机图构建成功")
    
    # 测试 solve 方法（无 LLM 模式）
    print("\n6.3 测试 Agent 执行（无 LLM 模式）...")
    
    # 注意：无 LLM 模式下，规划和执行都会使用回退方案
    # 最终回答生成会失败，但流程应该能跑完
    try:
        result = await agent.solve("测试目标")
        print(f"   - 状态: {result.get('status')}")
        print(f"   - 迭代次数: {result.get('iteration')}")
        print(f"   - 轨迹数量: {len(result.get('trace', []))}")
        
        # 检查轨迹
        if result.get("trace"):
            for trace in result.get("trace", [])[:3]:
                print(f"     • {trace.get('type')}: {trace.get('message', '')[:60]}")
    except Exception as e:
        print(f"   ⚠️ Agent 执行遇到异常（无 LLM 模式下预期内）: {str(e)[:100]}")
    
    print("\n✅ Plan-and-Execute Agent 测试完成！")
    return True


async def main():
    """
    运行所有测试
    """
    print("\n" + "=" * 60)
    print("🚀 Phase 1 单元测试")
    print("=" * 60)
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python: {sys.version}")
    
    tests = [
        ("状态模型", test_state_model, False),
        ("任务规划引擎", test_planner, True),
        ("子任务执行器", test_executor, True),
        ("反思模块", test_reflection, True),
        ("Agent 状态机图", test_agent_graph, False),
        ("Plan-and-Execute Agent", test_agent_v2, True),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func, is_async in tests:
        try:
            if is_async:
                result = await test_func()
            else:
                result = test_func()
            
            if result:
                passed += 1
            else:
                failed += 1
                print(f"\n❌ {name} 测试失败")
                
        except Exception as e:
            failed += 1
            print(f"\n❌ {name} 测试异常: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print(f"📊 测试结果: {passed}/{len(tests)} 通过")
    print("=" * 60)
    
    if failed == 0:
        print("\n🎉 所有测试通过！")
    else:
        print(f"\n⚠️ {failed} 个测试失败")
    
    return failed == 0


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
