"""
状态持久化测试脚本
"""

import os
import sys
import json
import time

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(__file__))

from backend.memory.state_manager import TaskStateManager, TaskState


def test_memory_storage():
    """测试内存存储"""
    print("=" * 60)
    print("测试 1: 内存存储模式")
    print("=" * 60)

    manager = TaskStateManager(auto_save=False)

    task = manager.create_task(
        goal="分析销售数据",
        user_id="user_001",
        max_iterations=5,
        metadata={"priority": "high"},
    )

    print(f"创建任务: {task.task_id}")
    print(f"目标: {task.goal}")
    print(f"状态: {task.status}")
    assert task.status == "pending"
    assert task.user_id == "user_001"
    print("✓ 创建任务成功")

    manager.save_state(
        task.task_id,
        {
            "status": "planning",
            "plan": [
                {"step_id": "1", "description": "收集数据", "status": "pending"},
                {"step_id": "2", "description": "分析趋势", "status": "pending"},
                {"step_id": "3", "description": "生成报告", "status": "pending"},
            ],
            "total_steps": 3,
        },
        force=True,
    )
    print("✓ 保存计划状态")

    manager.save_state(
        task.task_id,
        {
            "status": "executing",
            "current_step": 1,
            "completed_steps": [
                {"step_id": "1", "result": "已收集2024年Q1数据", "success": True}
            ],
            "results": {"1": "已收集2024年Q1数据"},
        },
        force=True,
    )
    print("✓ 保存执行状态")

    loaded = manager.load_state(task.task_id)
    assert loaded is not None
    assert loaded.status == "executing"
    assert loaded.current_step == 1
    print(f"✓ 加载状态: {loaded.status}, 步骤: {loaded.current_step}")

    stats = manager.get_stats()
    print(f"统计: {json.dumps(stats, ensure_ascii=False, indent=2)}")
    assert stats["total_tasks"] == 1

    print("\n✅ 内存存储模式测试通过！\n")
    return task.task_id


def test_file_storage():
    """测试文件存储"""
    print("=" * 60)
    print("测试 2: 文件持久化存储")
    print("=" * 60)

    test_file = "test_task_states.json"

    if os.path.exists(test_file):
        os.remove(test_file)

    manager1 = TaskStateManager(storage_path=test_file, auto_save=False)

    task = manager1.create_task(
        goal="生成周度报告",
        user_id="user_002",
        max_iterations=3,
    )

    manager1.save_state(
        task.task_id,
        {
            "status": "executing",
            "current_step": 2,
            "completed_steps": [
                {"step_id": "1", "result": "读取配置", "success": True},
                {"step_id": "2", "result": "查询数据", "success": True},
            ],
            "results": {"1": "读取配置", "2": "查询数据"},
        },
        force=True,
    )

    manager1.update_task_status(
        task.task_id,
        status="completed",
        final_response="周度报告已生成",
    )

    print(f"任务 {task.task_id} 已保存到文件")

    assert os.path.exists(test_file)

    manager2 = TaskStateManager(storage_path=test_file, auto_save=False)

    loaded = manager2.load_state(task.task_id)
    assert loaded is not None
    assert loaded.status == "completed"
    assert loaded.final_response == "周度报告已生成"
    assert len(loaded.completed_steps) == 2

    print(f"✓ 从文件加载任务成功")
    print(f"  - 状态: {loaded.status}")
    print(f"  - 最终响应: {loaded.final_response}")
    print(f"  - 已完成步骤: {len(loaded.completed_steps)}")

    tasks = manager2.list_tasks(user_id="user_002")
    assert len(tasks) == 1
    assert tasks[0]["goal"] == "生成周度报告"
    print("✓ 按用户筛选任务成功")

    manager2.delete_task(task.task_id)
    assert manager2.load_state(task.task_id) is None
    print("✓ 删除任务成功")

    os.remove(test_file)
    print("✓ 清理测试文件")

    print("\n✅ 文件持久化存储测试通过！\n")


def test_breakpoint_recovery():
    """测试断点恢复"""
    print("=" * 60)
    print("测试 3: 断点恢复流程")
    print("=" * 60)

    manager = TaskStateManager(auto_save=False)

    task = manager.create_task(
        goal="执行复杂工作流",
        user_id="user_003",
        max_iterations=5,
    )

    plan = [
        {"step_id": "s1", "description": "初始化环境"},
        {"step_id": "s2", "description": "加载数据"},
        {"step_id": "s3", "description": "处理数据"},
        {"step_id": "s4", "description": "生成结果"},
        {"step_id": "s5", "description": "保存输出"},
    ]

    manager.save_state(
        task.task_id,
        {
            "status": "executing",
            "plan": plan,
            "total_steps": len(plan),
            "current_step": 2,
            "completed_steps": [
                {"step_id": "s1", "result": "环境就绪", "success": True},
                {"step_id": "s2", "result": "数据已加载", "success": True},
            ],
            "results": {"s1": "环境就绪", "s2": "数据已加载"},
            "pending_steps": plan[2:],
        },
        force=True,
    )

    print(f"任务已执行到第 2 步（共 {len(plan)} 步）")
    print("模拟程序崩溃...")

    recovered = manager.load_state(task.task_id)
    assert recovered is not None
    assert recovered.current_step == 2
    assert len(recovered.completed_steps) == 2
    assert len(recovered.pending_steps) == 3

    print("✓ 状态已恢复")
    print(f"  - 已完成: {[s['step_id'] for s in recovered.completed_steps]}")
    print(f"  - 待执行: {[s['step_id'] for s in recovered.pending_steps]}")

    manager.append_step_result(task.task_id, "s3", "数据处理完成", True)
    print("✓ 从断点继续执行: 完成 s3")

    manager.append_step_result(task.task_id, "s4", "结果已生成", True)
    print("✓ 继续执行: 完成 s4")

    manager.update_task_status(
        task.task_id,
        status="completed",
        current_step=5,
        final_response="工作流执行完成",
    )

    final = manager.load_state(task.task_id)
    assert final is not None
    assert final.status == "completed"
    assert len(final.completed_steps) == 4
    print(f"✓ 任务完成，共执行 {len(final.completed_steps)} 步")

    print("\n✅ 断点恢复测试通过！\n")


def test_tool_calls_tracking():
    """测试工具调用追踪"""
    print("=" * 60)
    print("测试 4: 工具调用记录")
    print("=" * 60)

    manager = TaskStateManager(auto_save=False)

    task = manager.create_task(goal="测试工具调用", user_id="test_user")

    manager.append_tool_call(
        task.task_id,
        tool_name="web_search",
        args={"query": "Python 教程"},
        result={"results": ["result1", "result2"]},
        duration_ms=150.5,
    )

    manager.append_tool_call(
        task.task_id,
        tool_name="code_runner",
        args={"code": "print('hello')"},
        result="hello\n",
        duration_ms=5.2,
    )

    manager.append_tool_call(
        task.task_id,
        tool_name="file_read",
        args={"path": "/tmp/test.txt"},
        result="文件内容...",
        duration_ms=2.1,
    )

    state = manager.get_latest_state(task.task_id)
    assert state is not None
    assert len(state.tool_calls_history) == 3

    print(f"✓ 记录了 {len(state.tool_calls_history)} 次工具调用")
    for i, call in enumerate(state.tool_calls_history, 1):
        print(f"  {i}. {call['tool_name']} ({call['duration_ms']}ms)")

    print("\n✅ 工具调用追踪测试通过！\n")


def test_version_history():
    """测试版本历史"""
    print("=" * 60)
    print("测试 5: 版本历史管理")
    print("=" * 60)

    manager = TaskStateManager(auto_save=False, max_states_per_task=5)

    task = manager.create_task(goal="版本测试")

    for i in range(8):
        manager.save_state(
            task.task_id,
            {
                "status": "executing",
                "current_step": i,
            },
            force=True,
        )
        time.sleep(0.01)

    all_versions = manager.get_all_versions(task.task_id)
    print(f"保存了 8 个版本，限制为 5 个")
    print(f"实际保留: {len(all_versions)} 个版本")
    assert len(all_versions) == 5

    first_version = manager.load_state(task.task_id, version=0)
    assert first_version is not None
    assert first_version.current_step == 3
    print(f"✓ 最早版本 (version=0): step={first_version.current_step}")

    last_version = manager.load_state(task.task_id, version=-1)
    assert last_version is not None
    assert last_version.current_step == 7
    print(f"✓ 最新版本 (version=-1): step={last_version.current_step}")

    print("\n✅ 版本历史管理测试通过！\n")


def test_task_cleanup():
    """测试任务清理"""
    print("=" * 60)
    print("测试 6: 任务清理功能")
    print("=" * 60)

    manager = TaskStateManager(auto_save=False)

    task1 = manager.create_task(goal="任务1 - 已完成")
    manager.update_task_status(task1.task_id, status="completed")

    task2 = manager.create_task(goal="任务2 - 执行中")
    manager.update_task_status(task2.task_id, status="executing")

    task3 = manager.create_task(goal="任务3 - 失败")
    manager.update_task_status(task3.task_id, status="failed", error_message="超时")

    task4 = manager.create_task(goal="任务4 - 执行中")
    manager.update_task_status(task4.task_id, status="executing")

    print(f"创建了 4 个任务")
    print(f"清理前任务数: {len(manager.list_tasks())}")

    cleaned = manager.clear_completed()
    print(f"清理了 {cleaned} 个已完成/失败任务")

    remaining = manager.list_tasks()
    print(f"剩余任务数: {len(remaining)}")
    assert len(remaining) == 2
    assert all(t["status"] == "executing" for t in remaining)

    for task_id in [task1.task_id, task3.task_id]:
        state = manager.load_state(task_id)
        if state:
            print(f"  {task_id}: 保留最新状态 (keep_latest=True)")

    stats = manager.get_stats()
    print(f"最终统计: {json.dumps(stats, ensure_ascii=False, indent=2)}")

    print("\n✅ 任务清理测试通过！\n")


def test_error_recovery():
    """测试错误恢复"""
    print("=" * 60)
    print("测试 7: 错误处理与恢复")
    print("=" * 60)

    manager = TaskStateManager(auto_save=False)

    task = manager.create_task(goal="错误恢复测试")

    manager.save_state(
        task.task_id,
        {
            "status": "executing",
            "current_step": 3,
            "completed_steps": [
                {"step_id": "s1", "result": "成功", "success": True},
                {"step_id": "s2", "result": "成功", "success": True},
                {"step_id": "s3", "result": "失败：API超时", "success": False},
            ],
            "results": {"s1": "成功", "s2": "成功"},
            "failed_steps": [{"step_id": "s3", "error": "失败：API超时"}],
            "error_message": "API请求超时",
        },
        force=True,
    )

    state = manager.get_latest_state(task.task_id)
    assert state is not None
    assert state.status == "executing"
    assert len(state.failed_steps) == 1
    assert state.error_message == "API请求超时"

    print("✓ 错误状态已保存")
    print(f"  - 错误步骤: {state.failed_steps[0]['step_id']}")
    print(f"  - 错误信息: {state.error_message}")

    manager.update_task_status(
        task.task_id,
        status="resumed",
        current_step=3,
    )

    resumed = manager.get_latest_state(task.task_id)
    assert resumed is not None
    assert resumed.status == "resumed"
    print("✓ 任务已恢复执行")

    manager.append_step_result(task.task_id, "s3", "重试成功", True)

    manager.update_task_status(
        task.task_id,
        status="completed",
        final_response="错误已修复，任务完成",
    )

    final = manager.get_latest_state(task.task_id)
    assert final is not None
    assert final.status == "completed"
    print("✓ 任务成功完成（从错误恢复）")

    print("\n✅ 错误恢复测试通过！\n")


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("状态持久化功能测试")
    print("=" * 60)
    print()

    try:
        test_memory_storage()
    except Exception as e:
        print(f"❌ 内存存储测试失败: {e}")

    try:
        test_file_storage()
    except Exception as e:
        print(f"❌ 文件存储测试失败: {e}")

    try:
        test_breakpoint_recovery()
    except Exception as e:
        print(f"❌ 断点恢复测试失败: {e}")

    try:
        test_tool_calls_tracking()
    except Exception as e:
        print(f"❌ 工具调用测试失败: {e}")

    try:
        test_version_history()
    except Exception as e:
        print(f"❌ 版本历史测试失败: {e}")

    try:
        test_task_cleanup()
    except Exception as e:
        print(f"❌ 任务清理测试失败: {e}")

    try:
        test_error_recovery()
    except Exception as e:
        print(f"❌ 错误恢复测试失败: {e}")

    print("=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
