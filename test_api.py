import sys
import os
sys.path.insert(0, '.')

from backend.memory.state_manager import TaskStateManager

# 测试直接从文件加载
storage_path = './data/memory/task_states.json'
print(f"存储路径: {os.path.abspath(storage_path)}")
print(f"文件存在: {os.path.exists(storage_path)}")

# 读取原始 JSON
import json
with open(storage_path, 'r', encoding='utf-8') as f:
    raw_data = json.load(f)
print(f"\n原始 JSON 中的任务数: {len(raw_data)}")
for task_id in raw_data:
    versions = raw_data[task_id]
    print(f"  {task_id}: {len(versions)} 个版本")
    if versions:
        print(f"    最新状态: {versions[-1].get('status')}")
        print(f"    目标: {versions[-1].get('goal')}")

# 测试 TaskStateManager
sm = TaskStateManager(storage_path=storage_path)
sm.reload()

# 测试列出任务
tasks = sm.list_tasks()
print(f"\nlist_tasks 返回: {len(tasks)} 个任务")
for t in tasks:
    print(f"  {t['task_id']}: {t['goal'][:30]} [{t['status']}]")

# 测试加载单个任务
if tasks:
    task_id = tasks[0]['task_id']
    print(f"\n尝试加载任务: {task_id}")
    state = sm.load_state(task_id=task_id)
    if state:
        print(f"  加载成功: {state.status}")
        print(f"  model_dump: {state.model_dump()}")
    else:
        print("  加载失败: load_state 返回 None")
