import sys
import os
import json

sys.path.insert(0, '.')

from backend.memory.state_manager import TaskStateManager

storage_path = './data/memory/task_states.json'
print(f"Path: {os.path.abspath(storage_path)}")
print(f"Exists: {os.path.exists(storage_path)}")

raw = json.load(open(storage_path, 'r', encoding='utf-8'))
print(f"Raw tasks: {len(raw)}")
for tid, versions in raw.items():
    print(f"  {tid}: {len(versions)} versions, status={versions[-1].get('status')}")

sm = TaskStateManager(storage_path=storage_path)
sm.reload()

tasks = sm.list_tasks()
print(f"\nlist_tasks: {len(tasks)} tasks")
for t in tasks:
    print(f"  {t['task_id']}: {t['goal'][:30]} [{t['status']}]")

print("\nTesting load_state:")
for t in tasks:
    tid = t['task_id']
    state = sm.load_state(task_id=tid)
    if state:
        print(f"  {tid}: OK - status={state.status}")
    else:
        print(f"  {tid}: FAILED - returned None