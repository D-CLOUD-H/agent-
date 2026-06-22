import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'backend')

errors = []

try:
    from backend.agent.adapters.knowledge_react_adapter import KnowledgeReActAgent
    print('OK: KnowledgeReActAgent')
except Exception as e:
    errors.append(f'KnowledgeReActAgent: {e}')

try:
    from backend.agent.experts.analysis_plan_agent import AnalysisPlanAgent
    print('OK: AnalysisPlanAgent')
except Exception as e:
    errors.append(f'AnalysisPlanAgent: {e}')

try:
    from backend.agent.experts.document_plan_agent import DocumentPlanAgent
    print('OK: DocumentPlanAgent')
except Exception as e:
    errors.append(f'DocumentPlanAgent: {e}')

try:
    from backend.agent.memory_bridge import MemoryBridge
    print('OK: MemoryBridge')
except Exception as e:
    errors.append(f'MemoryBridge: {e}')

try:
    from backend.multi_agent.router_agent_v2 import SmartRouterAgent
    print('OK: SmartRouterAgent')
except Exception as e:
    errors.append(f'SmartRouterAgent: {e}')

try:
    from backend.react_agent import chat_with_agent
    print('OK: react_agent.chat_with_agent')
except Exception as e:
    errors.append(f'react_agent.chat_with_agent: {e}')

try:
    from backend.agent_v2 import PlanExecuteAgent
    print('OK: agent_v2.PlanExecuteAgent')
except Exception as e:
    errors.append(f'agent_v2.PlanExecuteAgent: {e}')

try:
    from backend.observability.tracer import tracer
    print('OK: tracer')
except Exception as e:
    errors.append(f'tracer: {e}')

try:
    from backend.memory.long_term_vector import VectorLongTermMemory
    print('OK: VectorLongTermMemory')
except Exception as e:
    errors.append(f'VectorLongTermMemory: {e}')

try:
    from backend.memory.short_term import ShortTermMemory
    print('OK: ShortTermMemory')
except Exception as e:
    errors.append(f'ShortTermMemory: {e}')

try:
    from backend.memory.state_manager import TaskStateManager
    print('OK: TaskStateManager')
except Exception as e:
    errors.append(f'TaskStateManager: {e}')

if errors:
    print(f'\nFAILED ({len(errors)} errors):')
    for e in errors:
        print(f'  - {e}')
else:
    print('\nAll imports successful!')
