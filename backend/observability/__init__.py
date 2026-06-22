"""
可观测性模块
============

本模块提供 Agent 系统的可观测性支持。

核心组件：
- Tracer: 执行追踪器（单例）
- LogEntry: 日志条目
- TraceSpan: 追踪跨度
- LogLevel: 日志级别
- LogType: 日志类型
- LangSmithAdapter: LangSmith 云端追踪适配器
- traceable: LangSmith 追踪装饰器
- TraceableLLM: LLM 调用追踪包装器

使用示例：
    from observability import tracer, LogLevel, LogType
    from observability import LangSmithAdapter, traceable

    # 启动 LangSmith 集成
    adapter = LangSmithAdapter.from_env()
    adapter.start()

    # 方式1：上下文管理器
    with tracer.trace("my_operation", agent_name="my_agent") as span:
        tracer.log("step 1 completed", log_type=LogType.TASK_STARTED)
        result = do_something()
        span.complete(result)

    # 方式2：装饰器
    @traceable(name="llm_call", kind="llm")
    def my_llm_func(prompt):
        ...
"""

from .tracer import (
    Tracer,
    LogEntry,
    TraceSpan,
    LogLevel,
    LogType,
    tracer,
)

from .langsmith_adapter import (
    LangSmithAdapter,
    traceable,
    get_current_run_tree,
    is_langsmith_enabled,
    TraceableLLM,
)

__all__ = [
    "Tracer",
    "LogEntry",
    "TraceSpan",
    "LogLevel",
    "LogType",
    "tracer",
    "LangSmithAdapter",
    "traceable",
    "get_current_run_tree",
    "is_langsmith_enabled",
    "TraceableLLM",
]
