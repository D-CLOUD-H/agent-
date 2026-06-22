"""
LangSmith 适配器
================

将追踪数据上报到 LangSmith 云端平台。

核心功能：
1. 自动配置环境变量启用 LangSmith 追踪（LANGSMITH_API_KEY, LANGSMITH_PROJECT）
2. 提供 traceable 装饰器，用于 LLM 调用等细粒度追踪
3. 作为 Tracer 的事件监听器，将 LogEntry 同步到 LangSmith

使用方式：
    from observability.langsmith_adapter import (
        LangSmithAdapter,
        traceable,
        is_langsmith_enabled,
    )

    adapter = LangSmithAdapter.from_env()
    adapter.start()

    @traceable
    def my_llm_call(query: str) -> str:
        ...
"""

import os
import sys
from typing import Any, Callable, Dict, Optional

from .tracer import tracer, LogEntry, LogLevel, LogType


class LangSmithAdapter:
    """
    LangSmith 适配器

    仅通过环境变量配置 LangSmith 追踪（不创建 Client 对象）。
    追踪数据的实际上报由 langsmith SDK 的环境变量机制自动完成。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        project: Optional[str] = None,
        api_url: Optional[str] = None,
    ):
        self._api_key = api_key or os.getenv("LANGSMITH_API_KEY", "")
        self._project = project or os.getenv("LANGSMITH_PROJECT", "SuperMew")
        self._api_url = api_url or os.getenv(
            "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
        )
        self._listener_added = False
        self._enabled = False

        if not self._api_key:
            return

        # 设置环境变量 -> langsmith SDK 自动读取并上报
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ["LANGSMITH_API_KEY"] = self._api_key
        os.environ["LANGSMITH_PROJECT"] = self._project
        os.environ["LANGSMITH_ENDPOINT"] = self._api_url

        self._enabled = True
        sys.stderr.write(
            f"[INFO] LangSmith tracing enabled (project: {self._project})\n"
        )

    @classmethod
    def from_env(cls) -> "LangSmithAdapter":
        """从环境变量创建适配器"""
        return cls(
            api_key=os.getenv("LANGSMITH_API_KEY"),
            project=os.getenv("LANGSMITH_PROJECT", "SuperMew"),
            api_url=os.getenv("LANGSMITH_ENDPOINT"),
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    def start(self):
        """启动适配器，注册为 Tracer 的监听器"""
        if not self._enabled:
            return
        if not self._listener_added:
            tracer.add_listener(self._on_log_entry)
            self._listener_added = True

    def stop(self):
        """停止适配器，移除监听器"""
        if self._listener_added:
            tracer.remove_listener(self._on_log_entry)
            self._listener_added = False

    def _on_log_entry(self, entry: LogEntry):
        """处理来自 Tracer 的日志条目"""
        if not self._enabled:
            return

        try:
            self._forward_to_langsmith(entry)
        except Exception:
            pass

    def _forward_to_langsmith(self, entry: LogEntry):
        """将 LogEntry 转发到 LangSmith"""
        try:
            from langsmith.run_helpers import get_current_run

            run = get_current_run()
            if run is None:
                return

            event = entry.data or {}
            event["log_type"] = entry.log_type
            event["level"] = entry.level
            event["span_id"] = entry.span_id
            event["agent_name"] = entry.agent_name
            event["message"] = entry.message

            if entry.log_type in (LogType.LLM_CALL, LogType.LLM_RESPONSE):
                run.add_event(event)
            elif entry.log_type in (LogType.TOOL_CALL, LogType.TOOL_RESULT):
                run.add_event(event)
            elif entry.log_type == LogType.ROUTE_DECISION:
                run.add_event(event)
            elif entry.level == LogLevel.ERROR.value:
                event["error"] = entry.error
                event["stack_trace"] = entry.stack_trace
                run.add_event(event)
        except Exception:
            pass


def traceable(
    name: Optional[str] = None,
    kind: str = "chain",
    project_name: Optional[str] = None,
) -> Callable:
    """
    为函数添加 LangSmith 追踪的装饰器

    Args:
        name: 追踪名称
        kind: 追踪类型 (chain, tool, llm, retriever, embeddings)
        project_name: 项目名称

    Returns:
        装饰后的函数
    """

    def decorator(func: Callable) -> Callable:
        import os

        if not os.getenv("LANGSMITH_API_KEY"):
            return func

        from langsmith import traceable as _traceable

        trace_kwargs: Dict[str, Any] = {"kind": kind}
        if name:
            trace_kwargs["name"] = name
        if project_name:
            trace_kwargs["project_name"] = project_name

        return _traceable(**trace_kwargs)(func)

    return decorator


def get_current_run_tree() -> Optional[Any]:
    """获取当前 LangSmith RunTree"""
    try:
        from langsmith.run_helpers import get_current_run

        return get_current_run()
    except ImportError:
        return None


def is_langsmith_enabled() -> bool:
    """检查 LangSmith 是否启用"""
    return bool(os.getenv("LANGSMITH_API_KEY")) and os.getenv(
        "LANGCHAIN_TRACING_V2"
    ) in ("true", "True", "1")


class TraceableLLM:
    """
    LLM 调用追踪包装器

    包装 LLM 调用，自动记录到 LangSmith。
    """

    def __init__(self, llm: Any, name: str = "llm_call"):
        self._llm = llm
        self._name = name

    def invoke(self, prompt: str, **kwargs) -> Any:
        """调用 LLM 并记录到 LangSmith"""
        from langsmith import traceable as _traceable

        @_traceable(name=self._name, kind="llm")
        def _invoke(p: str, **kw: Any) -> Any:
            return self._llm.invoke(p, **kw)

        return _invoke(prompt, **kwargs)

    def stream(self, prompt: str, **kwargs) -> Any:
        """流式调用 LLM 并记录到 LangSmith"""
        from langsmith import traceable as _traceable

        @_traceable(name=f"{self._name}_stream", kind="llm")
        def _stream(p: str, **kw: Any) -> Any:
            results = []
            for chunk in self._llm.stream(p, **kw):
                results.append(chunk)
                yield chunk
            return results

        yield from _stream(prompt, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)
