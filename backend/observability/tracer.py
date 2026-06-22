"""
执行追踪系统
============

本模块实现了 Agent 系统的执行追踪功能。

核心功能：
1. 详细日志记录
2. 时间戳和耗时统计
3. 错误堆栈追踪
4. 追踪信息结构化输出

设计模式：
- 单例模式：全局唯一的 Tracer 实例
- 观察者模式：支持多监听器
- 上下文管理器：支持 with 语句
"""

import time
import uuid
import json
import traceback
from typing import Any, Dict, List, Optional, Callable, Generator
from dataclasses import dataclass, field, asdict
from enum import Enum
from contextlib import contextmanager


class LogLevel(str, Enum):
    """日志级别"""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class LogType(str, Enum):
    """日志类型"""
    AGENT_STARTED = "agent_started"
    AGENT_COMPLETED = "agent_completed"
    AGENT_ERROR = "agent_error"
    LLM_CALL = "llm_call"
    LLM_RESPONSE = "llm_response"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    ROUTE_DECISION = "route_decision"
    TASK_STARTED = "task_started"
    TASK_COMPLETED = "task_completed"
    REFLECTION = "reflection"
    STATE_CHANGE = "state_change"
    CUSTOM = "custom"


@dataclass
class LogEntry:
    """
    日志条目
    
    单条追踪记录的完整结构。
    """
    timestamp: float = field(default_factory=time.time)
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    span_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    parent_span_id: Optional[str] = None
    level: str = LogLevel.INFO.value
    log_type: str = LogType.CUSTOM.value
    message: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    duration_ms: Optional[float] = None
    error: Optional[str] = None
    stack_trace: Optional[str] = None
    agent_name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = asdict(self)
        local_time = time.localtime(self.timestamp)
        result["timestamp_str"] = time.strftime(
            "%Y-%m-%d %H:%M:%S", 
            local_time
        ) + f".{int(self.timestamp * 1000) % 1000:03d}"
        return result
    
    def to_json(self) -> str:
        """转换为 JSON 字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


class TraceSpan:
    """
    追踪跨度
    
    表示一次完整的操作区间（开始到结束）。
    """
    
    def __init__(
        self,
        name: str,
        trace_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        agent_name: Optional[str] = None,
    ):
        self.name = name
        self.span_id = str(uuid.uuid4())
        self.trace_id = trace_id or str(uuid.uuid4())
        self.parent_span_id = parent_span_id
        self.agent_name = agent_name
        self.start_time = time.time()
        self.end_time = None
        self.status = "active"  # active, completed, error
        self.entries: List[LogEntry] = []
        self.result = None
        self.error = None
    
    def add_entry(
        self,
        level: str = LogLevel.INFO.value,
        log_type: str = LogType.CUSTOM.value,
        message: str = "",
        data: Optional[Dict[str, Any]] = None,
    ) -> LogEntry:
        """添加日志条目"""
        entry = LogEntry(
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            level=level,
            log_type=log_type,
            message=message,
            data=data or {},
            agent_name=self.agent_name,
        )
        self.entries.append(entry)
        return entry
    
    def complete(self, result: Any = None):
        """完成跨度"""
        self.end_time = time.time()
        self.status = "completed"
        self.result = result
    
    def fail(self, error: Exception):
        """标记为失败"""
        self.end_time = time.time()
        self.status = "error"
        self.error = str(error)
        
        entry = LogEntry(
            trace_id=self.trace_id,
            span_id=self.span_id,
            level=LogLevel.ERROR.value,
            log_type=LogType.AGENT_ERROR.value,
            message=str(error),
            error=str(error),
            stack_trace=traceback.format_exc(),
            agent_name=self.agent_name,
        )
        self.entries.append(entry)
    
    @property
    def duration_ms(self) -> float:
        """获取耗时（毫秒）"""
        if self.end_time:
            return (self.end_time - self.start_time) * 1000
        return (time.time() - self.start_time) * 1000
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "name": self.name,
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "agent_name": self.agent_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "entries": [e.to_dict() for e in self.entries],
            "result": str(self.result) if self.result else None,
            "error": self.error,
        }


class Tracer:
    """
    执行追踪器
    
    负责记录和管理执行追踪信息。
    """
    
    _instance: Optional["Tracer"] = None
    
    def __new__(cls, *args, **kwargs):
        """单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(
        self,
        max_history: int = 1000,
        enable_console: bool = False,
    ):
        if self._initialized:
            return
        
        self._max_history = max_history
        self._enable_console = enable_console
        self._spans: List[TraceSpan] = []
        self._current_span: Optional[TraceSpan] = None
        self._span_stack: List[TraceSpan] = []
        self._listeners: List[Callable[[LogEntry], None]] = []
        self._initialized = True
    
    @classmethod
    def reset(cls):
        """重置单例（用于测试）"""
        cls._instance = None
    
    def add_listener(self, listener: Callable[[LogEntry], None]):
        """添加事件监听器"""
        self._listeners.append(listener)
    
    def remove_listener(self, listener: Callable[[LogEntry], None]):
        """移除事件监听器"""
        if listener in self._listeners:
            self._listeners.remove(listener)
    
    def start_span(
        self,
        name: str,
        agent_name: Optional[str] = None,
    ) -> TraceSpan:
        """
        开始一个新的追踪跨度
        
        Args:
            name: 跨度名称
            agent_name: Agent 名称
        
        Returns:
            TraceSpan: 新创建的跨度
        """
        parent_span_id = self._current_span.span_id if self._current_span else None
        trace_id = self._current_span.trace_id if self._current_span else None
        
        span = TraceSpan(
            name=name,
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            agent_name=agent_name,
        )
        
        self._span_stack.append(span)
        self._current_span = span
        
        # 添加开始日志
        span.add_entry(
            level=LogLevel.DEBUG.value,
            log_type=LogType.TASK_STARTED.value,
            message=f"Span started: {name}",
        )
        
        return span
    
    def end_span(self, result: Any = None):
        """结束当前跨度"""
        if self._span_stack:
            span = self._span_stack.pop()
            span.complete(result)
            
            # 添加完成日志
            span.add_entry(
                level=LogLevel.DEBUG.value,
                log_type=LogType.TASK_COMPLETED.value,
                message=f"Span completed: {span.name}",
                data={"duration_ms": span.duration_ms},
            )
            
            self._spans.append(span)
            
            # 限制历史记录数量
            if len(self._spans) > self._max_history:
                self._spans = self._spans[-self._max_history:]
            
            if self._span_stack:
                self._current_span = self._span_stack[-1]
            else:
                self._current_span = None
    
    def fail_span(self, error: Exception):
        """标记当前跨度为失败"""
        if self._span_stack:
            span = self._span_stack.pop()
            span.fail(error)
            self._spans.append(span)
            
            if self._span_stack:
                self._current_span = self._span_stack[-1]
            else:
                self._current_span = None
    
    def log(
        self,
        message: str,
        level: str = LogLevel.INFO.value,
        log_type: str = LogType.CUSTOM.value,
        data: Optional[Dict[str, Any]] = None,
    ) -> LogEntry:
        """
        记录一条日志
        
        Args:
            message: 日志消息
            level: 日志级别
            log_type: 日志类型
            data: 附加数据
        
        Returns:
            LogEntry: 创建的日志条目
        """
        span = self._current_span
        
        entry = LogEntry(
            trace_id=span.trace_id if span else str(uuid.uuid4()),
            span_id=span.span_id if span else None,
            level=level,
            log_type=log_type,
            message=message,
            data=data or {},
            agent_name=span.agent_name if span else None,
        )
        
        # 添加到当前跨度
        if span:
            span.entries.append(entry)
        
        # 触发监听器
        for listener in self._listeners:
            try:
                listener(entry)
            except Exception:
                pass
        
        # 控制台输出
        if self._enable_console:
            self._console_output(entry)
        
        return entry
    
    def _console_output(self, entry: LogEntry):
        """控制台输出"""
        level_colors = {
            LogLevel.DEBUG.value: "\033[36m",     # 青色
            LogLevel.INFO.value: "\033[32m",      # 绿色
            LogLevel.WARNING.value: "\033[33m",   # 黄色
            LogLevel.ERROR.value: "\033[31m",     # 红色
            LogLevel.CRITICAL.value: "\033[35m",  # 紫色
        }
        reset_color = "\033[0m"
        
        color = level_colors.get(entry.level, "")
        timestamp = time.strftime("%H:%M:%S", time.localtime(entry.timestamp))
        
        print(f"{color}[{timestamp}] [{entry.level.upper()}] {entry.message}{reset_color}")
    
    def get_current_span(self) -> Optional[TraceSpan]:
        """获取当前跨度"""
        return self._current_span
    
    def get_all_spans(self) -> List[TraceSpan]:
        """获取所有跨度"""
        return self._spans.copy()
    
    def get_spans_by_trace(self, trace_id: str) -> List[TraceSpan]:
        """根据 trace_id 获取跨度"""
        return [s for s in self._spans if s.trace_id == trace_id]
    
    def get_latest_entries(self, count: int = 20) -> List[LogEntry]:
        """获取最新的日志条目"""
        entries = []
        for span in reversed(self._spans):
            entries.extend(reversed(span.entries))
            if len(entries) >= count:
                break
        return entries[:count]
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        if not self._spans:
            return {"total_spans": 0}
        
        completed = [s for s in self._spans if s.status == "completed"]
        errors = [s for s in self._spans if s.status == "error"]
        durations = [s.duration_ms for s in completed]
        
        return {
            "total_spans": len(self._spans),
            "completed": len(completed),
            "errors": len(errors),
            "avg_duration_ms": sum(durations) / len(durations) if durations else 0,
            "min_duration_ms": min(durations) if durations else 0,
            "max_duration_ms": max(durations) if durations else 0,
        }
    
    def export_trace(self, trace_id: Optional[str] = None) -> Dict[str, Any]:
        """导出追踪信息"""
        if trace_id:
            spans = self.get_spans_by_trace(trace_id)
        else:
            spans = self._spans
        
        return {
            "trace_id": trace_id or "all",
            "export_time": time.time(),
            "spans": [s.to_dict() for s in spans],
            "statistics": self.get_statistics(),
        }
    
    def clear(self):
        """清除历史记录"""
        self._spans.clear()
        self._span_stack.clear()
        self._current_span = None
    
    @contextmanager
    def trace(
        self,
        name: str,
        agent_name: Optional[str] = None,
    ) -> Generator[TraceSpan, None, None]:
        """
        上下文管理器用法
        
        ```python
        with tracer.trace("my_operation") as span:
            # 执行操作
            tracer.log("step 1 completed")
            span.complete(result)
        ```
        """
        span = self.start_span(name, agent_name)
        try:
            yield span
            self.end_span()
        except Exception as e:
            self.fail_span(e)
            raise


# 全局单例
tracer = Tracer()
