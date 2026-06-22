from typing import Optional
import os
import requests
from dotenv import load_dotenv
try:
    from langchain_core.tools import tool
except ImportError:
    from langchain_core.tools import tool

load_dotenv()

AMAP_WEATHER_API = os.getenv("AMAP_WEATHER_API")
AMAP_API_KEY = os.getenv("AMAP_API_KEY")

_LAST_RAG_CONTEXT = None
_KNOWLEDGE_TOOL_CALLS_THIS_TURN = 0
_RAG_STEP_QUEUE = None  # asyncio.Queue, set by agent before streaming
_RAG_STEP_LOOP = None   # asyncio loop, captured when setting queue

_TOOL_CALL_LOG = []  # 记录本轮对话的工具调用日志
_TOOL_CALL_QUEUE = None  # 实时推送工具调用事件的队列
_TOOL_CALL_COUNT_THIS_TURN = 0  # 本轮对话已调用工具的次数


def reset_tool_call_log():
    """重置工具调用日志和计数器"""
    global _TOOL_CALL_LOG, _TOOL_CALL_COUNT_THIS_TURN, _KNOWLEDGE_TOOL_CALLS_THIS_TURN
    _TOOL_CALL_LOG = []
    _TOOL_CALL_COUNT_THIS_TURN = 0
    _KNOWLEDGE_TOOL_CALLS_THIS_TURN = 0


def get_tool_call_log(clear: bool = True) -> list:
    """获取本轮对话的工具调用日志"""
    global _TOOL_CALL_LOG
    log = _TOOL_CALL_LOG.copy()
    if clear:
        _TOOL_CALL_LOG = []
    return log


def set_tool_call_queue(queue):
    """设置工具调用事件队列"""
    global _TOOL_CALL_QUEUE
    _TOOL_CALL_QUEUE = queue


def _log_tool_call(tool_name: str, args: dict, result: str):
    """记录工具调用日志并实时推送"""
    global _TOOL_CALL_LOG, _TOOL_CALL_QUEUE, _RAG_STEP_LOOP
    
    log_entry = {
        "tool_name": tool_name,
        "args": args,
        "result": result[:200] if len(result) > 200 else result,
        "timestamp": str(__import__("datetime").datetime.now()),
    }
    _TOOL_CALL_LOG.append(log_entry)
    
    print(f"[TOOL CALL] {tool_name}({args}) -> {result[:100]}")
    
    if _TOOL_CALL_QUEUE is not None and _RAG_STEP_LOOP is not None:
        event = {"type": "tool_call", "tool_name": tool_name, "args": args, "result": result[:500]}
        try:
            if not _RAG_STEP_LOOP.is_closed():
                _RAG_STEP_LOOP.call_soon_threadsafe(_TOOL_CALL_QUEUE.put_nowait, event)
        except Exception:
            pass


def _set_last_rag_context(context: dict):
    global _LAST_RAG_CONTEXT
    _LAST_RAG_CONTEXT = context


def get_last_rag_context(clear: bool = True) -> Optional[dict]:
    """获取最近一次 RAG 检索上下文，默认读取后清空。"""
    global _LAST_RAG_CONTEXT
    context = _LAST_RAG_CONTEXT
    if clear:
        _LAST_RAG_CONTEXT = None
    return context


def reset_tool_call_guards():
    """每轮对话开始时重置工具调用计数。"""
    global _KNOWLEDGE_TOOL_CALLS_THIS_TURN
    _KNOWLEDGE_TOOL_CALLS_THIS_TURN = 0


def set_rag_step_queue(queue):
    """设置 RAG 步骤队列，并捕获当前事件循环以便跨线程调度。"""
    global _RAG_STEP_QUEUE, _RAG_STEP_LOOP
    _RAG_STEP_QUEUE = queue
    if queue:
        import asyncio
        try:
            _RAG_STEP_LOOP = asyncio.get_running_loop()#获取当前的时间循环
        except RuntimeError:
            _RAG_STEP_LOOP = asyncio.get_event_loop()
    else:
        _RAG_STEP_LOOP = None


def emit_rag_step(icon: str, label: str, detail: str = ""):
    """向队列发送一个 RAG 检索步骤。支持跨线程安全调用。"""
    global _RAG_STEP_QUEUE, _RAG_STEP_LOOP
    if _RAG_STEP_QUEUE is not None and _RAG_STEP_LOOP is not None:
        step = {"icon": icon, "label": label, "detail": detail}
        try:
            if not _RAG_STEP_LOOP.is_closed():
                _RAG_STEP_LOOP.call_soon_threadsafe(_RAG_STEP_QUEUE.put_nowait, step)
        except Exception:
            pass


@tool("calculator")
def calculator(expression: str) -> str:
    """
    Execute mathematical calculations.
    Accepts pure mathematical expressions like: 2+3*4, sqrt(16), sin(3.14), 100*0.3, sum(range(1,101)), etc.
    Supports:
    - Basic arithmetic: +, -, *, /, %, **
    - Built-in functions: sum, range, min, max, abs, round, pow, len, int, float
    - Math module: sqrt, sin, cos, tan, log, log10, log2, exp, pi, e, etc.
    """
    global _TOOL_CALL_COUNT_THIS_TURN
    _TOOL_CALL_COUNT_THIS_TURN += 1
    if _TOOL_CALL_COUNT_THIS_TURN > 2:
        output = "工具调用次数已达上限，请直接回答问题。"
        _log_tool_call("calculator", {"expression": expression}, output)
        return output
    
    import math
    try:
        allowed_builtins = {
            "sum": sum,
            "range": range,
            "min": min,
            "max": max,
            "abs": abs,
            "round": round,
            "pow": pow,
            "len": len,
            "int": int,
            "float": float,
            "bool": bool,
            "list": list,
            "tuple": tuple,
        }
        allowed_names = {
            "math": math,
            "__builtins__": allowed_builtins,
        }
        result = eval(expression, allowed_names)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        if isinstance(result, (list, tuple)):
            result = str(result)
        output = f"计算结果：{result}"
        _log_tool_call("calculator", {"expression": expression}, output)
        return output
    except SyntaxError as e:
        output = f"语法错误：请检查表达式格式，例如 '2+3*4' 或 'sum(range(1,101))'"
        _log_tool_call("calculator", {"expression": expression}, output)
        return output
    except NameError as e:
        output = f"未知函数：{e}，支持的函数包括 sum、range、min、max、abs、round、sqrt、sin、cos、log、exp 等"
        _log_tool_call("calculator", {"expression": expression}, output)
        return output
    except ZeroDivisionError:
        output = "计算错误：除零错误"
        _log_tool_call("calculator", {"expression": expression}, output)
        return output
    except Exception as e:
        output = f"计算错误：{str(e)}"
        _log_tool_call("calculator", {"expression": expression}, output)
        return output


@tool("get_current_datetime")
def get_current_datetime() -> str:
    """
    Get current date and time.
    Useful for answering time-related questions, scheduling, or timestamp operations.
    """
    global _TOOL_CALL_COUNT_THIS_TURN
    _TOOL_CALL_COUNT_THIS_TURN += 1
    if _TOOL_CALL_COUNT_THIS_TURN > 2:
        output = "工具调用次数已达上限，请直接回答问题。"
        _log_tool_call("get_current_datetime", {}, output)
        return output
    
    from datetime import datetime, timedelta
    now = datetime.now()
    timezone = 8
    local_time = now + timedelta(hours=timezone)
    
    weekday_map = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    weekday = weekday_map[local_time.weekday()]
    
    output = (
        f"当前时间（UTC+8）：\n"
        f"日期：{local_time.strftime('%Y年%m月%d日')}\n"
        f"时间：{local_time.strftime('%H:%M:%S')}\n"
        f"星期：{weekday}\n"
        f"时间戳：{int(local_time.timestamp())}"
    )
    _log_tool_call("get_current_datetime", {}, output)
    return output


@tool("code_interpreter")
def code_interpreter(code: str) -> str:
    """
    Execute Python code for data analysis, statistical calculations, or complex computations.
    Useful for:
    - Data processing and transformation
    - Statistical analysis
    - CSV/Excel data analysis
    - Complex mathematical modeling
    
    IMPORTANT: Only execute trusted code. Never execute code that:
    - Accesses sensitive files
    - Modifies system settings
    - Makes network requests
    - Contains infinite loops
    
    Examples of safe code:
    - `sum(range(1, 101))`
    - `[x**2 for x in range(10)]`
    - `statistics.mean([1, 2, 3, 4, 5])`
    """
    global _TOOL_CALL_COUNT_THIS_TURN
    _TOOL_CALL_COUNT_THIS_TURN += 1
    if _TOOL_CALL_COUNT_THIS_TURN > 2:
        output = "工具调用次数已达上限，请直接回答问题。"
        _log_tool_call("code_interpreter", {"code": code[:50]}, output)
        return output
    
    import io
    import sys
    import statistics
    
    try:
        captured_output = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = captured_output
        
        allowed_names = {
            "__builtins__": None,
            "math": __import__("math"),
            "statistics": statistics,
            "numpy": None,
            "pandas": None,
        }
        
        try:
            import numpy as np
            allowed_names["numpy"] = np
            allowed_names["np"] = np
        except ImportError:
            pass
        
        try:
            import pandas as pd
            allowed_names["pandas"] = pd
            allowed_names["pd"] = pd
        except ImportError:
            pass
        
        exec(code, allowed_names)
        
        sys.stdout = old_stdout
        output = captured_output.getvalue().strip()
        
        if output:
            final_output = f"代码执行结果：\n{output}"
        else:
            try:
                result = eval(code, allowed_names)
                final_output = f"代码执行结果：{result}"
            except:
                final_output = "代码执行完成，无输出"
                
        _log_tool_call("code_interpreter", {"code": code[:100]}, final_output)
        return final_output
                
    except SyntaxError as e:
        final_output = f"语法错误：{e}"
        _log_tool_call("code_interpreter", {"code": code[:100]}, final_output)
        return final_output
    except Exception as e:
        final_output = f"执行错误：{str(e)}"
        _log_tool_call("code_interpreter", {"code": code[:100]}, final_output)
        return final_output


@tool("file_read")
def file_read(file_path: str) -> str:
    """
    Read content from a text file.
    Useful for reading configuration files, logs, or text-based data files.
    Only reads files within the project's data directory for security.
    
    Args:
        file_path: Relative path to the file (e.g., "documents/readme.txt")
    """
    global _TOOL_CALL_COUNT_THIS_TURN
    _TOOL_CALL_COUNT_THIS_TURN += 1
    if _TOOL_CALL_COUNT_THIS_TURN > 2:
        output = "工具调用次数已达上限，请直接回答问题。"
        _log_tool_call("file_read", {"file_path": file_path}, output)
        return output
    
    import os
    from pathlib import Path
    
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data"
    
    safe_path = DATA_DIR / file_path
    safe_path = safe_path.resolve()
    
    if not str(safe_path).startswith(str(DATA_DIR.resolve())):
        output = "安全限制：只能读取 data 目录下的文件"
        _log_tool_call("file_read", {"file_path": file_path}, output)
        return output
    
    if not safe_path.exists():
        output = f"文件不存在：{file_path}"
        _log_tool_call("file_read", {"file_path": file_path}, output)
        return output
    
    if not safe_path.is_file():
        output = f"路径不是文件：{file_path}"
        _log_tool_call("file_read", {"file_path": file_path}, output)
        return output
    
    try:
        with open(safe_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        max_length = 5000
        if len(content) > max_length:
            output = f"文件内容（前 {max_length} 字符）：\n{content[:max_length]}\n\n[...内容已截断]"
        else:
            output = f"文件内容：\n{content}"
        _log_tool_call("file_read", {"file_path": file_path}, output)
        return output
    except UnicodeDecodeError:
        output = "编码错误：文件不是 UTF-8 编码的文本文件"
        _log_tool_call("file_read", {"file_path": file_path}, output)
        return output
    except Exception as e:
        output = f"读取文件失败：{str(e)}"
        _log_tool_call("file_read", {"file_path": file_path}, output)
        return output


def get_current_weather(location: str, extensions: Optional[str] = "base") -> str:
    """获取天气信息"""
    global _TOOL_CALL_COUNT_THIS_TURN
    _TOOL_CALL_COUNT_THIS_TURN += 1
    if _TOOL_CALL_COUNT_THIS_TURN > 2:
        output = "工具调用次数已达上限，请直接回答问题。"
        _log_tool_call("get_current_weather", {"location": location}, output)
        return output
    
    if not location:
        return "location参数不能为空"
    if extensions not in ("base", "all"):
        return "extensions参数错误，请输入base或all"

    if not AMAP_WEATHER_API or not AMAP_API_KEY:
        return "天气服务未配置（缺少 AMAP_WEATHER_API 或 AMAP_API_KEY）"

    params = {
        "key": AMAP_API_KEY,
        "city": location,
        "extensions": extensions,
        "output": "json",
    }

    try:
        resp = requests.get(AMAP_WEATHER_API, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            return f"查询失败：{data.get('info', '未知错误')}"

        if extensions == "base":
            lives = data.get("lives", [])
            if not lives:
                return f"未查询到 {location} 的天气数据"
            w = lives[0]
            return (
                f"【{w.get('city', location)} 实时天气】\n"
                f"天气状况：{w.get('weather', '未知')}\n"
                f"温度：{w.get('temperature', '未知')}℃\n"
                f"湿度：{w.get('humidity', '未知')}%\n"
                f"风向：{w.get('winddirection', '未知')}\n"
                f"风力：{w.get('windpower', '未知')}级\n"
                f"更新时间：{w.get('reporttime', '未知')}"
            )

        forecasts = data.get("forecasts", [])
        if not forecasts:
            return f"未查询到 {location} 的天气预报数据"
        f0 = forecasts[0]
        out = [f"【{f0.get('city', location)} 天气预报】", f"更新时间：{f0.get('reporttime', '未知')}", ""]
        today = (f0.get("casts") or [])[0] if f0.get("casts") else {}
        out += [
            "今日天气：",
            f"  白天：{today.get('dayweather','未知')}",
            f"  夜间：{today.get('nightweather','未知')}",
            f"  气温：{today.get('nighttemp','未知')}~{today.get('daytemp','未知')}℃",
        ]
        return "\n".join(out)

    except requests.exceptions.Timeout:
        return "错误：请求天气服务超时"
    except requests.exceptions.RequestException as e:
        return f"错误：天气服务请求失败 - {e}"
    except Exception as e:
        return f"错误：解析天气数据失败 - {e}"


@tool("search_knowledge_base")
def search_knowledge_base(query: str) -> str:
    """Search for information in the knowledge base using hybrid retrieval (dense + sparse vectors)."""
    # ... guards omitted ...
    global _KNOWLEDGE_TOOL_CALLS_THIS_TURN
    if _KNOWLEDGE_TOOL_CALLS_THIS_TURN >= 1:
        return (
            "TOOL_CALL_LIMIT_REACHED: search_knowledge_base has already been called once in this turn. "
            "Use the existing retrieval result and provide the final answer directly."
        )
    _KNOWLEDGE_TOOL_CALLS_THIS_TURN += 1

    from rag_pipeline import run_rag_graph

    # 在同步工具中获取当前的 Loop 可能不可靠，但我们之前是通过 call_soon_threadsafe 调度的。
    # 这里 _RAG_STEP_QUEUE 是在主线程/Loop 设置的全局变量。
    # 如果工具运行在线程池中，它是可以访问到全局变量 _RAG_STEP_QUEUE 的。
    # emit_rag_step 内部做了 try-except 和 get_event_loop()。

    # 问题可能出在 asyncio.get_event_loop() 在子线程中调用会报错或者拿不到主线程的loop。
    # 我们应该在 set_rag_step_queue 时也保存 loop 引用，或者在 emit_rag_step 中更健壮地获取 loop。

    rag_result = run_rag_graph(query)

    docs = rag_result.get("docs", []) if isinstance(rag_result, dict) else []
    rag_trace = rag_result.get("rag_trace", {}) if isinstance(rag_result, dict) else {}
    if rag_trace:
        _set_last_rag_context({"rag_trace": rag_trace})

    if not docs:
        return "No relevant documents found in the knowledge base."

    formatted = []
    for i, result in enumerate(docs, 1):
        source = result.get("filename", "Unknown")
        page = result.get("page_number", "N/A")
        text = result.get("text", "")
        formatted.append(f"[{i}] {source} (Page {page}):\n{text}")

    return "Retrieved Chunks:\n" + "\n\n---\n\n".join(formatted)
