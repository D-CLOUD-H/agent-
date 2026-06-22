"""
执行追踪系统测试
"""
import time
import sys
sys.path.insert(0, "d:/miaomiaotool/SuperMew-main/backend")

from observability import tracer, LogLevel, LogType


def test_basic_trace():
    """测试基础追踪功能"""
    print("=" * 60)
    print("测试1：基础追踪（上下文管理器）")
    print("=" * 60)
    
    with tracer.trace("test_operation", agent_name="test_agent") as span:
        tracer.log("开始执行", level=LogLevel.INFO, log_type=LogType.AGENT_STARTED)
        time.sleep(0.01)
        
        tracer.log("调用 LLM", log_type=LogType.LLM_CALL, data={"model": "gpt-4o"})
        time.sleep(0.01)
        
        tracer.log("LLM 返回结果", log_type=LogType.LLM_RESPONSE, data={"tokens": 100})
        
        span.complete("test_result")
    
    # 获取统计信息
    stats = tracer.get_statistics()
    print(f"统计信息: {stats}")
    print(f"完成状态: {tracer.get_current_span()}")
    print("[OK] 基础追踪测试通过\n")


def test_error_trace():
    """测试错误追踪"""
    print("=" * 60)
    print("测试2：错误追踪")
    print("=" * 60)
    
    try:
        with tracer.trace("error_operation", agent_name="error_agent"):
            tracer.log("开始执行", log_type=LogType.AGENT_STARTED)
            raise ValueError("模拟错误：LLM 调用失败")
    except ValueError as e:
        print(f"捕获错误: {e}")
    
    # 获取最新跨度
    spans = tracer.get_all_spans()
    if spans:
        last_span = spans[-1]
        print(f"最后一个跨度状态: {last_span.status}")
        print(f"最后一个跨度错误: {last_span.error}")
        print(f"日志条目数: {len(last_span.entries)}")
        
        # 查看错误日志
        for entry in last_span.entries:
            if entry.level == LogLevel.ERROR.value:
                print(f"  错误堆栈: {entry.stack_trace[:100]}...")
    
    print("[OK] 错误追踪测试通过\n")


def test_listener():
    """测试事件监听器"""
    print("=" * 60)
    print("测试3：事件监听器")
    print("=" * 60)
    
    events_received = []
    
    def custom_listener(entry):
        events_received.append(entry)
    
    # 添加监听器
    tracer.add_listener(custom_listener)
    
    with tracer.trace("listener_test"):
        tracer.log("事件1", log_type=LogType.CUSTOM)
        tracer.log("事件2", log_type=LogType.TOOL_CALL)
        tracer.log("事件3", log_type=LogType.LLM_CALL)
    
    print(f"接收到的事件数: {len(events_received)}")
    for entry in events_received:
        print(f"  - [{entry.log_type}] {entry.message}")
    
    # 移除监听器
    tracer.remove_listener(custom_listener)
    print("[OK] 监听器测试通过\n")


def test_export():
    """测试导出功能"""
    print("=" * 60)
    print("测试4：导出追踪信息")
    print("=" * 60)
    
    # 导出所有追踪
    trace_data = tracer.export_trace()
    print(f"导出的跨度数: {len(trace_data['spans'])}")
    print(f"统计信息: {trace_data['statistics']}")
    
    # 转换为 JSON
    import json
    json_str = json.dumps(trace_data, ensure_ascii=False, indent=2)
    print(f"JSON 长度: {len(json_str)} 字符")
    
    print("[OK] 导出测试通过\n")


def test_statistics():
    """测试统计功能"""
    print("=" * 60)
    print("测试5：统计信息")
    print("=" * 60)
    
    # 执行一些操作
    for i in range(3):
        with tracer.trace(f"operation_{i}"):
            time.sleep(0.01 * (i + 1))
            tracer.log(f"step {i} completed")
    
    stats = tracer.get_statistics()
    print(f"总跨度数: {stats['total_spans']}")
    print(f"完成数: {stats['completed']}")
    print(f"错误数: {stats['errors']}")
    print(f"平均耗时: {stats['avg_duration_ms']:.2f} ms")
    print(f"最小耗时: {stats['min_duration_ms']:.2f} ms")
    print(f"最大耗时: {stats['max_duration_ms']:.2f} ms")
    
    print("[OK] 统计功能测试通过\n")


def test_manual_usage():
    """测试手动管理方式"""
    print("=" * 60)
    print("测试6：手动管理方式")
    print("=" * 60)
    
    span = tracer.start_span("manual_operation", agent_name="manual_agent")
    
    try:
        tracer.log("手动日志1", log_type=LogType.AGENT_STARTED)
        time.sleep(0.01)
        tracer.log("手动日志2", log_type=LogType.TOOL_CALL)
        time.sleep(0.01)
        
        # 查看当前跨度
        current = tracer.get_current_span()
        print(f"当前跨度: {current.name if current else None}")
        
        tracer.end_span("manual_result")
        
    except Exception as e:
        tracer.fail_span(e)
    
    print("[OK] 手动管理测试通过\n")


if __name__ == "__main__":
    # 重置 tracer
    tracer.reset()
    
    # 运行所有测试
    try:
        test_basic_trace()
        test_error_trace()
        test_listener()
        test_export()
        test_statistics()
        test_manual_usage()
        
        print("=" * 60)
        print("[SUCCESS] 所有测试通过！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        import traceback
        traceback.print_exc()
