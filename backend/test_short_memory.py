"""
短期记忆测试
============

测试 ShortTermMemory 的核心功能：
1. 添加消息
2. 获取历史
3. 窗口滑动
4. Session 隔离
5. Token 估算
"""

import sys
sys.path.insert(0, "backend")

from memory import ShortTermMemory, ConversationWindow


def test_basic_usage():
    """测试基础使用"""
    print("=" * 60)
    print("测试1：基础使用")
    print("=" * 60)

    memory = ShortTermMemory(max_messages=5)

    memory.add_message("session_1", "user", "你好")
    memory.add_message("session_1", "assistant", "Hi!")
    memory.add_message("session_1", "user", "今天天气怎样？")
    memory.add_message("session_1", "assistant", "今天晴天，25度")

    history = memory.get_history("session_1")
    print(f"消息数量: {len(history)}")
    for msg in history:
        print(f"  [{msg['role']}]: {msg['content']}")

    stats = memory.get_stats("session_1")
    print(f"统计: {stats}")
    print("[OK] 基础使用测试通过\n")


def test_window_sliding():
    """测试窗口滑动"""
    print("=" * 60)
    print("测试2：窗口滑动（max_messages=3）")
    print("=" * 60)

    memory = ShortTermMemory(max_messages=3)

    for i in range(5):
        memory.add_message("session_1", "user", f"消息 {i+1}")

    history = memory.get_history("session_1")
    print(f"添加5条消息后，实际保留: {len(history)} 条")
    for msg in history:
        print(f"  [{msg['role']}]: {msg['content']}")

    assert len(history) <= 4  # 最多3条 + 可能1条摘要
    print("[OK] 窗口滑动测试通过\n")


def test_session_isolation():
    """测试 Session 隔离"""
    print("=" * 60)
    print("测试3：Session 隔离")
    print("=" * 60)

    memory = ShortTermMemory()

    memory.add_message("user_A", "user", "我是用户A")
    memory.add_message("user_B", "user", "我是用户B")
    memory.add_message("user_A", "assistant", "你好A")
    memory.add_message("user_B", "assistant", "你好B")

    history_A = memory.get_history("user_A")
    history_B = memory.get_history("user_B")

    print(f"用户A的历史: {[m['content'] for m in history_A]}")
    print(f"用户B的历史: {[m['content'] for m in history_B]}")

    assert len(history_A) == 2
    assert len(history_B) == 2
    print("[OK] Session 隔离测试通过\n")


def test_token_estimation():
    """测试 Token 估算"""
    print("=" * 60)
    print("测试4：Token 估算")
    print("=" * 60)

    memory = ShortTermMemory()

    msg1 = memory.add_message("s1", "user", "你好世界")
    msg2 = memory.add_message("s1", "user", "Hello World")
    msg3 = memory.add_message("s1", "user", "你好世界 Hello World")

    print(f"'你好世界' tokens: {msg1.token_count}")
    print(f"'Hello World' tokens: {msg2.token_count}")
    print(f"'你好世界 Hello World' tokens: {msg3.token_count}")

    assert msg1.token_count > 0
    assert msg2.token_count > 0
    print("[OK] Token 估算测试通过\n")


def test_get_context_for_prompt():
    """测试获取 LLM 上下文"""
    print("=" * 60)
    print("测试5：获取 LLM 上下文")
    print("=" * 60)

    memory = ShortTermMemory()

    memory.add_message("s1", "user", "你好")
    memory.add_message("s1", "assistant", "Hi!")
    memory.add_message("s1", "user", "你叫什么名字？")

    context = memory.get_context_for_prompt("s1")
    print(f"上下文格式: {context}")
    assert all("role" in m and "content" in m for m in context)
    print("[OK] LLM 上下文测试通过\n")


def test_clear():
    """测试清空"""
    print("=" * 60)
    print("测试6：清空记忆")
    print("=" * 60)

    memory = ShortTermMemory()

    memory.add_message("s1", "user", "消息1")
    memory.add_message("s1", "assistant", "回复1")

    stats_before = memory.get_stats("s1")
    print(f"清空前: {stats_before}")

    memory.clear("s1")

    stats_after = memory.get_stats("s1")
    print(f"清空后: {stats_after}")

    assert stats_after["message_count"] == 0
    print("[OK] 清空测试通过\n")


def test_conversation_window():
    """测试对话窗口工具"""
    print("=" * 60)
    print("测试7：ConversationWindow")
    print("=" * 60)

    window = ConversationWindow(max_messages=3)

    window.add("user", "问题1")
    window.add("assistant", "回答1")
    window.add("user", "问题2")
    window.add("assistant", "回答2")
    window.add("user", "问题3")

    messages = window.get_messages()
    print(f"添加5条，max=3，实际: {len(messages)} 条")
    for msg in messages:
        print(f"  [{msg['role']}]: {msg['content']}")

    assert len(messages) == 3
    print("[OK] ConversationWindow 测试通过\n")


def test_summary_placeholder():
    """测试摘要功能（无 LLM 时不触发）"""
    print("=" * 60)
    print("测试8：摘要功能（无 LLM）")
    print("=" * 60)

    memory = ShortTermMemory(max_messages=3, summary_threshold=5)

    for i in range(8):
        memory.add_message("s1", "user", f"消息 {i+1}")

    history = memory.get_history("s1")
    summary = memory.get_summary("s1")

    print(f"消息数量: {len(history)}")
    print(f"摘要: {summary}")
    print("[OK] 摘要功能测试通过\n")


if __name__ == "__main__":
    try:
        test_basic_usage()
        test_window_sliding()
        test_session_isolation()
        test_token_estimation()
        test_get_context_for_prompt()
        test_clear()
        test_conversation_window()
        test_summary_placeholder()

        print("=" * 60)
        print("[SUCCESS] 所有短期记忆测试通过！")
        print("=" * 60)

    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        import traceback
        traceback.print_exc()
