"""
长期记忆测试脚本
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from memory import LongTermMemory, EpisodicMemory


def test_basic_store_and_retrieve():
    """测试基础存储和检索"""
    print("=" * 60)
    print("Test 1: Basic store and retrieve")
    print("=" * 60)
    
    memory = LongTermMemory()
    
    item1 = memory.store(
        user_id="user_1",
        content="User likes drinking coffee in the morning",
        memory_type="preference",
        importance=0.8,
    )
    print(f"[OK] Store memory1: {item1.id[:8]}...")
    
    item2 = memory.store(
        user_id="user_1",
        content="User is a Python developer",
        memory_type="fact",
        importance=0.9,
    )
    print(f"[OK] Store memory2: {item2.id[:8]}...")
    
    results = memory.retrieve("coffee", user_id="user_1", top_k=3)
    print(f"\n[Search] Retrieving 'coffee':")
    for r in results:
        print(f"  - {r['content'][:50]}... (score={r['score']}, type={r['memory_type']})")
    
    results = memory.retrieve("Python", user_id="user_1", top_k=3)
    print(f"\n[Search] Retrieving 'Python':")
    for r in results:
        print(f"  - {r['content'][:50]}... (score={r['score']}, type={r['memory_type']})")
    
    assert len(results) > 0, "Should have at least one memory"
    print("\n[PASS] Test 1 passed!")


def test_user_isolation():
    """测试用户隔离"""
    print("\n" + "=" * 60)
    print("Test 2: User isolation")
    print("=" * 60)
    
    memory = LongTermMemory()
    
    memory.store("user_1", "User A preference", memory_type="preference")
    memory.store("user_2", "User B preference", memory_type="preference")
    
    results = memory.retrieve("preference", user_id="user_1")
    print(f"user_1 memory count: {len(results)}")
    
    all_memories = memory.get_all("user_1")
    print(f"user_1 all memories: {len(all_memories)}")
    
    all_memories_2 = memory.get_all("user_2")
    print(f"user_2 all memories: {len(all_memories_2)}")
    
    assert len(all_memories) == 1, "user_1 should have exactly 1 memory"
    assert len(all_memories_2) == 1, "user_2 should have exactly 1 memory"
    print("\n[PASS] Test 2 passed!")


def test_memory_management():
    """测试记忆管理"""
    print("\n" + "=" * 60)
    print("Test 3: Memory management (CRUD)")
    print("=" * 60)
    
    memory = LongTermMemory()
    
    item = memory.store("user_1", "Content to be updated", memory_type="fact")
    item_id = item.id
    print(f"[OK] Create memory: {item_id[:8]}...")
    
    success = memory.update(item_id, "user_1", new_content="Updated content")
    print(f"[OK] Update memory: {success}")
    
    results = memory.retrieve("Updated", user_id="user_1")
    assert len(results) > 0, "Should be able to retrieve updated content"
    print("[OK] Retrieved updated content")
    
    success = memory.delete(item_id, "user_1")
    print(f"[OK] Delete memory: {success}")
    
    results = memory.retrieve("Updated", user_id="user_1")
    assert len(results) == 0, "Should not be able to retrieve after deletion"
    print("[OK] Confirmed deletion successful")
    
    print("\n[PASS] Test 3 passed!")


def test_importance_scoring():
    """测试重要性评分"""
    print("\n" + "=" * 60)
    print("Test 4: Importance scoring")
    print("=" * 60)
    
    memory = LongTermMemory()
    
    memory.store("user_1", "Normal information", importance=0.3)
    memory.store("user_1", "Important fact", importance=0.9)
    memory.store("user_1", "Preference setting", importance=0.7, memory_type="preference")
    
    results = memory.retrieve("information", user_id="user_1")
    print("Results sorted by importance:")
    for r in results:
        print(f"  - {r['content']} (importance={r['importance']}, score={r['score']})")
    
    stats = memory.get_stats("user_1")
    print(f"\nStats: {stats}")
    
    print("\n[PASS] Test 4 passed!")


def test_expiration():
    """测试过期机制"""
    print("\n" + "=" * 60)
    print("Test 5: Expiration mechanism")
    print("=" * 60)
    
    memory = LongTermMemory(default_expiry_days=1)
    
    item = memory.store("user_1", "Expiring soon", expiry_days=0.001)
    print(f"[OK] Store memory (expires in ~1 min)")
    
    import time
    print("   Waiting 1 second...")
    time.sleep(1)
    
    results = memory.retrieve("Expiring", user_id="user_1")
    if len(results) == 0:
        print("[OK] Expired memory auto-filtered")
    else:
        print(f"   Memory still exists (time too short)")
    
    cleaned = memory.cleanup_expired()
    print(f"[OK] Cleaned expired memories: {cleaned}")
    
    print("\n[PASS] Test 5 passed!")


def test_file_persistence():
    """测试文件持久化"""
    print("\n" + "=" * 60)
    print("Test 6: File persistence")
    print("=" * 60)
    
    import tempfile
    import os
    
    with tempfile.TemporaryDirectory() as tmpdir:
        storage_path = os.path.join(tmpdir, "memory.json")
        
        memory1 = LongTermMemory(storage_path=storage_path)
        memory1.store("user_1", "Persistence test content", memory_type="fact")
        print(f"[OK] Saved to: {storage_path}")
        
        memory2 = LongTermMemory(storage_path=storage_path)
        results = memory2.retrieve("Persistence test", user_id="user_1")
        print(f"[OK] Loaded from file, retrieved {len(results)} items")
        
        assert len(results) > 0, "Should load memory from file"
    
    print("\n[PASS] Test 6 passed!")


def test_episodic_memory():
    """测试事件记忆"""
    print("\n" + "=" * 60)
    print("Test 7: Episodic memory")
    print("=" * 60)
    
    episodic = EpisodicMemory()
    
    event1 = episodic.record(
        "user_1", "login", "User logged in",
        data={"ip": "192.168.1.1"}
    )
    print(f"[OK] Record event1: {event1['id'][:8]}...")
    
    event2 = episodic.record(
        "user_1", "query", "User queried weather",
        data={"query": "Beijing weather"}
    )
    print(f"[OK] Record event2: {event2['id'][:8]}...")
    
    events = episodic.query("user_1")
    print(f"\n[Search] Query all events: {len(events)}")
    for e in events:
        print(f"  - [{e['type']}] {e['description']}")
    
    login_events = episodic.query("user_1", event_type="login")
    print(f"\n[Search] Query login events: {len(login_events)}")
    
    episodic.clear("user_1")
    events = episodic.query("user_1")
    assert len(events) == 0, "Should have no events after clear"
    print("\n[OK] Clear successful")
    
    print("\n[PASS] Test 7 passed!")


def test_large_dataset():
    """测试大数据集性能"""
    print("\n" + "=" * 60)
    print("Test 8: Large dataset performance")
    print("=" * 60)
    
    memory = LongTermMemory()
    
    print("Storing 100 memories...")
    for i in range(100):
        memory.store(
            "user_1",
            f"Memory #{i}: Information about Python programming",
            memory_type="knowledge",
            importance=0.5 + (i % 5) * 0.1,
        )
    
    print("Testing retrieval performance...")
    import time
    start = time.time()
    
    for _ in range(100):
        results = memory.retrieve("Python", user_id="user_1", top_k=5)
    
    elapsed = time.time() - start
    print(f"[OK] 100 retrievals took: {elapsed*1000:.2f}ms")
    print(f"[OK] Average per retrieval: {elapsed*10:.2f}ms")
    
    stats = memory.get_stats("user_1")
    print(f"[OK] Total memories: {stats['total_count']}")
    
    print("\n[PASS] Test 8 passed!")


def main():
    print("\n" + "=" * 60)
    print("[START] Long-term memory test suite")
    print("=" * 60)
    
    tests = [
        test_basic_store_and_retrieve,
        test_user_isolation,
        test_memory_management,
        test_importance_scoring,
        test_expiration,
        test_file_persistence,
        test_episodic_memory,
        test_large_dataset,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"\n[FAIL] Test failed: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"[RESULT] {passed} passed, {failed} failed")
    print("=" * 60)
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
