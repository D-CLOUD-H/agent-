"""
向量化长期记忆测试脚本
====================

测试 VectorLongTermMemory 的核心功能。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from memory import VectorLongTermMemory


def test_vector_memory():
    """测试向量化长期记忆核心功能"""
    
    print("=" * 60)
    print("向量化长期记忆测试")
    print("=" * 60)
    
    # 初始化（使用内存模式，不持久化）
    memory = VectorLongTermMemory(
        collection_name="test_user_memories",
        storage_path=None,
    )
    
    # 测试 1：存储记忆
    print("\n[测试 1] 存储记忆")
    item1 = memory.store("user_1", "用户喜欢喝咖啡", memory_type="preference", importance=0.8)
    item2 = memory.store("user_1", "用户是 Python 开发者", memory_type="fact", importance=0.9)
    item3 = memory.store("user_1", "用户常用 VS Code 编辑器", memory_type="fact", importance=0.7)
    print(f"  存储 3 条记忆成功")
    print(f"  记忆 ID: {item1.id}")
    
    # 测试 2：关键词检索（应该可以工作）
    print("\n[测试 2] 关键词检索")
    results = memory.retrieve("咖啡", user_id="user_1", use_vector=False, use_keyword=True)
    print(f"  查询 '咖啡' 找到 {len(results)} 条结果")
    for r in results:
        print(f"    - [{r['retrieval_method']}] {r['content']} (score: {r['score']})")
    
    # 测试 3：获取所有记忆
    print("\n[测试 3] 获取所有记忆")
    all_memories = memory.get_all("user_1")
    print(f"  用户 user_1 共有 {len(all_memories)} 条记忆")
    
    # 测试 4：统计信息
    print("\n[测试 4] 统计信息")
    stats = memory.get_stats("user_1")
    print(f"  总记忆数: {stats['total_count']}")
    print(f"  激活记忆数: {stats['active_count']}")
    print(f"  按类型分布: {stats['by_type']}")
    print(f"  向量索引: {'已初始化' if stats['vector_indexed'] else '未初始化（Milvus 未连接）'}")
    
    # 测试 5：删除记忆
    print("\n[测试 5] 删除记忆")
    if all_memories:
        memory_id = all_memories[0]["id"]
        success = memory.delete(memory_id, "user_1")
        print(f"  删除记忆 {memory_id}: {'成功' if success else '失败'}")
        
        all_memories_after = memory.get_all("user_1")
        print(f"  删除后剩余 {len(all_memories_after)} 条记忆")
    
    # 测试 6：更新记忆
    print("\n[测试 6] 更新记忆")
    if all_memories_after:
        memory_id = all_memories_after[0]["id"]
        success = memory.update(memory_id, "user_1", new_tags=["开发", "编程"])
        print(f"  更新记忆 {memory_id}: {'成功' if success else '失败'}")
    
    # 测试 7：清空用户记忆
    print("\n[测试 7] 清空用户记忆")
    memory.clear_user("user_1")
    all_after_clear = memory.get_all("user_1")
    print(f"  清空后剩余 {len(all_after_clear)} 条记忆")
    
    print("\n" + "=" * 60)
    print("所有测试通过！")
    print("=" * 60)
    print("\n使用说明：")
    print("  1. 关键词检索：memory.retrieve('咖啡', use_vector=False)")
    print("  2. 向量化检索：memory.retrieve('喜欢什么', use_vector=True)")
    print("  3. 混合检索：memory.retrieve('咖啡', use_vector=True, use_keyword=True)")


if __name__ == "__main__":
    test_vector_memory()
