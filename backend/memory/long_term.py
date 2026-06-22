"""
长期记忆模块
============

实现 Agent 的长期记忆功能，用于存储跨会话的重要知识和事实。

核心功能：
1. 知识存储：存储用户偏好、事实、知识
2. 语义检索：根据查询找到相关记忆
3. 记忆管理：增删改查、过期清理
4. 用户隔离：每个用户独立的长期记忆

与短期记忆对比：
- 短期记忆：当前会话的工作记忆（最近消息）
- 长期记忆：跨会话的持久知识（重要事实/偏好）

存储策略：
- 内存模式：运行时存储（重启丢失）
- 文件模式：JSON 文件持久化（可选）

使用示例：
    memory = LongTermMemory()
    
    # 存储记忆
    memory.store("user_1", "用户喜欢喝咖啡", type="preference")
    memory.store("user_1", "用户是Python开发者", type="fact")
    
    # 检索相关记忆
    results = memory.retrieve("咖啡", user_id="user_1")
    
    # 获取所有记忆
    all_memories = memory.get_all("user_1")
"""

import os
import json
import time
import hashlib
import uuid
from typing import List, Dict, Any, Optional
from collections import defaultdict
from datetime import datetime, timedelta

from pydantic import BaseModel, Field


class MemoryItem(BaseModel):
    """
    记忆条目
    
    单条长期记忆，包含内容、类型、重要性等信息。
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = Field(description="用户ID")
    content: str = Field(description="记忆内容")
    memory_type: str = Field(
        default="fact",
        description="记忆类型：preference(偏好)/fact(事实)/knowledge(知识)",
    )
    importance: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="重要性评分(0-1)，越高越重要",
    )
    keywords: List[str] = Field(default_factory=list, description="关键词列表")
    tags: List[str] = Field(default_factory=list, description="标签列表")
    source: str = Field(default="conversation", description="来源：conversation/system/user")
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    last_accessed: Optional[float] = Field(default=None, description="最后访问时间")
    access_count: int = Field(default=0, description="访问次数")
    expires_at: Optional[float] = Field(default=None, description="过期时间戳")


class LongTermMemory:
    """
    长期记忆管理器
    
    负责存储和检索跨会话的知识和事实。
    
    使用方法：
        memory = LongTermMemory()
        
        # 存储
        memory.store("user_1", "用户喜欢喝咖啡")
        
        # 检索
        results = memory.retrieve("咖啡", user_id="user_1")
        
        # 获取全部
        all_memories = memory.get_all("user_1")
    
    存储模式：
        1. 内存模式（默认）
        2. 文件模式：指定 storage_path 参数
    """

    def __init__(
        self,
        storage_path: Optional[str] = None,
        default_expiry_days: Optional[int] = None,
    ):
        """
        初始化长期记忆管理器
        
        Args:
            storage_path: JSON 文件路径（可选，用于持久化）
            default_expiry_days: 默认过期天数（None表示永不过期）
        """
        self._storage_path = storage_path
        self._default_expiry_days = default_expiry_days
        self._memories: Dict[str, List[MemoryItem]] = defaultdict(list)
        
        if storage_path and os.path.exists(storage_path):
            self._load_from_file()

    def store(
        self,
        user_id: str,
        content: str,
        memory_type: str = "fact",
        importance: float = 0.5,
        keywords: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        source: str = "conversation",
        expiry_days: Optional[int] = None,
    ) -> MemoryItem:
        """
        存储一条长期记忆
        
        Args:
            user_id: 用户ID
            content: 记忆内容
            memory_type: 记忆类型（preference/fact/knowledge）
            importance: 重要性评分(0-1)
            keywords: 关键词列表
            tags: 标签列表
            source: 来源
            expiry_days: 过期天数
        
        Returns:
            MemoryItem: 创建的记忆条目
        """
        now = time.time()
        expires_at = None
        
        if expiry_days is not None:
            expires_at = now + (expiry_days * 86400)
        elif self._default_expiry_days is not None:
            expires_at = now + (self._default_expiry_days * 86400)

        item = MemoryItem(
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance=importance,
            keywords=keywords or self._extract_keywords(content),
            tags=tags or [],
            source=source,
            expires_at=expires_at,
        )

        self._memories[user_id].append(item)
        self._save_to_file()

        return item

    def retrieve(
        self,
        query: str,
        user_id: Optional[str] = None,
        top_k: int = 5,
        min_score: float = 0.0,
        memory_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        根据查询检索相关记忆
        
        使用关键词匹配和重要性评分进行排序。
        
        Args:
            query: 查询文本
            user_id: 用户ID（可选，不传则搜索所有用户）
            top_k: 返回前K条结果
            min_score: 最低匹配分数
            memory_types: 记忆类型过滤
        
        Returns:
            排序后的记忆列表
        """
        candidates = []

        if user_id:
            user_memories = self._memories.get(user_id, [])
            candidates.extend(user_memories)
        else:
            for user_memories in self._memories.values():
                candidates.extend(user_memories)

        candidates = self._filter_expired(candidates)

        if memory_types:
            candidates = [
                m for m in candidates
                if m.memory_type in memory_types
            ]

        scored_items = []
        query_lower = query.lower()
        query_keywords = self._extract_keywords(query)

        for item in candidates:
            score = self._calculate_relevance(item, query_lower, query_keywords)
            score += item.importance * 0.3
            if item.last_accessed:
                recency = max(0, 1 - (time.time() - item.last_accessed) / 86400)
                score += recency * 0.1
            
            if score >= min_score:
                scored_items.append({
                    "item": item,
                    "score": round(score, 4),#四舍五入到4位小数
                })

        scored_items.sort(key=lambda x: x["score"], reverse=True)   # 按分数降序排序
        results = scored_items[:top_k]

        for result in results:
            result["item"].last_accessed = time.time()
            result["item"].access_count += 1                # 记录访问次数(+1)

        self._save_to_file()

        return [
            {
                "id": r["item"].id,
                "content": r["item"].content,
                "memory_type": r["item"].memory_type,
                "importance": r["item"].importance,
                "score": r["score"],
                "keywords": r["item"].keywords,
                "tags": r["item"].tags,
                "user_id": r["item"].user_id,
            }
            for r in results
        ]

    def get_all(
        self,
        user_id: str,
        memory_types: Optional[List[str]] = None,
        include_expired: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        获取用户的所有记忆
        
        Args:
            user_id: 用户ID
            memory_types: 记忆类型过滤
            include_expired: 是否包含已过期记忆
        
        Returns:
            记忆列表
        """
        memories = self._memories.get(user_id, [])

        if not include_expired:
            memories = self._filter_expired(memories)

        if memory_types:
            memories = [m for m in memories if m.memory_type in memory_types]

        return [
            {
                "id": m.id,
                "content": m.content,
                "memory_type": m.memory_type,
                "importance": m.importance,
                "keywords": m.keywords,
                "tags": m.tags,
                "created_at": m.created_at,
                "expires_at": m.expires_at,
            }
            for m in sorted(memories, key=lambda x: x.importance, reverse=True)
        ]

    def update(
        self,
        memory_id: str,
        user_id: str,
        new_content: Optional[str] = None,
        new_importance: Optional[float] = None,
        new_tags: Optional[List[str]] = None,
    ) -> bool:
        """
        更新指定记忆
        
        Args:
            memory_id: 记忆ID
            user_id: 用户ID
            new_content: 新内容
            new_importance: 新重要性
            new_tags: 新标签
        
        Returns:
            是否更新成功
        """
        for item in self._memories.get(user_id, []):
            if item.id == memory_id:
                if new_content is not None:
                    item.content = new_content
                    item.keywords = self._extract_keywords(new_content)
                if new_importance is not None:
                    item.importance = new_importance
                if new_tags is not None:
                    item.tags = new_tags
                item.updated_at = time.time()
                self._save_to_file()
                return True
        return False

    def delete(self, memory_id: str, user_id: str) -> bool:
        """
        删除指定记忆
        
        Args:
            memory_id: 记忆ID
            user_id: 用户ID
        
        Returns:
            是否删除成功
        """
        user_memories = self._memories.get(user_id, [])
        for i, item in enumerate(user_memories):
            if item.id == memory_id:
                user_memories.pop(i)
                self._save_to_file()
                return True
        return False

    def clear_user(self, user_id: str):
        """清空指定用户的所有记忆"""
        if user_id in self._memories:
            self._memories[user_id] = []
            self._save_to_file()

    def clear_all(self):
        """清空所有用户的记忆"""
        self._memories.clear()
        self._save_to_file()

    def get_stats(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """获取记忆统计信息"""
        if user_id:
            memories = self._memories.get(user_id, [])
            active = self._filter_expired(memories)
            return {
                "user_id": user_id,
                "total_count": len(memories),
                "active_count": len(active),
                "by_type": self._count_by_type(active),
                "avg_importance": (
                    sum(m.importance for m in active) / len(active)
                    if active else 0
                ),
            }
        else:
            all_memories = []
            for memories in self._memories.values():
                all_memories.extend(memories)
            active = self._filter_expired(all_memories)
            return {
                "user_count": len(self._memories),
                "total_count": len(all_memories),
                "active_count": len(active),
                "by_type": self._count_by_type(active),
            }

    def cleanup_expired(self) -> int:
        """清理所有过期记忆，返回清理数量"""
        cleaned = 0
        for user_id in self._memories:
            original = len(self._memories[user_id])
            self._memories[user_id] = self._filter_expired(self._memories[user_id])
            cleaned += original - len(self._memories[user_id])
        if cleaned > 0:
            self._save_to_file()
        return cleaned

    def _calculate_relevance(self, item: MemoryItem, query_lower: str, query_keywords: List[str]) -> float:
        """
        计算记忆与查询的相关性得分
        
        评分维度：
        1. 内容完全匹配（+1.0）
        2. 内容部分匹配（+0.3-0.8）
        3. 关键词匹配（+0.5）
        4. 标签匹配（+0.3）
        """
        score = 0.0
        content_lower = item.content.lower()

        if query_lower in content_lower:
            score += 1.0
        else:
            for keyword in query_keywords:
                if keyword in content_lower:
                    score += 0.3
                elif any(kw in content_lower for kw in keyword.split()):
                    score += 0.2

        item_keywords_lower = [k.lower() for k in item.keywords]
        for keyword in query_keywords:
            if keyword in item_keywords_lower:
                score += 0.5

        item_tags_lower = [t.lower() for t in item.tags]
        for keyword in query_keywords:
            if keyword in item_tags_lower:
                score += 0.3

        if item.memory_type == "preference":
            score += 0.1

        return score

    def _filter_expired(self, memories: List[MemoryItem]) -> List[MemoryItem]:
        """过滤掉过期的记忆"""
        now = time.time()
        return [
            m for m in memories
            if m.expires_at is None or m.expires_at > now
        ]

    def _extract_keywords(self, text: str) -> List[str]:
        """
        简易关键词提取
        
        提取中英文关键词，去除常见停用词。
        """
        stopwords = {
            "的", "了", "是", "在", "和", "与", "或", "不", "也",
            "the", "a", "an", "is", "are", "was", "were", "in",
            "and", "or", "not", "but", "for", "with", "to", "of",
        }

        text_lower = text.lower()
        keywords = []

        words = []
        for separator in [" ", "，", "。", "、", "！", "？", ",", ".", "!", "?", ";", "；", ":", "："]:
            text_lower = text_lower.replace(separator, " ")

        for word in text_lower.split():
            word = word.strip()
            if word and word not in stopwords and len(word) >= 1:
                words.append(word)

        for word in words:
            if word not in keywords:
                keywords.append(word)

        if len(text) >= 2:
            for i in range(len(text) - 1):
                bigram = text[i:i+2]
                if bigram not in keywords:
                    keywords.append(bigram)

        return keywords[:10]

    def _count_by_type(self, memories: List[MemoryItem]) -> Dict[str, int]:
        """按类型统计记忆数量"""
        counts = defaultdict(int)
        for m in memories:
            counts[m.memory_type] += 1
        return dict(counts)

    def _save_to_file(self):
        """保存到JSON文件"""
        if not self._storage_path:
            return

        try:
            data = {
                user_id: [item.model_dump() for item in items]
                for user_id, items in self._memories.items()
            }

            os.makedirs(os.path.dirname(self._storage_path) or ".", exist_ok=True)

            with open(self._storage_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _load_from_file(self):
        """从JSON文件加载"""
        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for user_id, items_data in data.items():
                self._memories[user_id] = [
                    MemoryItem(**item) for item in items_data
                ]
        except Exception:
            pass


class EpisodicMemory:
    """
    事件记忆工具
    
    轻量级的记忆工具，适合存储结构化事件。
    """

    def __init__(self):
        self._events: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def record(
        self,
        user_id: str,
        event_type: str,
        description: str,
        data: Optional[Dict[str, Any]] = None,
    ):
        """记录一个事件"""
        event = {
            "id": str(uuid.uuid4()),
            "type": event_type,
            "description": description,
            "data": data or {},
            "timestamp": time.time(),
        }
        self._events[user_id].append(event)
        return event

    def query(
        self,
        user_id: str,
        event_type: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """查询事件"""
        events = self._events.get(user_id, [])

        if event_type:
            events = [e for e in events if e["type"] == event_type]

        return sorted(events, key=lambda x: x["timestamp"], reverse=True)[:limit]

    def clear(self, user_id: Optional[str] = None):
        """清空事件"""
        if user_id:
            self._events[user_id] = []
        else:
            self._events.clear()
