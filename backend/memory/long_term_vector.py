"""
向量长期记忆模块
==============

融合 RAG 技术的长期记忆，支持语义检索和关键词检索的混合检索。

核心能力：
1. 语义向量存储：记忆内容自动转为稠密向量
2. 关键词稀疏存储：同时生成 BM25 稀疏向量
3. 混合检索：稠密+稀疏融合检索（RRF 排序）
4. 持久化存储：基于 Milvus 向量数据库
5. 用户隔离：每个用户独立的记忆空间

与传统长期记忆对比：
- 传统：关键词匹配（"咖啡" 找不到 "coffee"）
- 向量化：语义匹配（"喜欢什么" ≈ "喜欢喝咖啡"）

依赖：
- EmbeddingService（embedding.py）：生成稠密/稀疏向量
- MilvusManager（milvus_client.py）：向量存储和检索

使用示例：
    from memory.long_term_vector import VectorLongTermMemory
    
    memory = VectorLongTermMemory(collection_name="user_memories")
    
    # 存储记忆（自动向量化）
    memory.store("user_1", "用户喜欢喝咖啡", memory_type="preference")
    
    # 混合检索（语义+关键词）
    results = memory.retrieve("喜欢什么", user_id="user_1")
"""

import os
import time
import json
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import defaultdict

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# 项目根目录（用于解析相对路径）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class VectorMemoryItem(BaseModel):
    """向量化记忆条目"""
    id: str = Field(description="记忆ID")
    user_id: str = Field(description="用户ID")
    content: str = Field(description="记忆内容")
    memory_type: str = Field(default="fact", description="记忆类型")
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    keywords: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    source: str = Field(default="conversation")
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    access_count: int = Field(default=0)
    expires_at: Optional[float] = Field(default=None)


class VectorLongTermMemory:
    """
    融合 RAG 的长期记忆管理器
    
    存储流程：元数据存本地 dict + 内容向量化后存 Milvus
    检索流程：查询向量化 + Milvus hybrid_retrieve + RRF 融合排序
    """

    def __init__(
        self,
        collection_name: str = "user_memories",
        dense_dim: Optional[int] = None,
        storage_path: Optional[str] = None,
        default_expiry_days: Optional[int] = None,
    ):
        self._collection_name = collection_name
        self._dense_dim = dense_dim or int(os.getenv("DENSE_EMBEDDING_DIM", "1024"))
        self._default_expiry_days = default_expiry_days
        
        # 转换为绝对路径，确保无论从哪个目录启动都能正确找到
        if storage_path:
            storage = Path(storage_path)
            if not storage.is_absolute():
                storage = _PROJECT_ROOT / storage
            self._storage_path = str(storage.resolve())
        else:
            self._storage_path = None
        
        self._metadata: Dict[str, Dict[str, VectorMemoryItem]] = defaultdict(dict)
        
        self._embedding_service = None
        self._milvus_manager = None
        self._initialized = False
        
        logger.info(f"[VectorLongTermMemory] 初始化: collection={collection_name}, storage_path={self._storage_path}")
        
        if self._storage_path and os.path.exists(self._storage_path):
            try:
                self._load_metadata()
                total_count = sum(len(v) for v in self._metadata.values())
                logger.info(f"[VectorLongTermMemory] 已加载 {total_count} 条记忆元数据")
            except Exception as e:
                logger.error(f"[VectorLongTermMemory] 加载元数据失败: {e}")

    def _ensure_initialized(self):
        """延迟初始化依赖，避免导入时就连接 Milvus"""
        if self._initialized:
            return
        
        try:
            try:
                from backend.embedding import EmbeddingService
                from backend.milvus_client import MilvusManager
            except ImportError:
                from embedding import EmbeddingService
                from milvus_client import MilvusManager
            
            self._embedding_service = EmbeddingService()
            self._milvus_manager = MilvusManager()
            self._milvus_manager.collection_name = self._collection_name
            self._milvus_manager.init_collection(dense_dim=self._dense_dim)
            self._initialized = True
            logger.info(f"[VectorLongTermMemory] Milvus初始化成功: collection={self._collection_name}")
            
        except ImportError as e:
            logger.warning(f"[VectorLongTermMemory] 导入依赖失败（将仅使用元数据存储）: {e}")
            self._initialized = False
        except Exception as e:
            logger.warning(f"[VectorLongTermMemory] Milvus初始化失败（将仅使用元数据存储）: {e}")
            self._initialized = False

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
    ) -> VectorMemoryItem:
        self._ensure_initialized()
        
        now = time.time()
        expires_at = None
        if expiry_days:
            expires_at = now + (expiry_days * 86400)
        elif self._default_expiry_days:
            expires_at = now + (self._default_expiry_days * 86400)
        
        item_id = hashlib.md5(f"{user_id}:{content}:{now}".encode()).hexdigest()
        
        item = VectorMemoryItem(
            id=item_id,
            user_id=user_id,
            content=content,
            memory_type=memory_type,
            importance=importance,
            keywords=keywords or self._extract_keywords(content),
            tags=tags or [],
            source=source,
            expires_at=expires_at,
        )
        
        self._metadata[user_id][item_id] = item
        
        if self._initialized:
            self._store_to_milvus(item)
        
        self._save_metadata()
        return item

    def _store_to_milvus(self, item: VectorMemoryItem):
        """将记忆内容向量化并存入 Milvus"""
        try:
            dense_embeddings = self._embedding_service.get_embeddings([item.content])
            sparse_embedding = self._embedding_service.get_sparse_embedding(item.content)
            
            data = [{
                "memory_id": item.id,
                "user_id": item.user_id,
                "dense_embedding": dense_embeddings[0],
                "sparse_embedding": sparse_embedding,
                "text": item.content,
                "memory_type": item.memory_type,
                "importance": item.importance,
                "tags": ",".join(item.tags) if item.tags else "",
                "created_at": item.created_at,
                "expires_at": item.expires_at or 0,
            }]
            
            self._milvus_manager.insert(data)
            
        except Exception:
            pass

    def retrieve(
        self,
        query: str,
        user_id: Optional[str] = None,
        top_k: int = 5,
        min_score: float = 0.0,
        memory_types: Optional[List[str]] = None,
        use_vector: bool = True,
        use_keyword: bool = True,
    ) -> List[Dict[str, Any]]:
        results = []
        
        if use_vector and self._initialized:
            vector_results = self._vector_retrieve(query, user_id, top_k)
            results.extend(vector_results)
        
        if use_keyword:
            keyword_results = self._keyword_retrieve(query, user_id, top_k)
            results.extend(keyword_results)
        
        if not use_vector and not use_keyword:
            return []
        
        merged = self._merge_results(results, top_k)
        
        if memory_types:
            merged = [r for r in merged if r["memory_type"] in memory_types]
        
        merged = [r for r in merged if r["score"] >= min_score]
        
        return merged

    def _vector_retrieve(self, query: str, user_id: Optional[str], top_k: int) -> List[Dict[str, Any]]:
        try:
            dense_embeddings = self._embedding_service.get_embeddings([query])
            sparse_embedding = self._embedding_service.get_sparse_embedding(query)
            
            filter_expr = ""
            if user_id:
                filter_expr = f'user_id == "{user_id}"'
            
            results = self._milvus_manager.hybrid_retrieve(
                dense_embedding=dense_embeddings[0],
                sparse_embedding=sparse_embedding,
                top_k=top_k,
                filter_expr=filter_expr,
            )
            
            formatted = []
            for r in results:
                item_id = r.get("memory_id", "")
                metadata = None
                for uid, items in self._metadata.items():
                    if item_id in items:
                        metadata = items[item_id]
                        break
                
                if metadata:
                    metadata.access_count += 1
                    metadata.last_accessed = time.time()
                    
                    formatted.append({
                        "id": metadata.id,
                        "content": metadata.content,
                        "memory_type": metadata.memory_type,
                        "importance": metadata.importance,
                        "score": r.get("score", 0.0) * 0.7 + metadata.importance * 0.3,
                        "keywords": metadata.keywords,
                        "tags": metadata.tags,
                        "user_id": metadata.user_id,
                        "retrieval_method": "vector",
                    })
            
            return formatted
            
        except Exception:
            return []

    def _keyword_retrieve(self, query: str, user_id: Optional[str], top_k: int) -> List[Dict[str, Any]]:
        candidates = []
        
        if user_id:
            candidates = list(self._metadata.get(user_id, {}).values())
        else:
            for items in self._metadata.values():
                candidates.extend(items.values())
        
        candidates = self._filter_expired(candidates)
        
        query_lower = query.lower()
        query_keywords = self._extract_keywords(query)
        
        scored_items = []
        for item in candidates:
            score = self._calculate_keyword_relevance(item, query_lower, query_keywords)
            score += item.importance * 0.3
            
            if score > 0:
                scored_items.append({
                    "item": item,
                    "score": round(score, 4),
                })
        
        scored_items.sort(key=lambda x: x["score"], reverse=True)
        results = scored_items[:top_k]
        
        for result in results:
            result["item"].access_count += 1
        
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
                "retrieval_method": "keyword",
            }
            for r in results
        ]

    def _merge_results(self, results: List[Dict], top_k: int) -> List[Dict]:
        """使用 RRF 思想融合多路检索结果"""
        id_scores = {}
        
        for i, result in enumerate(results):
            item_id = result.get("id", "")
            if item_id:
                rrf_score = 1.0 / (60 + i + 1)
                current_score = id_scores.get(item_id, 0.0)
                id_scores[item_id] = max(current_score, rrf_score + result.get("score", 0.0))
        
        sorted_ids = sorted(id_scores.items(), key=lambda x: x[1], reverse=True)
        
        merged_results = []
        seen_ids = set()
        
        for item_id, fused_score in sorted_ids:
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            
            for result in results:
                if result.get("id") == item_id:
                    result["score"] = round(fused_score, 4)
                    result["retrieval_method"] = "hybrid"
                    merged_results.append(result)
                    break
        
        return merged_results[:top_k]

    def get_all(self, user_id: str, memory_types: Optional[List[str]] = None, include_expired: bool = False) -> List[Dict[str, Any]]:
        self.reload_metadata()
        
        memories = list(self._metadata.get(user_id, {}).values())
        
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
                "retrieval_method": "metadata",
            }
            for m in sorted(memories, key=lambda x: x.importance, reverse=True)
        ]

    def update(self, memory_id: str, user_id: str, new_content: Optional[str] = None, new_importance: Optional[float] = None, new_tags: Optional[List[str]] = None) -> bool:
        item = self._metadata.get(user_id, {}).get(memory_id)
        if not item:
            return False
        
        if new_content is not None:
            item.content = new_content
            item.keywords = self._extract_keywords(new_content)
        if new_importance is not None:
            item.importance = new_importance
        if new_tags is not None:
            item.tags = new_tags
        
        item.updated_at = time.time()
        
        if self._initialized and new_content:
            self._store_to_milvus(item)
        
        self._save_metadata()
        return True

    def delete(self, memory_id: str, user_id: str) -> bool:
        if memory_id not in self._metadata.get(user_id, {}):
            return False
        
        del self._metadata[user_id][memory_id]
        
        if self._initialized:
            try:
                filter_expr = f'memory_id == "{memory_id}"'
                self._milvus_manager.delete(filter_expr=filter_expr)
            except Exception:
                pass
        
        self._save_metadata()
        return True

    def clear_user(self, user_id: str):
        self._metadata[user_id].clear()
        
        if self._initialized:
            try:
                filter_expr = f'user_id == "{user_id}"'
                self._milvus_manager.delete(filter_expr=filter_expr)
            except Exception:
                pass
        
        self._save_metadata()

    def clear_all(self):
        self._metadata.clear()
        
        if self._initialized:
            try:
                self._milvus_manager.drop_collection()
            except Exception:
                pass

    def get_stats(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        if user_id:
            memories = list(self._metadata.get(user_id, {}).values())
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
                "vector_indexed": self._initialized,
            }
        else:
            all_memories = []
            for items in self._metadata.values():
                all_memories.extend(items.values())
            active = self._filter_expired(all_memories)
            return {
                "user_count": len(self._metadata),
                "total_count": len(all_memories),
                "active_count": len(active),
                "by_type": self._count_by_type(active),
                "vector_indexed": self._initialized,
            }

    def cleanup_expired(self) -> int:
        cleaned = 0
        for user_id, items in self._metadata.items():
            expired_ids = [
                mid for mid, item in items.items()
                if item.expires_at and item.expires_at < time.time()
            ]
            for mid in expired_ids:
                del items[mid]
                cleaned += 1
                
                if self._initialized:
                    try:
                        filter_expr = f'memory_id == "{mid}"'
                        self._milvus_manager.delete(filter_expr=filter_expr)
                    except Exception:
                        pass
        
        if cleaned > 0:
            self._save_metadata()
        
        return cleaned

    def _calculate_keyword_relevance(self, item: VectorMemoryItem, query_lower: str, query_keywords: List[str]) -> float:
        score = 0.0
        content_lower = item.content.lower()

        if query_lower in content_lower:
            score += 1.0
        else:
            for keyword in query_keywords:
                if keyword in content_lower:
                    score += 0.3

        item_keywords_lower = [k.lower() for k in item.keywords]
        for keyword in query_keywords:
            if keyword in item_keywords_lower:
                score += 0.5

        item_tags_lower = [t.lower() for t in item.tags]
        for keyword in query_keywords:
            if keyword in item_tags_lower:
                score += 0.3

        return score

    def _filter_expired(self, memories: List[VectorMemoryItem]) -> List[VectorMemoryItem]:
        now = time.time()
        return [m for m in memories if m.expires_at is None or m.expires_at > now]

    def _extract_keywords(self, text: str) -> List[str]:
        stopwords = {"的", "了", "是", "在", "和", "与", "或", "不", "也", "the", "a", "an", "is", "are", "in", "and", "or"}

        text_lower = text.lower()
        for sep in [" ", "，", "。", "、", "！", "？", ",", ".", "!", "?"]:
            text_lower = text_lower.replace(sep, " ")

        keywords = []
        for word in text_lower.split():
            word = word.strip()
            if word and word not in stopwords:
                keywords.append(word)

        if len(text) >= 2:
            for i in range(len(text) - 1):
                bigram = text[i:i+2]
                if bigram not in keywords:
                    keywords.append(bigram)

        return keywords[:10]

    def _count_by_type(self, memories: List[VectorMemoryItem]) -> Dict[str, int]:
        counts = defaultdict(int)
        for m in memories:
            counts[m.memory_type] += 1
        return dict(counts)

    def _save_metadata(self):
        if not self._storage_path:
            return

        try:
            data = {
                user_id: {
                    mid: item.model_dump()
                    for mid, item in items.items()
                }
                for user_id, items in self._metadata.items()
            }

            os.makedirs(os.path.dirname(self._storage_path) or ".", exist_ok=True)

            with open(self._storage_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            logger.error(f"[VectorLongTermMemory] 保存元数据失败: {e}")

    def _load_metadata(self):
        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for user_id, items_data in data.items():
                self._metadata[user_id] = {
                    mid: VectorMemoryItem(**item_data)
                    for mid, item_data in items_data.items()
                }
                
        except FileNotFoundError:
            logger.info(f"[VectorLongTermMemory] 元数据文件不存在: {self._storage_path}")
        except Exception as e:
            logger.error(f"[VectorLongTermMemory] 加载元数据失败: {e}")

    def reload_metadata(self):
        """
        从文件重新加载元数据（解决多实例同步问题）
        
        当存在多个 VectorLongTermMemory 实例时（如 API 层的单例和
        Agent 执行时创建的实例），此方法用于从共享文件重新同步最新元数据。
        """
        if not self._storage_path or not os.path.exists(self._storage_path):
            return
        
        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for user_id, items_data in data.items():
                self._metadata[user_id] = {
                    mid: VectorMemoryItem(**item_data)
                    for mid, item_data in items_data.items()
                }
        except Exception:
            pass
