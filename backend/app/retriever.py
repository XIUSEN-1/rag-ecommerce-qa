"""混合检索模块

集成 FAISS 向量检索 + BM25 关键词检索，加权融合排序。
支持子块→父块映射和多命中奖励。
"""
import logging
import numpy as np
from rank_bm25 import BM25Okapi

from .database import get_db, safe_in_query
from .embedding import EmbeddingModel
from .config import settings

logger = logging.getLogger(__name__)


def _normalize(scores: list[float]) -> list[float]:
    """min-max 归一化到 [0, 1]"""
    arr = np.array(scores)
    if arr.max() == arr.min():
        return [0.5] * len(arr)
    return ((arr - arr.min()) / (arr.max() - arr.min())).tolist()


class BM25Index:
    """BM25 关键词检索索引（单例）"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._corpus = None
            cls._instance._bm25 = None
            cls._instance._id_map = None
        return cls._instance

    def load(self):
        """从数据库加载子块并构建 BM25 索引"""
        if self._bm25 is not None:
            return self._bm25

        with get_db() as db:
            rows = db.execute(
                "SELECT id, content FROM child_chunks ORDER BY id"
            ).fetchall()

        self._id_map = {i: r["id"] for i, r in enumerate(rows)}
        tokenized = [self._tokenize(r["content"]) for r in rows]
        self._bm25 = BM25Okapi(tokenized)
        self._corpus = [r["content"] for r in rows]
        logger.info("BM25 index loaded with %d documents", len(rows))
        return self._bm25

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """中文按字 + 英文按词混合分词"""
        import re
        tokens = []
        for segment in re.split(r'([a-zA-Z0-9]+)', text):
            if segment and re.match(r'[a-zA-Z0-9]', segment):
                tokens.append(segment.lower())
            else:
                tokens.extend(list(segment))
        return [t for t in tokens if t.strip()]

    def search(self, query: str, k: int = 15) -> list[dict]:
        """BM25 检索，返回 top-k 子块结果"""
        self.load()
        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "child_id": self._id_map[idx],
                    "score": float(scores[idx]),
                })
        return results


def vector_search(query_emb: np.ndarray, faiss_index_mgr, k: int = 15) -> list[dict]:
    """FAISS 向量检索"""
    child_ids, scores = faiss_index_mgr.search(query_emb, k)
    return [
        {"child_id": cid, "score": sc}
        for cid, sc in zip(child_ids, scores)
    ]


def bm25_search(query: str, k: int = 15) -> list[dict]:
    """BM25 关键词检索"""
    bm25 = BM25Index()
    return bm25.search(query, k)


def weighted_fusion(vector_results: list[dict],
                    bm25_results: list[dict],
                    vector_weight: float = 0.6,
                    bm25_weight: float = 0.4,
                    top_k: int = 25) -> list[dict]:
    """加权分数融合（向量 + BM25）"""
    vec_norm = _normalize([r["score"] for r in vector_results]) if vector_results else []
    bm25_norm = _normalize([r["score"] for r in bm25_results]) if bm25_results else []

    score_map: dict[int, float] = {}
    for i, r in enumerate(vector_results):
        score_map[r["child_id"]] = score_map.get(r["child_id"], 0) + vec_norm[i] * vector_weight
    for i, r in enumerate(bm25_results):
        score_map[r["child_id"]] = score_map.get(r["child_id"], 0) + bm25_norm[i] * bm25_weight

    sorted_items = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
    return [
        {"child_id": cid, "score": sc}
        for cid, sc in sorted_items[:top_k]
    ]


def get_child_parent_map(child_ids: list[int]) -> dict[int, int]:
    """批量查询 child_id → parent_id 映射"""
    if not child_ids:
        return {}
    with get_db() as db:
        rows = safe_in_query(
            db,
            "SELECT id, parent_id FROM child_chunks WHERE id IN ({placeholders})",
            child_ids,
        ).fetchall()
    return {r["id"]: r["parent_id"] for r in rows}


def map_child_to_parent(fused_results: list[dict]) -> list[dict]:
    """子块结果映射到父块，计算父块最终得分

    父块得分 = 命中子块最高分 + 多命中奖励（≥2 子块命中时 +0.05）
    """
    child_ids = [r["child_id"] for r in fused_results]
    child_parent_map = get_child_parent_map(child_ids)

    parent_scores: dict[int, list[float]] = {}
    for r in fused_results:
        pid = child_parent_map.get(r["child_id"])
        if pid is not None:
            parent_scores.setdefault(pid, []).append(r["score"])

    parent_results = []
    for pid, scores in parent_scores.items():
        base_score = max(scores)
        if len(scores) >= 2:
            base_score += 0.05  # 多命中奖励
        parent_results.append({
            "parent_id": pid,
            "score": base_score,
            "child_count": len(scores),
        })

    parent_results.sort(key=lambda x: x["score"], reverse=True)
    return parent_results


def hybrid_search(query: str, query_emb: np.ndarray,
                  faiss_index_mgr) -> dict:
    """完整混合检索管线

    流程：向量检索 → BM25 检索 → 加权融合 → 子块→父块映射
    """
    vec_results = vector_search(query_emb, faiss_index_mgr, k=settings.vector_top_k)
    bm25_results = bm25_search(query, k=settings.bm25_top_k)

    fused = weighted_fusion(
        vec_results, bm25_results,
        vector_weight=settings.vector_weight,
        bm25_weight=settings.bm25_weight,
        top_k=settings.fusion_top_k,
    )

    parent_results = map_child_to_parent(fused)

    return {
        "vector_results": vec_results,
        "bm25_results": bm25_results,
        "fused_results": fused[:settings.fusion_top_k],
        "parent_results": parent_results[:settings.reranker_top_k],
        "fuse_scores": [r["score"] for r in fused[:settings.fusion_top_k]],
    }
