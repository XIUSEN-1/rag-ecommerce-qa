"""BGE-Reranker 重排序器

使用 CrossEncoder 模型对检索候选进行精排，计算 query-document 相关性分数。
单例模式，支持模型不可用时的降级处理。
"""
import logging
import numpy as np
from sentence_transformers import CrossEncoder

from .config import settings
from .database import get_db
from .model_utils import resolve_model_path, set_offline_mode

logger = logging.getLogger(__name__)


class Reranker:
    """BGE-Reranker 重排序器（单例）

    对混合检索后的父块候选列表进行语义精排。

    用法：
        reranker = Reranker()
        results = reranker.rerank(query, candidates)
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def _get_device(self) -> str:
        """自动检测可用设备：CUDA > CPU"""
        try:
            import torch
            if torch.cuda.is_available():
                logger.info("Using CUDA device: %s", torch.cuda.get_device_name(0))
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    def load(self):
        """加载 CrossEncoder 模型（懒加载）"""
        if self._model is None:
            model_path = resolve_model_path(settings.reranker_model_name)
            if model_path == settings.reranker_model_name:
                logger.warning("Reranker model not available locally, skipping")
                return None
            set_offline_mode()
            device = self._get_device()
            try:
                logger.info("Loading reranker model from: %s (device=%s)", model_path, device)
                self._model = CrossEncoder(model_path, device=device, trust_remote_code=True)
                self._model.model.eval()
                logger.info("Reranker model loaded successfully")
            except Exception as e:
                logger.error("Failed to load reranker: %s", e)
                self._model = None
        return self._model

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        """对候选结果重排序

        参数:
            query: 用户查询文本
            candidates: 候选列表 [{parent_id, score, child_count}]

        返回:
            重排序结果列表，按 rerank_score 降序，每项含：
            parent_id, content, source_doc, rerank_score, fusion_score, child_count
        """
        model = self.load()
        if model is None:
            logger.warning("Reranker not available, returning candidates as-is")
            return candidates

        parent_ids = [c["parent_id"] for c in candidates]

        # 获取父块内容
        with get_db() as db:
            placeholders = ",".join("?" * len(parent_ids))
            rows = db.execute(
                f"SELECT id, content, source_doc FROM parent_chunks WHERE id IN ({placeholders})",
                parent_ids
            ).fetchall()
        content_map = {
            r["id"]: {"content": r["content"], "source_doc": r["source_doc"]}
            for r in rows
        }

        # 构建 query-doc pairs
        pairs = []
        valid_indices = []
        for i, c in enumerate(candidates):
            info = content_map.get(c["parent_id"])
            if info:
                pairs.append((query, info["content"]))
                valid_indices.append(i)

        if not pairs:
            return []

        # 计算重排序分数
        try:
            scores = model.predict(pairs)
        except Exception as e:
            logger.error("Reranker predict failed: %s", e)
            return candidates

        results = []
        for orig_idx, score in zip(valid_indices, scores):
            pid = candidates[orig_idx]["parent_id"]
            info = content_map[pid]
            results.append({
                "parent_id": pid,
                "content": info["content"],
                "source_doc": info["source_doc"],
                "rerank_score": float(score),
                "fusion_score": candidates[orig_idx]["score"],
                "child_count": candidates[orig_idx]["child_count"],
            })

        results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return results


def retrieve_and_rerank(query: str, query_emb: np.ndarray,
                        faiss_index_mgr,
                        progress_callback=None) -> dict:
    """完整检索 + 重排序管线（便捷函数）

    流程：混合检索 → 子块→父块映射 → 重排序 → 取 Top-K

    返回:
        {"reranked": [...], "search_results": {...}, "total": int}
    """
    if progress_callback:
        progress_callback("查询改写")

    from .retriever import hybrid_search
    from .retriever import map_child_to_parent

    if progress_callback:
        progress_callback("混合检索")

    search_results = hybrid_search(query, query_emb, faiss_index_mgr)
    parent_results = search_results["parent_results"]

    if not parent_results:
        return {"reranked": [], "search_results": search_results, "total": 0}

    if progress_callback:
        progress_callback("重排序")

    reranker = Reranker()
    try:
        reranked = reranker.rerank(query, parent_results)
    except Exception as e:
        logger.error("Reranker error: %s, using fusion scores", e)
        reranked = parent_results

    return {
        "reranked": reranked[:settings.final_parent_top_k],
        "search_results": search_results,
        "total": len(reranked),
    }
