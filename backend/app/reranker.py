import numpy as np
import os
from sentence_transformers import CrossEncoder
from typing import Optional, Callable

from .config import settings
from .database import get_db


def _resolve_model_path(model_name: str) -> str:
    """优先从本地缓存加载模型，避免联网

    检查顺序：ModelScope 缓存 → HuggingFace 缓存 → 直接使用模型名（在线下载）
    """
    for cache_dir, repo_style in [
        (os.path.join(os.path.expanduser("~"), ".cache", "modelscope", "models"),
         lambda n: n.replace("/", "--")),
        (os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"),
         lambda n: f"models--{n.replace('/', '--')}"),
    ]:
        for snap_name in ["master", "main"]:
            model_path = os.path.join(cache_dir, repo_style(model_name), "snapshots", snap_name)
            for weight_file in ["pytorch_model.bin", "model.safetensors"]:
                file_path = os.path.join(model_path, weight_file)
                if os.path.exists(file_path):
                    # 检查是否是不完整的下载
                    if file_path.endswith(".incomplete") or \
                       os.path.getsize(file_path) < 1024 * 1024:  # < 1MB 太小
                        continue
                    print(f"[Reranker] Found model in local cache: {model_path}")
                    return model_path
    print(f"[Reranker] Local cache not found, using model name: {model_name}")
    return model_name


class Reranker:
    """BGE-Reranker 重排序器（单例模式）

    对混合检索后的父块候选列表进行精排，使用 CrossEncoder 模型
    计算 query-document 对的相关性分数。

    用法：
        reranker = Reranker()
        results = reranker.rerank(query="什么是人工智能", candidates=[...])
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def load(self):
        if self._model is None:
            model_path = _resolve_model_path(settings.reranker_model_name)
            # 模型未下载完成时跳过
            if model_path == settings.reranker_model_name:
                print("[Reranker] Model not available locally, skipping")
                return None
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                import signal
                print(f"[Reranker] Loading model from: {model_path}")
                self._model = CrossEncoder(
                    model_path,
                    trust_remote_code=True
                )
                self._model.model.eval()
                print("[Reranker] Model loaded successfully")
            except Exception as e:
                print(f"[Reranker] Failed to load: {e}")
                self._model = None
        return self._model

    def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        """对候选结果重排序

        参数:
            query: 用户查询文本
            candidates: 候选列表，每项格式为:
                {"parent_id": int, "score": float, "child_count": int}

        返回:
            重排序后的结果列表，按 rerank_score 降序排列，每项包含:
                - parent_id: 父块 ID
                - content: 父块内容
                - source_doc: 来源文档名
                - rerank_score: CrossEncoder 相关性分数
                - fusion_score: 融合检索阶段的分数
                - child_count: 命中子块数
        """
        model = self.load()
        parent_ids = [c["parent_id"] for c in candidates]

        # 获取父块内容
        with get_db() as db:
            placeholders = ",".join("?" * len(parent_ids))
            rows = db.execute(
                f"SELECT id, content, source_doc FROM parent_chunks WHERE id IN ({placeholders})",
                parent_ids
            ).fetchall()
        content_map = {r["id"]: {"content": r["content"], "source_doc": r["source_doc"]}
                       for r in rows}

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
        scores = model.predict(pairs)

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
                "child_count": candidates[orig_idx]["child_count"]
            })

        results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return results


def retrieve_and_rerank(query: str, query_emb: np.ndarray,
                        faiss_index_mgr,
                        progress_callback: Optional[Callable] = None) -> dict:
    """完整检索+重排序管线

    流程：查询改写 → 混合检索 → 子块→父块映射 → 重排序 → 取 Top-K

    参数:
        query: 用户查询文本
        query_emb: 查询的向量嵌入
        faiss_index_mgr: FAISS 索引管理器实例
        progress_callback: 进度回调函数，接收状态字符串

    返回:
        {
            "reranked": 最终重排序结果列表,
            "search_results": 混合检索原始结果,
            "total": 重排序后的候选总数
        }
    """
    if progress_callback:
        progress_callback("查询改写")

    from .retriever import hybrid_search
    from .retriever import map_child_to_parent

    if progress_callback:
        progress_callback("混合检索")

    # 混合检索 → 子块→父块映射
    search_results = hybrid_search(query, query_emb, faiss_index_mgr)
    parent_results = search_results["parent_results"]

    if not parent_results:
        return {"reranked": [], "search_results": search_results, "total": 0}

    if progress_callback:
        progress_callback("重排序")

    # 重排序
    reranker = Reranker()
    try:
        reranked = reranker.rerank(query, parent_results)
    except Exception as e:
        print(f"[Reranker] Error: {e}, using fusion scores as fallback")
        reranked = parent_results

    return {
        "reranked": reranked[:settings.final_parent_top_k],
        "search_results": search_results,
        "total": len(reranked)
    }
