import json
import time
import uuid
import asyncio
from typing import AsyncGenerator
from collections import OrderedDict

from .config import settings
from .database import get_db
from .embedding import EmbeddingModel
from .retriever import hybrid_search, map_child_to_parent, bm25_search
from .reranker import Reranker
from .query_rewriter import QueryRewriter
from .generator import Generator
from .fallback import should_fallback, generate_fallback_response
from .data_ingestion import FaissIndexManager


class QueryCache:
    """热点查询缓存（LRU），避免重复检索热门问题"""

    def __init__(self, capacity: int = 20):
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._capacity = capacity

    def _normalize(self, query: str) -> str:
        """标准化查询文本作为缓存键"""
        import re
        q = query.strip().lower()
        q = re.sub(r'[^一-鿿\w]', '', q)  # 去标点，保留中文+英文
        return q

    def get(self, query: str) -> dict | None:
        key = self._normalize(query)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def set(self, query: str, answer: str, sources: list, latency_ms: float):
        key = self._normalize(query)
        if len(self._cache) >= self._capacity:
            self._cache.popitem(last=False)
        self._cache[key] = {
            "answer": answer,
            "sources": sources,
            "latency_ms": latency_ms,
            "cached": True
        }


query_cache = QueryCache(capacity=20)


class ChatService:
    """RAG 聊天编排服务

    编排完整的 RAG 流水线：
        0. 查询改写
        1. 混合检索（向量 + BM25）
        2. 重排序（BGE-Reranker）
        3. 兜底判断
        4. 生成回答（含句级溯源）
        5. SSE 流式输出

    支持多层降级：
        - FAISS 索引未建时降级为纯 BM25 检索
        - Reranker 模型未就绪时用融合分数排序
        - 检索质量不足时触发兜底回复
    """

    def __init__(self):
        self.embedder = EmbeddingModel()
        self.reranker = Reranker()
        self.rewriter = QueryRewriter()
        self.generator = Generator()
        self.faiss_mgr = FaissIndexManager()
        self._faiss_loaded = False

    def _ensure_faiss(self):
        """尝试加载 FAISS 索引，失败则标记为 BM25 模式"""
        if not self._faiss_loaded:
            try:
                self.faiss_mgr.load()
                self._faiss_loaded = True
            except FileNotFoundError:
                print("[ChatService] FAISS index not found, running in BM25-only mode (Level 2)")

    def _get_history(self, session_id: str, limit: int = 4) -> list[dict]:
        """获取最近的对话历史（最近 N 轮，即 2*N 条消息）"""
        with get_db() as db:
            rows = db.execute(
                """SELECT role, content FROM messages
                   WHERE session_id = ? ORDER BY created_at DESC LIMIT ?""",
                (session_id, limit * 2)
            ).fetchall()
        history = [{"role": r["role"], "content": r["content"]} for r in rows]
        history.reverse()
        return history

    def _save_message(self, session_id: str, role: str, content: str,
                      metadata: dict = None):
        """保存对话消息到数据库"""
        msg_id = str(uuid.uuid4())
        with get_db() as db:
            db.execute(
                "INSERT OR IGNORE INTO sessions (id) VALUES (?)",
                (session_id,)
            )
            db.execute(
                """INSERT INTO messages (id, session_id, role, content, metadata)
                   VALUES (?, ?, ?, ?, ?)""",
                (msg_id, session_id, role, content, json.dumps(metadata or {}))
            )
        return msg_id

    def _perform_retrieval(self, rewritten_query: str, query_emb):
        """执行混合检索 + 重排序，含多层降级

        降级层级：
            Level 1：FAISS + BM25 混合检索 + BGE-Reranker
            Level 2：BM25 单独检索 + 子块到父块映射（无 FAISS）
            Level 3：Reranker 失败时用融合分数降序排序
        """
        search_results = None
        reranked = []

        try:
            if self._faiss_loaded:
                # Level 1：完整混合检索管线
                raw_results = hybrid_search(
                    rewritten_query, query_emb, self.faiss_mgr
                )
                parent_results = raw_results["parent_results"]
                if parent_results:
                    search_results = raw_results
                    # 尝试重排序（失败则用融合分数排序）
                    try:
                        reranked = self.reranker.rerank(rewritten_query, parent_results)
                    except Exception as e:
                        print(f"[ChatService] Reranker error: {e}, falling back to fusion scores")
                        # 降级：用融合分数降序排序，补充 content 和 source_doc
                        reranked = self._fusion_score_fallback(parent_results)
            else:
                # Level 2：纯 BM25 检索（FAISS 不可用）
                print("[ChatService] FAISS unavailable, using BM25 only")
                bm25_results = bm25_search(rewritten_query, k=settings.vector_top_k)
                if bm25_results:
                    parent_results = map_child_to_parent(bm25_results)
                    reranked = self._fusion_score_fallback(parent_results)
        except Exception as e:
            print(f"[ChatService] Retrieval error: {e}")

        return search_results, reranked

    def _fusion_score_fallback(self, parent_results: list[dict]) -> list[dict]:
        """当 Reranker 不可用时，用融合分数排序并填充 content/source_doc"""
        from .database import get_db

        if not parent_results:
            return []

        parent_ids = [p["parent_id"] for p in parent_results]
        with get_db() as db:
            placeholders = ",".join("?" * len(parent_ids))
            rows = db.execute(
                f"SELECT id, content, source_doc FROM parent_chunks WHERE id IN ({placeholders})",
                parent_ids
            ).fetchall()
        content_map = {r["id"]: {"content": r["content"], "source_doc": r["source_doc"]}
                       for r in rows}

        results = []
        for p in parent_results:
            info = content_map.get(p["parent_id"])
            if info:
                results.append({
                    "parent_id": p["parent_id"],
                    "content": info["content"],
                    "source_doc": info["source_doc"],
                    "rerank_score": p.get("score", 0),
                    "fusion_score": p.get("score", 0),
                    "child_count": p.get("child_count", 0)
                })

        results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return results

    async def chat(self, session_id: str, query: str,
                   progress_callback=None) -> AsyncGenerator[str, None]:
        """执行完整的 RAG 聊天流程，通过 SSE 流式返回结果

        参数:
            session_id: 会话 ID
            query: 用户原始查询
            progress_callback: 进度回调，接收 {"step": str, "label": str} 字典

        Yields:
            JSON 格式的 SSE 事件字符串：
            - {"type": "stream", "content": "..."}  流式回答片段
            - {"type": "fallback", "answer": "...", "metadata": {...}}  兜底回复
            - {"type": "done", "message_id": "...", "sources": [...], "latency_ms": ...}  结束信号
        """
        start_time = time.time()

        # 步骤 0：热点查询缓存
        cached = query_cache.get(query)
        if cached:
            latency = round((time.time() - start_time) * 1000, 1)
            yield json.dumps({"type": "stream", "content": cached["answer"]}, ensure_ascii=False)
            yield json.dumps({
                "type": "done", "message_id": "",
                "sources": cached.get("sources", []),
                "latency_ms": latency,
                "cached": True
            }, ensure_ascii=False)
            return

        self._ensure_faiss()

        # 步骤 0：查询改写
        if progress_callback:
            progress_callback({"step": "query_rewrite", "label": "正在理解您的问题..."})
        rewritten_query = self.rewriter.rewrite(query)

        # 生成查询嵌入
        query_emb = self.embedder.encode_query(rewritten_query)

        # 步骤 1-2：混合检索 + 重排序（含降级）
        if progress_callback:
            progress_callback({"step": "hybrid_search", "label": "正在检索知识库..."})

        search_results, reranked = self._perform_retrieval(rewritten_query, query_emb)

        # 步骤 3：兜底判断
        # 判断是否使用了 Reranker（分数来自 CrossEncoder 而非融合回退）
        used_reranker = reranked and abs(reranked[0].get("rerank_score", 0) -
                                          reranked[0].get("fusion_score", 0)) > 0.001
        # Reranker 分数分布不同（范围更宽），用更低的阈值
        threshold = 0.2 if used_reranker else 0.6
        top_scores = [r.get("rerank_score", r.get("fusion_score", 0))
                      for r in reranked[:settings.final_parent_top_k]]
        fallback_decision = should_fallback(query, top_scores, threshold=threshold)

        # 步骤 4：生成或兜底
        if fallback_decision["need_fallback"]:
            reasons = fallback_decision.get("reasons", [])
            # 判断是否仅因检索质量不足，而非敏感/转人工
            is_retrieval_only = not any("敏感" in r or "人工" in r or "主动" in r
                                        for r in reasons)
            if is_retrieval_only:
                # 仅检索无结果 → 用 DeepSeek 无上下文自然回应
                if progress_callback:
                    progress_callback({"step": "generate", "label": "正在生成回答..."})
                history = self._get_history(session_id)
                no_context_prompt = (
                    "你是一个友好的电商客服助手。"
                    "用户说了一句和你的知识库无关的话（可能是问候、闲聊或其他内容）。"
                    "请用自然的客服口吻回应，保持友好，并引导用户提出关于退换货、"
                    "物流、商品等方面的问题。回答要简短自然。\n\n"
                    f"用户：{query}"
                )
                full_answer = ""
                async for text in self.generator.stream_chat(no_context_prompt):
                    full_answer += text
                    yield json.dumps({"type": "stream", "content": text}, ensure_ascii=False)
                self._save_message(session_id, "assistant", full_answer)
                latency = round((time.time() - start_time) * 1000, 1)
                yield json.dumps({"type": "done", "message_id": "", "sources": [],
                                   "latency_ms": latency}, ensure_ascii=False)
                return
            else:
                # 敏感词/主动转人工 → 返回转人工模板
                if progress_callback:
                    progress_callback({"step": "fallback", "label": "无法回答"})
                fallback_resp = generate_fallback_response(reasons)
                self._save_message(session_id, "assistant", fallback_resp["answer"],
                                   metadata=fallback_resp["metadata"])
                yield json.dumps({
                    "type": "fallback",
                    "answer": fallback_resp["answer"],
                    "metadata": fallback_resp["metadata"]
                }, ensure_ascii=False)
                return

        # 取 Top K 父块
        top_contexts = reranked[:settings.final_parent_top_k]
        if not top_contexts:
            # 无检索结果，直接生成（仅靠历史对话和模型自身知识）
            if progress_callback:
                progress_callback({"step": "generate", "label": "正在生成回答..."})
            history = self._get_history(session_id)
            contexts = []
            full_answer = ""
            async for text in self.generator.generate(query, contexts, history):
                full_answer += text
                yield json.dumps({
                    "type": "stream",
                    "content": text
                }, ensure_ascii=False)
            self._save_message(session_id, "assistant", full_answer)
            return

        # 构建检索过程数据（用于溯源展示）
        retrieval_data = []
        for ctx in top_contexts:
            retrieval_data.append({
                "parent_id": ctx["parent_id"],
                "content": ctx["content"][:200] + "..." if len(ctx["content"]) > 200 else ctx["content"],
                "source_doc": ctx.get("source_doc", ""),
                "score": round(ctx.get("rerank_score", 0), 4)
            })

        if progress_callback:
            progress_callback({"step": "generate", "label": "正在生成回答..."})

        history = self._get_history(session_id)
        contexts = top_contexts
        full_answer = ""

        # 步骤 5：流式生成
        async for text in self.generator.generate(query, contexts, history):
            full_answer += text
            yield json.dumps({
                "type": "stream",
                "content": text
            }, ensure_ascii=False)

        # 保存完整回答
        latency = (time.time() - start_time) * 1000
        msg_id = self._save_message(session_id, "assistant", full_answer, metadata={
            "latency_ms": round(latency, 1),
            "retrieval_count": len(top_contexts),
            "rewritten_query": rewritten_query,
            "retrieval_sources": retrieval_data
        })

        # 存入热点缓存（供后续相同问题直接返回）
        query_cache.set(query, full_answer, retrieval_data, latency)

        # 发送结束信号（含元数据和溯源信息）
        yield json.dumps({
            "type": "done",
            "message_id": msg_id,
            "sources": retrieval_data,
            "latency_ms": round(latency, 1)
        }, ensure_ascii=False)
