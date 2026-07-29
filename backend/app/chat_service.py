"""RAG 聊天编排服务

编排完整的 RAG 流水线：查询改写 → 混合检索 → 重排序 → 兜底判断 → 生成回答。
支持多层降级和热点查询缓存。
"""
import json
import time
import uuid
import logging
from typing import AsyncGenerator
from collections import OrderedDict

from .config import settings
from .database import get_db, safe_in_query
from .embedding import EmbeddingModel
from .retriever import hybrid_search, bm25_search
from .reranker import Reranker
from .query_rewriter import QueryRewriter
from .generator import Generator
from .fallback import should_fallback, generate_fallback_response
from .data_ingestion import FaissIndexManager

logger = logging.getLogger(__name__)


class QueryCache:
    """热点查询 LRU 缓存

    对重复出现的热门查询跳过检索 + 生成管线，直接返回缓存结果。
    容量固定（默认 20 槽），淘汰最近最少使用项。
    """

    def __init__(self, capacity: int = 20):
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._capacity = capacity

    @staticmethod
    def _normalize(query: str) -> str:
        """标准化查询文本作为缓存键：去标点、转小写"""
        import re
        q = query.strip().lower()
        q = re.sub(r'[^\w一-鿿]', '', q)
        return q

    def get(self, query: str) -> dict | None:
        """获取缓存，命中时刷新 LRU 位置"""
        key = self._normalize(query)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def set(self, query: str, answer: str, sources: list, latency_ms: float):
        """写入缓存，超容量时淘汰最久未使用的"""
        key = self._normalize(query)
        if len(self._cache) >= self._capacity:
            self._cache.popitem(last=False)
        self._cache[key] = {
            "answer": answer,
            "sources": sources,
            "latency_ms": latency_ms,
            "cached": True,
        }


query_cache = QueryCache(capacity=20)


class ChatService:
    """RAG 聊天编排服务

    支持多层降级：
        Level 1：FAISS + BM25 混合检索 + BGE-Reranker
        Level 2：BM25 单独检索（FAISS 不可用时）
        Level 3：Reranker 不可用时用融合分数排序
    """

    def __init__(self):
        self.embedder = EmbeddingModel()
        self.reranker = Reranker()
        self.rewriter = QueryRewriter()
        self.generator = Generator()
        self.faiss_mgr = FaissIndexManager()
        self._faiss_loaded = False

    def warmup(self):
        """预热加载所有模型和索引（启动时调用，避免首次请求冷启动）"""
        logger.info("Warming up models...")

        # 尝试加载 FAISS 索引
        try:
            self.faiss_mgr.load()
            self._faiss_loaded = True
            logger.info("FAISS index loaded (%d vectors)",
                        self.faiss_mgr.index.ntotal if hasattr(self.faiss_mgr, 'index')
                        and self.faiss_mgr.index else 0)
        except Exception as e:
            logger.warning("FAISS index not available during warmup: %s", e)

        # 预热 BGE 嵌入模型
        try:
            self.embedder.load()
        except Exception as e:
            logger.error("Embedding model warmup failed: %s", e)

        # 预热 Reranker（可选，首次使用时自动加载）
        try:
            self.reranker.load()
        except Exception as e:
            logger.warning("Reranker warmup failed (will lazy-load): %s", e)

        logger.info("Warmup complete")

    def _ensure_faiss(self):
        """尝试加载 FAISS 索引，失败则标记为 BM25-only 模式"""
        if not self._faiss_loaded:
            try:
                self.faiss_mgr.load()
                self._faiss_loaded = True
                logger.info("FAISS index loaded (on-demand)")
            except FileNotFoundError:
                logger.warning("FAISS index not found, BM25-only mode (Level 2)")
            except Exception as e:
                logger.warning("FAISS load error: %s, BM25-only mode", e)

    def _get_history(self, session_id: str, limit: int = 4) -> list[dict]:
        """获取最近对话历史"""
        with get_db() as db:
            rows = db.execute(
                """SELECT role, content FROM messages
                   WHERE session_id = ? ORDER BY created_at DESC LIMIT ?""",
                (session_id, limit * 2),
            ).fetchall()
        history = [{"role": r["role"], "content": r["content"]} for r in rows]
        history.reverse()
        return history

    def _save_message(self, session_id: str, role: str, content: str,
                      metadata: dict | None = None) -> str:
        """保存消息到数据库，返回消息 ID"""
        msg_id = str(uuid.uuid4())
        with get_db() as db:
            db.execute(
                "INSERT OR IGNORE INTO sessions (id) VALUES (?)",
                (session_id,),
            )
            db.execute(
                """INSERT INTO messages (id, session_id, role, content, metadata)
                   VALUES (?, ?, ?, ?, ?)""",
                (msg_id, session_id, role, content,
                 json.dumps(metadata or {}, ensure_ascii=False)),
            )
        return msg_id

    def _perform_retrieval(self, rewritten_query: str, query_emb):
        """执行混合检索 + 重排序，含多层降级"""
        search_results = None
        reranked = []

        try:
            if self._faiss_loaded:
                raw_results = hybrid_search(rewritten_query, query_emb, self.faiss_mgr)
                parent_results = raw_results["parent_results"]
                if parent_results:
                    search_results = raw_results
                    try:
                        reranked = self.reranker.rerank(rewritten_query, parent_results)
                        if reranked and not isinstance(reranked[0].get("rerank_score"), float):
                            reranked = self._fusion_score_fallback(parent_results)
                    except Exception as e:
                        logger.warning("Reranker failed: %s, using fusion scores", e)
                        reranked = self._fusion_score_fallback(parent_results)
            else:
                logger.info("FAISS unavailable, using BM25 only")
                bm25_results = bm25_search(rewritten_query, k=settings.vector_top_k)
                if bm25_results:
                    from .retriever import map_child_to_parent
                    parent_results = map_child_to_parent(bm25_results)
                    reranked = self._fusion_score_fallback(parent_results)
        except Exception as e:
            logger.error("Retrieval pipeline error: %s", e)

        return search_results, reranked

    def _fusion_score_fallback(self, parent_results: list[dict]) -> list[dict]:
        """Reranker 不可用时的降级排序"""
        if not parent_results:
            return []

        parent_ids = [p["parent_id"] for p in parent_results]
        with get_db() as db:
            rows = safe_in_query(
                db,
                "SELECT id, content, source_doc FROM parent_chunks WHERE id IN ({placeholders})",
                parent_ids,
            ).fetchall()
        content_map = {
            r["id"]: {"content": r["content"], "source_doc": r["source_doc"]}
            for r in rows
        }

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
                    "child_count": p.get("child_count", 0),
                })

        results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return results

    async def chat(self, session_id: str, query: str,
                   progress_callback=None) -> AsyncGenerator[str, None]:
        """执行完整 RAG 聊天流程，SSE 流式返回

        参数:
            session_id: 会话 ID
            query: 用户原始查询
            progress_callback: 进度回调（可选）

        Yields:
            JSON SSE 事件：stream / fallback / done
        """
        start_time = time.time()

        # 步骤 0：热点查询缓存
        cached = query_cache.get(query)
        if cached:
            latency = round((time.time() - start_time) * 1000, 1)
            yield json.dumps({"type": "stream", "content": cached["answer"]},
                             ensure_ascii=False)
            yield json.dumps({
                "type": "done",
                "message_id": "",
                "sources": cached.get("sources", []),
                "latency_ms": latency,
                "cached": True,
            }, ensure_ascii=False)
            return

        self._ensure_faiss()

        # 保存用户消息到数据库（确保对话历史完整）
        self._save_message(session_id, "user", query)

        # 步骤 1：查询改写（异步）
        if progress_callback:
            progress_callback({"step": "query_rewrite", "label": "正在理解您的问题..."})
        rewritten_query = await self.rewriter.rewrite(query)

        # 生成查询嵌入
        query_emb = self.embedder.encode_query(rewritten_query)

        # 步骤 2-3：混合检索 + 重排序
        if progress_callback:
            progress_callback({"step": "hybrid_search", "label": "正在检索知识库..."})

        search_results, reranked = self._perform_retrieval(rewritten_query, query_emb)

        # 步骤 4：兜底判断
        used_reranker = (
            reranked and abs(reranked[0].get("rerank_score", 0) -
                             reranked[0].get("fusion_score", 0)) > 0.001
        )
        threshold = 0.2 if used_reranker else 0.6
        top_scores = [
            r.get("rerank_score", r.get("fusion_score", 0))
            for r in reranked[:settings.final_parent_top_k]
        ]
        fallback_decision = should_fallback(query, top_scores, threshold=threshold)

        if fallback_decision["need_fallback"]:
            reasons = fallback_decision.get("reasons", [])
            is_retrieval_only = not any(
                "敏感" in r or "人工" in r or "主动" in r for r in reasons
            )

            if is_retrieval_only:
                # 仅检索不足 → 使用 generate(query, [], history)
                if progress_callback:
                    progress_callback({"step": "generate", "label": "正在生成回答..."})
                history = self._get_history(session_id)
                full_answer = ""
                async for text in self.generator.generate(query, [], history):
                    full_answer += text
                    yield json.dumps({"type": "stream", "content": text},
                                     ensure_ascii=False)
                msg_id = self._save_message(session_id, "assistant", full_answer)
                latency = round((time.time() - start_time) * 1000, 1)
                yield json.dumps({
                    "type": "done", "message_id": msg_id,
                    "sources": [], "latency_ms": latency,
                }, ensure_ascii=False)
                return

            # — 敏感词 / 转人工：两级话术 —
            is_sensitive = any("敏感" in r for r in reasons)
            wants_manual = any("人工" in r or "主动" in r for r in reasons)

            if wants_manual:
                # 用户主动要求转人工 → 直接硬兜底
                if progress_callback:
                    progress_callback({"step": "fallback", "label": "转接人工..."})
                fallback_resp = generate_fallback_response(reasons)
                msg_id = self._save_message(
                    session_id, "assistant",
                    fallback_resp["answer"],
                    metadata=fallback_resp["metadata"],
                )
                yield json.dumps({
                    "type": "fallback",
                    "answer": fallback_resp["answer"],
                    "metadata": {"message_id": msg_id, **fallback_resp["metadata"]},
                }, ensure_ascii=False)
                return

            if is_sensitive:
                # 检测同一 session 是否已经安抚过一次
                already_soothed = False
                with get_db() as db:
                    row = db.execute(
                        """SELECT metadata FROM messages
                           WHERE session_id = ? AND role = 'assistant'
                           ORDER BY created_at DESC LIMIT 1""",
                        (session_id,),
                    ).fetchone()
                    if row and row["metadata"]:
                        try:
                            meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
                            if meta.get("complaint_level") == 1:
                                already_soothed = True
                        except (json.JSONDecodeError, Exception):
                            pass

                if already_soothed:
                    # 第二次投诉 → 硬兜底 + 工单
                    if progress_callback:
                        progress_callback({"step": "fallback", "label": "升级处理..."})
                    fallback_resp = generate_fallback_response(reasons)
                    msg_id = self._save_message(
                        session_id, "assistant",
                        fallback_resp["answer"],
                        metadata={**fallback_resp["metadata"], "complaint_level": 2},
                    )
                    yield json.dumps({
                        "type": "fallback",
                        "answer": fallback_resp["answer"],
                        "metadata": {"message_id": msg_id, **fallback_resp["metadata"]},
                    }, ensure_ascii=False)
                    return

                # 第一次投诉 → LLM 安抚话术
                if progress_callback:
                    progress_callback({"step": "generate", "label": "正在为您处理..."})
                complaint_prompt = (
                    "你是一个专业的电商客服，用户正在表达不满或投诉意向。\n\n"
                    "请用温和专业的客服口吻回应，遵循以下原则：\n"
                    "1. 首先表达理解和歉意（如'非常抱歉给您带来不好的体验'）\n"
                    "2. 引导用户具体说明问题（如'您能具体说说是什么情况吗？'）\n"
                    "3. 尝试提供解决方案或解释\n"
                    "4. 【重要】不要在第一次回复中就提供客服电话、工单号或转人工\n"
                    "5. 保持友好、耐心，让用户感受到被重视\n\n"
                    f"用户消息：{query}"
                )
                full_answer = ""
                async for text in self.generator.stream_chat(complaint_prompt):
                    full_answer += text
                    yield json.dumps({"type": "stream", "content": text},
                                     ensure_ascii=False)
                msg_id = self._save_message(
                    session_id, "assistant", full_answer,
                    metadata={"complaint_level": 1, "type": "complaint_soothe"},
                )
                latency = round((time.time() - start_time) * 1000, 1)
                yield json.dumps({
                    "type": "done", "message_id": msg_id,
                    "sources": [], "latency_ms": latency,
                }, ensure_ascii=False)
                return

        # 取 Top K 父块
        top_contexts = reranked[:settings.final_parent_top_k]
        if not top_contexts:
            if progress_callback:
                progress_callback({"step": "generate", "label": "正在生成回答..."})
            history = self._get_history(session_id)
            full_answer = ""
            async for text in self.generator.generate(query, [], history):
                full_answer += text
                yield json.dumps({"type": "stream", "content": text},
                                 ensure_ascii=False)
            msg_id = self._save_message(session_id, "assistant", full_answer)
            yield json.dumps({
                "type": "done", "message_id": msg_id,
                "sources": [], "latency_ms": round((time.time() - start_time) * 1000, 1),
            }, ensure_ascii=False)
            return

        # 构建检索过程元数据
        retrieval_data = []
        for ctx in top_contexts:
            content_preview = (ctx["content"][:200] + "..."
                               if len(ctx["content"]) > 200 else ctx["content"])
            retrieval_data.append({
                "parent_id": ctx["parent_id"],
                "content": content_preview,
                "source_doc": ctx.get("source_doc", ""),
                "score": round(ctx.get("rerank_score", 0), 4),
            })

        if progress_callback:
            progress_callback({"step": "generate", "label": "正在生成回答..."})

        history = self._get_history(session_id)
        contexts = top_contexts
        full_answer = ""

        # 步骤 5：流式生成
        async for text in self.generator.generate(query, contexts, history):
            full_answer += text
            yield json.dumps({"type": "stream", "content": text},
                             ensure_ascii=False)

        # 保存到数据库
        latency = (time.time() - start_time) * 1000
        msg_id = self._save_message(session_id, "assistant", full_answer, metadata={
            "latency_ms": round(latency, 1),
            "retrieval_count": len(top_contexts),
            "rewritten_query": rewritten_query,
            "retrieval_sources": retrieval_data,
        })

        # 写入热点缓存
        query_cache.set(query, full_answer, retrieval_data, latency)

        # 发送结束信号
        yield json.dumps({
            "type": "done",
            "message_id": msg_id,
            "sources": retrieval_data,
            "latency_ms": round(latency, 1),
        }, ensure_ascii=False)
