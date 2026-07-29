"""FastAPI 应用入口

RAG 电商客服问答助手后端。
"""
import json
import uuid
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from .logging_config import setup_logging

# 初始化日志（必须在其他导入之前）
logger = setup_logging()

from .config import settings
from .database import init_db, get_db, safe_in_query
from .models import ChatRequest
from .chat_service import ChatService
from .degradation import DegradationMiddleware
from .feedback import router as feedback_router

chat_service = ChatService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时初始化数据库和预热模型"""
    init_db()
    logger.info("Database initialized")

    # 后台预热模型（避免首次请求冷启动）
    chat_service.warmup()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(DegradationMiddleware)
app.include_router(feedback_router)


# ─── 普通用户 API ───


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """SSE 流式聊天接口"""
    session_id = req.session_id

    async def event_generator():
        async for chunk in chat_service.chat(session_id, req.query):
            yield {"event": "message", "data": chunk}

    return EventSourceResponse(event_generator())


@app.post("/api/session")
async def create_session():
    """创建新会话"""
    session_id = str(uuid.uuid4())
    return {"session_id": session_id}


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """获取会话历史（普通用户，无检索详情）"""
    with get_db() as db:
        rows = db.execute(
            """SELECT id, role, content, metadata, created_at
               FROM messages WHERE session_id = ? ORDER BY created_at""",
            (session_id,),
        ).fetchall()
    return {"session_id": session_id, "messages": [dict(r) for r in rows]}


# ─── 管理后台 API ───


def verify_admin(key: str = Query("")):
    """管理员鉴权"""
    if key != settings.admin_key:
        raise HTTPException(status_code=403, detail="Forbidden: invalid admin key")


@app.get("/api/admin/history/{session_id}")
async def admin_get_history(session_id: str, key: str = Query("")):
    """管理员查看会话历史（含检索详情）"""
    verify_admin(key=key)
    with get_db() as db:
        rows = db.execute(
            """SELECT id, role, content, metadata, created_at
               FROM messages WHERE session_id = ? ORDER BY created_at""",
            (session_id,),
        ).fetchall()
    messages = []
    for r in rows:
        msg = dict(r)
        if isinstance(msg.get("metadata"), str):
            try:
                msg["metadata"] = json.loads(msg["metadata"])
            except json.JSONDecodeError:
                msg["metadata"] = {}
        messages.append(msg)
    return {"session_id": session_id, "messages": messages}


@app.get("/api/admin/sessions")
async def admin_sessions(key: str = Query("")):
    """管理员获取最近会话列表"""
    verify_admin(key=key)
    with get_db() as db:
        rows = db.execute("""
            SELECT s.id, s.created_at,
                   (SELECT COUNT(*) FROM messages WHERE session_id = s.id) as msg_count,
                   (SELECT content FROM messages WHERE session_id = s.id AND role = 'user' ORDER BY created_at LIMIT 1) as first_query
            FROM sessions s
            ORDER BY s.created_at DESC
            LIMIT 20
        """).fetchall()
    sessions = []
    for r in rows:
        fq = r["first_query"]
        sessions.append({
            "id": r["id"],
            "created_at": r["created_at"],
            "msg_count": r["msg_count"],
            "first_query": (fq[:60] + "...") if fq and len(fq) > 60 else (fq or ""),
        })
    return {"sessions": sessions}


@app.get("/api/admin/promotion")
async def admin_get_promotion(key: str = Query("")):
    """管理员获取当前活动文案 + 知识库活动列表"""
    verify_admin(key=key)
    from .database import get_db

    # 当前主推活动
    current = ""
    with get_db() as db:
        row = db.execute(
            "SELECT value FROM settings WHERE key='active_promotion'"
        ).fetchone()
        if row:
            current = row["value"]

    # 知识库 50 条活动
    kb_activities = ""
    from pathlib import Path
    for path in [
        Path(settings.rag_data_dir) / "knowledge_base" / "promotions.md",
        Path("D:/claude_woskspace/rag_data/knowledge_base/promotions.md"),
    ]:
        if path.exists():
            kb_activities = path.read_text(encoding="utf-8")
            break

    return {"promotion": current, "kb_activities": kb_activities}


@app.post("/api/admin/promotion")
async def admin_set_promotion(request: Request, key: str = Query("")):
    """管理员设置活动文案"""
    verify_admin(key=key)
    body = await request.json()
    text = body.get("promotion", "")
    from .database import get_db
    with get_db() as db:
        db.execute(
            "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES ('active_promotion', ?, CURRENT_TIMESTAMP)",
            (text,)
        )
    return {"status": "ok", "promotion": text}


@app.get("/api/admin/feedback")
async def admin_feedback(key: str = Query("")):
    """管理员查看反馈统计"""
    verify_admin(key=key)
    with get_db() as db:
        total = db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        up = db.execute("SELECT COUNT(*) FROM feedback WHERE feedback='up'").fetchone()[0]
        down = db.execute("SELECT COUNT(*) FROM feedback WHERE feedback='down'").fetchone()[0]
        recent = db.execute("""
            SELECT f.feedback, f.created_at, f.session_id,
                   (SELECT content FROM messages WHERE id = f.message_id) as msg_content
            FROM feedback f ORDER BY f.created_at DESC LIMIT 20
        """).fetchall()
    return {
        "total": total,
        "up": up,
        "down": down,
        "recent": [dict(r) for r in recent]
    }


@app.get("/api/admin/vector-db")
async def admin_vector_db(key: str = Query("")):
    """管理员查看向量数据库概览"""
    verify_admin(key=key)
    with get_db() as db:
        parent_count = db.execute(
            "SELECT COUNT(*) FROM parent_chunks"
        ).fetchone()[0]
        child_count = db.execute(
            "SELECT COUNT(*) FROM child_chunks"
        ).fetchone()[0]
        parents = db.execute(
            "SELECT id, content, source_doc FROM parent_chunks ORDER BY id"
        ).fetchall()
        children = db.execute(
            "SELECT id, parent_id, content, seq_order "
            "FROM child_chunks ORDER BY parent_id, seq_order"
        ).fetchall()

    from collections import defaultdict
    by_doc = defaultdict(list)
    for p in parents:
        doc = p["source_doc"].split("/")[-1] if "/" in p["source_doc"] else p["source_doc"]
        by_doc[doc].append({
            "id": p["id"],
            "content": p["content"][:200],
            "source_doc": p["source_doc"],
        })

    return {
        "total_parents": parent_count,
        "total_children": child_count,
        "faiss_index_size": parent_count,
        "by_document": dict(by_doc),
        "children": [dict(c) for c in children[:100]],
        "children_total": child_count,
    }


@app.post("/api/admin/vector-db/search")
async def admin_vector_search(request: Request, key: str = Query(""),
                              query: str = ""):
    """管理员测试检索效果"""
    verify_admin(key=key)
    if not query:
        try:
            body = await request.json()
            query = body.get("query", "")
        except (json.JSONDecodeError, Exception):
            pass
    if not query:
        raise HTTPException(status_code=400, detail="query required")

    from .embedding import EmbeddingModel
    from .data_ingestion import FaissIndexManager
    from .retriever import hybrid_search

    embedder = EmbeddingModel()
    faiss_mgr = FaissIndexManager()
    try:
        faiss_mgr.load()
    except FileNotFoundError:
        return {"error": "FAISS index not found. Run data ingestion first."}

    query_emb = embedder.encode_query(query)
    results = hybrid_search(query, query_emb, faiss_mgr)

    # 使用 safe_in_query 获取父块内容
    parent_ids = [r["parent_id"] for r in results["parent_results"]]
    with get_db() as db:
        rows = safe_in_query(
            db,
            "SELECT id, content, source_doc FROM parent_chunks WHERE id IN ({placeholders})",
            parent_ids,
        ).fetchall() if parent_ids else []
    content_map = {r["id"]: r["content"] for r in rows}

    hits = []
    for r in results["parent_results"]:
        hits.append({
            "parent_id": r["parent_id"],
            "score": round(r["score"], 4),
            "child_count": r["child_count"],
            "content_preview": (content_map.get(r["parent_id"], "") or "")[:300],
        })

    return {
        "query": query,
        "total_hits": len(hits),
        "hits": hits,
        "vector_count": results.get("vector_results", []),
        "bm25_count": results.get("bm25_results", []),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
