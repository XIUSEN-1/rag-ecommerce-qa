import json
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from .config import settings
from .database import init_db
from .models import ChatRequest
from .chat_service import ChatService
from .degradation import DegradationMiddleware
from .feedback import router as feedback_router


chat_service = ChatService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    print("[App] Database initialized")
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
    from .database import get_db
    with get_db() as db:
        rows = db.execute(
            """SELECT id, role, content, metadata, created_at
               FROM messages WHERE session_id = ? ORDER BY created_at""",
            (session_id,)
        ).fetchall()
    return {
        "session_id": session_id,
        "messages": [dict(r) for r in rows]
    }


# ═══════ 管理后台 ═══════

from fastapi import Query, HTTPException

def verify_admin(key: str = Query("")):
    """管理员鉴权依赖"""
    if key != settings.admin_key:
        raise HTTPException(status_code=403, detail="Forbidden: invalid admin key")


@app.get("/api/admin/history/{session_id}")
async def admin_get_history(session_id: str, key: str = Query("")):
    """管理员查看会话历史（含检索详情）"""
    verify_admin(key=key)
    from .database import get_db
    with get_db() as db:
        rows = db.execute(
            """SELECT id, role, content, metadata, created_at
               FROM messages WHERE session_id = ? ORDER BY created_at""",
            (session_id,)
        ).fetchall()
    messages = []
    for r in rows:
        msg = dict(r)
        # 解析 metadata JSON
        if isinstance(msg.get("metadata"), str):
            try:
                msg["metadata"] = json.loads(msg["metadata"])
            except:
                msg["metadata"] = {}
        messages.append(msg)
    return {"session_id": session_id, "messages": messages}


@app.get("/api/admin/vector-db")
async def admin_vector_db(key: str = Query("")):
    """管理员查看向量数据库概览"""
    verify_admin(key=key)
    from .database import get_db

    with get_db() as db:
        parent_count = db.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()[0]
        child_count = db.execute("SELECT COUNT(*) FROM child_chunks").fetchone()[0]
        parents = db.execute(
            "SELECT id, content, source_doc FROM parent_chunks ORDER BY id"
        ).fetchall()
        children = db.execute(
            "SELECT id, parent_id, content, seq_order FROM child_chunks ORDER BY parent_id, seq_order"
        ).fetchall()

    # 按来源文档分组
    from collections import defaultdict
    by_doc = defaultdict(list)
    for p in parents:
        doc = p["source_doc"].split("/")[-1] if "/" in p["source_doc"] else p["source_doc"]
        by_doc[doc].append({
            "id": p["id"], "content": p["content"][:200],
            "source_doc": p["source_doc"]
        })

    children_list = [dict(c) for c in children]
    return {
        "total_parents": parent_count,
        "total_children": child_count,
        "faiss_index_size": parent_count,  # approximate
        "by_document": dict(by_doc),
        "children": children_list[:100],  # 最多返回 100 条
        "children_total": child_count
    }


@app.post("/api/admin/vector-db/search")
async def admin_vector_search(request: Request, key: str = Query(""), query: str = ""):
    """管理员测试检索效果"""
    verify_admin(key=key)
    if not query:
        try:
            body = await request.json()
            query = body.get("query", "")
        except:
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
    except:
        return {"error": "FAISS index not found"}

    query_emb = embedder.encode_query(query)
    results = hybrid_search(query, query_emb, faiss_mgr)

    # 获取父块内容
    parent_ids = [r["parent_id"] for r in results["parent_results"]]
    from .database import get_db
    with get_db() as db:
        placeholders = ",".join("?" * len(parent_ids)) if parent_ids else "0"
        rows = db.execute(
            f"SELECT id, content, source_doc FROM parent_chunks WHERE id IN ({placeholders})",
            parent_ids
        ).fetchall() if parent_ids else []
    content_map = {r["id"]: r["content"] for r in rows}

    hits = []
    for r in results["parent_results"]:
        hits.append({
            "parent_id": r["parent_id"],
            "score": round(r["score"], 4),
            "child_count": r["child_count"],
            "content_preview": content_map.get(r["parent_id"], "")[:300]
        })

    return {
        "query": query,
        "total_hits": len(hits),
        "hits": hits,
        "vector_count": results.get("vector_results", []),
        "bm25_count": results.get("bm25_results", [])
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
