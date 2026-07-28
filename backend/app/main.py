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
    """获取会话历史"""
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
