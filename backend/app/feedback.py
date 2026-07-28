from fastapi import APIRouter, HTTPException
from .database import get_db
from .models import FeedbackRequest, FeedbackResponse

router = APIRouter(prefix="/api")


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(req: FeedbackRequest):
    """提交用户反馈（点赞/点踩）"""
    with get_db() as db:
        # 检查 message 是否存在
        msg = db.execute(
            "SELECT id FROM messages WHERE id = ? AND session_id = ?",
            (req.message_id, req.session_id)
        ).fetchone()
        if not msg:
            raise HTTPException(status_code=404, detail="Message not found")

        db.execute(
            "INSERT INTO feedback (session_id, message_id, feedback) VALUES (?, ?, ?)",
            (req.session_id, req.message_id, req.feedback)
        )
    return FeedbackResponse(status="ok")
