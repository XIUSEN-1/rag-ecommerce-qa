"""三级服务降级中间件

Level 3：限流保护（429 Too Many Requests）
Level 1：全局异常兜底（503 Service Unavailable）
Level 2（FAISS → BM25 降级）实现在 chat_service.py 中
"""
import time
import logging
from collections import defaultdict
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from .config import settings

logger = logging.getLogger(__name__)


class RateLimiter:
    """滑动窗口限流器"""

    def __init__(self):
        self._records: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str, max_requests: int, window_seconds: int = 60) -> bool:
        now = time.time()
        window_start = now - window_seconds
        self._records[key] = [t for t in self._records[key] if t > window_start]
        self._records[key].append(now)
        return len(self._records[key]) <= max_requests


rate_limiter = RateLimiter()


class DegradationMiddleware(BaseHTTPMiddleware):
    """三级服务降级中间件"""

    async def dispatch(self, request: Request, call_next):
        # Level 3：限流保护
        # 管理员请求（带有效 key）不限制
        admin_key = request.query_params.get("key", "")
        is_admin = admin_key == settings.admin_key

        if is_admin:
            response = await call_next(request)
            return response

        session_id = (
            request.headers.get("X-Session-Id", "")
            or request.cookies.get("session_id", "")
            or (request.client.host if request.client else "unknown")
        )

        if not rate_limiter.check(
            session_id, settings.rate_limit_per_minute
        ):
            from fastapi.responses import JSONResponse
            logger.warning("Rate limit exceeded for session: %s", session_id[:8])
            return JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limited",
                    "message": "请求过于频繁，请稍后再试",
                    "type": "fallback_level_3",
                },
            )

        # Level 1：全局异常兜底
        try:
            response = await call_next(request)
            return response
        except Exception as exc:
            logger.exception("Unhandled exception in request")
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=503,
                content={
                    "error": "service_unavailable",
                    "message": "服务暂时不可用，请稍后再试",
                    "type": "fallback_level_1",
                },
            )
