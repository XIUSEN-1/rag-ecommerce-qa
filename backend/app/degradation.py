import time
import functools
from collections import defaultdict
from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from .config import settings


class RateLimiter:
    def __init__(self):
        self._records: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str, max_requests: int, window_seconds: int = 60) -> bool:
        now = time.time()
        self._records[key] = [t for t in self._records[key] if now - t < window_seconds]
        self._records[key].append(now)
        return len(self._records[key]) <= max_requests


rate_limiter = RateLimiter()


class DegradationMiddleware(BaseHTTPMiddleware):
    """三级服务降级中间件"""

    async def dispatch(self, request: Request, call_next):
        # 三级降级：限流
        session_id = request.headers.get("X-Session-Id", "") or \
                     request.cookies.get("session_id", "") or \
                     request.client.host if request.client else "unknown"

        if not rate_limiter.check(
            session_id,
            settings.rate_limit_per_minute
        ):
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limited",
                    "message": "请求过于频繁，请稍后再试",
                    "type": "fallback_level_3"
                }
            )

        try:
            response = await call_next(request)
            return response
        except Exception as exc:
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=503,
                content={
                    "error": "service_unavailable",
                    "message": "服务暂时不可用，请稍后再试",
                    "type": "fallback_level_1"
                }
            )
